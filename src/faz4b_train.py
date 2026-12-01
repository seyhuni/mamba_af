"""Training runs of a Phase 4B spiking network, with validation and operation counts at several points of the run.

Runs that share a configuration (the folds of a cross-validation, the seeds of the final models) are trained in one
pass as independent stacked networks (see af_snn.py); this changes the wall time, not the result of a run.

cfg["input"] selects the model: "rr" (SpikingRR, one step per beat; primary) or "ecg_delta" (SpikingECG, delta-coded
waveform at 10 Hz). Sampling, loss, post-processing and scoring are those of Phase 3; the per-beat branch differs in
one point only: validation recordings are processed in padded batches (exactly equal to one recording at a time).

Optional firing-rate penalty (cfg["rate_reg"] = lambda): lambda * mean firing rate is added to the loss.

Optional distillation (cfg["distill"] = {"alpha": a}): the loss is (1 - a) * BCE(label) + a * BCE(teacher probability),
with the teacher's probability trace sampled at the beat. Teacher: the primary Mamba model of Phase 4A (plan 14.1);
for a validation fold it is the Mamba model that was trained without that fold.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import af_snn as S
from af_data import HOP, OUT_HZ, DevData, beat_probs_to_grid
from af_eval import THRESHOLDS
from af_train import evaluate
from common import FS, RESULTS, ROOT

NOT_LEARNED = 0.5                     # mean training loss of the last evaluation slice above this: "did not learn"
LOG_EVERY = 100


def build(cfg: dict):
    m = dict(cfg.get("model", {}))
    if cfg["input"] == "rr":
        return S.SpikingRR(**m)
    if cfg["input"] == "ecg_delta":
        return S.SpikingECG(**m)
    raise ValueError(cfg["input"])


# ------------------------------------------------------------------ batches and loss
def sample_rr(data: DevData, pool: np.ndarray, B: int, T: int, gen, pat_balance: bool):
    """DevData.sample_rr_seqs (same random draws), but the global beat indices are returned as well."""
    dev = data.device
    pool_t = torch.as_tensor(pool, device=dev)
    w = data.rec_nb[pool_t].float()
    if pat_balance:
        w = torch.as_tensor(data._patient_share(np.asarray(pool), w.cpu().numpy()), dtype=torch.float, device=dev)
    rec = pool_t[torch.multinomial(w, B, replacement=True, generator=gen)]
    nb = data.rec_nb[rec]
    start = (torch.rand(B, device=dev, generator=gen) * (nb - T).clamp(min=0).float()).long()
    pos = start[:, None] + torch.arange(T, device=dev)[None, :]
    valid = pos < nb[:, None]
    g = data.rec_boff[rec][:, None] + pos.minimum((nb - 1).clamp(min=0)[:, None])
    y = torch.where(valid, data.beat_lab[g], torch.full_like(data.beat_lab[g], -1))
    return data.rr_features(g), y, g


def make_batch(data: DevData, pool, cfg: dict, gen):
    pb = bool(cfg.get("pat_balance", False))
    if cfg["input"] == "rr":
        return sample_rr(data, pool, int(cfg["batch"]), int(cfg["seq_beats"]), gen, pb)
    x, y = data.sample_crops(pool, int(cfg["batch"]), int(cfg["crop_s"] * FS), gen, float(cfg.get("boundary_frac", 0.5)),
                             pb, float(cfg.get("aug", 1.0)))
    return x[:, None], y[:, HOP // 2::HOP], None


def loss_fn(logits, y, cfg, teach=None):
    """Returns (training loss, label-only loss). The second one is what is logged, so that runs with and without
    distillation are judged by the same quantity."""
    m = y >= 0
    if not m.any():
        z = logits.sum() * 0.0
        return z, z
    logits = logits.float()
    l = F.binary_cross_entropy_with_logits(logits, y.clamp(min=0).float(), reduction="none")
    hard = (l * m).sum() / m.sum()
    if teach is None:
        return hard, hard
    a = float(cfg["distill"]["alpha"])
    ok = ~torch.isnan(teach)
    lt = F.binary_cross_entropy_with_logits(logits, torch.nan_to_num(teach, nan=0.5), reduction="none")
    l = torch.where(ok, (1 - a) * l + a * lt, l)
    return (l * m).sum() / m.sum(), hard


# ------------------------------------------------------------------ inference
@torch.no_grad()
def infer(model, data: DevData, rec_ids, cfg: dict, count: bool = True):
    """Probability traces on the 10 Hz grid (first channel) and, if count, the raw operation counts of this pass."""
    dev = data.device
    model.eval()
    model.count = bool(count)
    model._c = None
    out: dict[str, np.ndarray] = {}
    recs = [data.recs[i] for i in rec_ids]
    tot_s = float(sum(r.duration_s for r in recs))
    tot_b = float(sum(r.nb for r in recs))
    if cfg["input"] == "rr":
        bs = int(cfg.get("infer_batch", 64))
        order = sorted((r for r in recs if r.nb > 0), key=lambda r: r.nb)
        for r in recs:
            if r.nb == 0:
                out[r.key] = np.zeros(r.n10, dtype=np.float32)
        for a in range(0, len(order), bs):
            grp = order[a:a + bs]
            lens = torch.tensor([r.nb for r in grp], device=dev)
            T = int(lens.max())
            pos = torch.arange(T, device=dev)[None, :].minimum(lens[:, None] - 1)
            g = torch.tensor([r.boff for r in grp], device=dev)[:, None] + pos
            p = torch.sigmoid(model(data.rr_features(g), lens).float()).cpu().numpy()
            for row, r in enumerate(grp):
                out[r.key] = beat_probs_to_grid(data.beats_s[r.idx], p[row, : r.nb], r.n10)
        st = model.pop_stats() if count else None
        if st is not None:
            st["seconds"] = tot_s * (st["beats"] / max(tot_b, 1.0))
    else:
        bs = int(cfg.get("infer_batch", 64))
        L = int(cfg["crop_s"] * FS)
        T = L // HOP
        jobs_r, jobs_s = [], []
        for r in recs:
            starts = list(range(0, max(r.n - L, 0) + 1, L // 2))
            if r.n > L and starts[-1] < r.n - L:
                starts.append(r.n - L + (-(r.n - L)) % HOP)
            jobs_r += [r.idx] * len(starts)
            jobs_s += starts
        jr, js = torch.tensor(jobs_r, device=dev), torch.tensor(jobs_s, device=dev)
        acc = torch.zeros(data.n10_total, device=dev)
        cnt = torch.zeros(data.n10_total, device=dev)
        ar = torch.arange(T, device=dev)
        for a in range(0, len(jr), bs):
            rr, ss = jr[a:a + bs], js[a:a + bs]
            x, _, _ = data.gather(rr, ss, torch.zeros_like(rr), L)
            p = torch.sigmoid(model(x[:, None]).float())
            pos = ss[:, None] // HOP + ar[None]
            ok = pos < data.rec_n10[rr][:, None]
            idx = (data.rec_off10[rr][:, None] + pos)[ok]
            acc.index_add_(0, idx, p[ok])
            cnt.index_add_(0, idx, torch.ones_like(p[ok]))
        tr = (acc / cnt.clamp(min=1)).cpu().numpy()
        for r in recs:
            out[r.key] = tr[r.off10: r.off10 + r.n10]
        st = model.pop_stats() if count else None
        if st is not None:                       # windows overlap and may run past the record end: rates per second
            st["beats"] = st["seconds"] * tot_b / max(tot_s, 1e-9)       # are right, totals are those of the windows
    model.count = False
    return out, st


# ------------------------------------------------------------------ distillation teacher
def teacher_info(tcfg: dict) -> dict:
    """Selected configuration, stopping step and weight files of the Phase 4A primary model."""
    tag = tcfg["tag"]
    p = RESULTS / tag / "ozet.json"
    if not p.exists():
        raise FileNotFoundError(f"öğretmen özeti yok: {p}")
    m = json.loads(p.read_text(encoding="utf-8"))["mamba"]
    return {"tag": tag, "cfg": m["cfg"], "ci": int(m["best_config_index"]), "stop_at": int(m["stop_at"]),
            "oof_U": m.get("oof_U"), "final_seed": int(tcfg.get("final_seed", 1))}


def teacher_beats(tcfg: dict, data: DevData, val_part, train_parts, cache_dir: Path, log=print) -> torch.Tensor:
    """Teacher probability at every beat of the training recordings ([nb_total], NaN elsewhere). The traces are
    cached; a validation fold never sees a teacher that was trained on it."""
    import faz4_train as f4t
    ti = teacher_info(tcfg)
    wdir = ROOT / "checkpoints" / ti["tag"]
    w = wdir / "cv" / f"mamba__c{ti['ci']}__val{val_part}__step{ti['stop_at']}.pt" if val_part is not None \
        else wdir / f"mamba__seed{ti['final_seed']}.pt"
    if not w.exists():
        raise FileNotFoundError(f"öğretmen ağırlıkları yok: {w}")
    ids = data.rec_ids(train_parts)
    keys = [data.recs[i].key for i in ids]
    cache = cache_dir / f"teacher__{'val' + str(val_part) if val_part is not None else 'final'}.npz"
    tr = None
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["weights"]) == w.name and set(keys) <= {k[3:] for k in z.files if k.startswith("p__")}:
            tr = {k: z["p__" + k].astype(np.float32) for k in keys}
    if tr is None:
        t0 = time.time()
        model = f4t.build(ti["cfg"]).to(data.device)
        sd = torch.load(w, map_location=data.device, weights_only=False)
        model.load_state_dict(sd["state_dict"])
        if "rr" in model.inputs:
            data.build_rr10()
        tr = f4t.infer(model, data, ids, ti["cfg"])
        del model
        if data.device.type == "cuda":
            torch.cuda.empty_cache()
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, weights=np.array(w.name), **{"p__" + k: v.astype(np.float16) for k, v in tr.items()})
        log(f"      öğretmen izleri: {len(ids)} kayıt, {time.time() - t0:.0f} sn ({w.name})")
    teach = np.full(data.nb_total, np.nan, dtype=np.float32)
    for i in ids:
        r = data.recs[i]
        if r.nb:
            j = np.clip((data.beats_s[r.idx] * OUT_HZ).astype(np.int64), 0, r.n10 - 1)
            teach[r.boff: r.boff + r.nb] = tr[r.key][j]
    return torch.from_numpy(teach).to(data.device)


# ------------------------------------------------------------------ the run
def group_limit(cfg: dict, device, budget_gb: float = 6.0) -> int:
    """Largest number of networks that may be trained together without leaving the memory budget."""
    budget = budget_gb * 1024**3
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info()
        budget = min(budget, 0.45 * (free + torch.cuda.memory_reserved()))
    t = int(cfg["seq_beats"]) if cfg["input"] == "rr" else int(cfg["crop_s"] * FS) // HOP
    one = S.train_bytes(cfg.get("model", {}), 1, int(cfg["batch"]), t)
    return max(1, int(budget // max(one, 1.0)))


def train_group(family: str, cfg: dict, data: DevData, jobs: list[dict], steps: int, eval_fracs=(0.6, 0.8, 1.0),
                stop_at: int | None = None, teacher_cache: Path | None = None, log=print) -> list[dict]:
    """Train several runs of the same configuration in one pass (one network per job; the networks are independent).

    jobs: dicts with val_part (None = final model on all development folds), seed, run_id, and optionally
    save_weights (final weights) and ckpt_weights (path prefix: weights of every evaluation step).
    steps defines the learning-rate schedule; stop_at (<= steps) ends the runs early on that schedule.
    Every network has its own initialisation and its own batch sampler, both seeded by the job's seed."""
    dev = data.device
    M = len(jobs)
    all_parts = sorted({int(r.part) for r in data.recs})
    pools, val_ids, gens, teach, singles = [], [], [], [], []
    for j in jobs:
        train_parts = [p for p in all_parts if p != j["val_part"]]
        pools.append(data.rec_ids(train_parts))
        val_ids.append(data.rec_ids([j["val_part"]]) if j["val_part"] is not None else np.zeros(0, int))
        g = torch.Generator(device=dev)
        g.manual_seed(j["seed"])
        gens.append(g)
        if cfg.get("distill"):
            if cfg["input"] != "rr":
                raise ValueError("distillation is implemented for the per-beat model only")
            teach.append(teacher_beats(cfg["distill"], data, j["val_part"], train_parts, teacher_cache, log))
        torch.manual_seed(j["seed"])
        singles.append(build(cfg).state_dict())
    torch.manual_seed(jobs[0]["seed"])                         # dropout masks
    np.random.seed(jobs[0]["seed"])
    gcfg = dict(cfg, model=dict(cfg.get("model", {}), models=M))
    model = build(gcfg)
    model.load_state_dict(S.pack_states(singles))
    model.to(dev)
    probe = build(cfg).to(dev)                                 # single network used for validation and counting
    lam = float(cfg.get("rate_reg", 0.0))
    model.track_rate = lam > 0
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.01))
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    eval_at = sorted({max(1, int(round(f * steps))) for f in eval_fracs})
    n_par = S.n_params(probe)
    res = [{"family": family, "kind": "snn", "input": cfg["input"], "n_params": n_par, "steps": steps, "seed": j["seed"],
            "val_part": j["val_part"], "checkpoints": {}, "probs": {}, "loss_log": [], "batch": cfg["batch"],
            "group_size": M} for j in jobs]
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    run_loss, win_loss = np.zeros(M), np.zeros(M)
    n_loss = n_win = 0
    t_train, t_win = 0.0, time.time()
    last = min(stop_at or steps, steps)
    tag = jobs[0]["run_id"] if M == 1 else f"{jobs[0]['run_id']} +{M - 1}"
    caches = [None] * M

    def batch(m):
        if cfg["input"] == "rr":
            return make_batch(data, pools[m], cfg, gens[m])
        if caches[m] is not None:                              # DevData keeps the crop-sampling tables of one pool only
            data._pool_cache = caches[m]
        b = make_batch(data, pools[m], cfg, gens[m])
        caches[m] = data._pool_cache
        return b

    for step in range(1, last + 1):
        ts = time.time()
        model.train()
        bt = [batch(m) for m in range(M)]
        x = torch.stack([b[0] for b in bt])
        logits = model(x)
        loss, hard = 0.0, []
        for m in range(M):
            lm, hm = loss_fn(logits[m], bt[m][1], cfg, teach[m][bt[m][2]] if teach else None)
            loss = loss + lm
            hard.append(hm.detach())
        if lam > 0:
            loss = loss + lam * M * model.last_rate            # = sum over the networks of lam * their firing rate
        opt.zero_grad(set_to_none=True)
        loss.backward()
        S.clip_grad_per_model(model, M, 1.0)
        opt.step()
        sched.step()
        hv = torch.stack(hard).cpu().numpy().astype(np.float64)   # logged: label-only loss, no penalty, no teacher
        if not (np.isfinite(hv).all() and math.isfinite(float(loss.detach()))):
            raise RuntimeError(f"{family}: loss is not finite at step {step}")
        run_loss += hv
        win_loss += hv
        n_loss, n_win = n_loss + 1, n_win + 1
        t_train += time.time() - ts
        if step % LOG_EVERY == 0 or step == last:
            sp = n_win / max(time.time() - t_win, 1e-9)
            for m in range(M):
                res[m]["loss_log"].append([step, round(float(win_loss[m] / n_win), 4), round(sp, 2)])
            if step % (LOG_EVERY * 5) == 0:
                log(f"      [{tag}] adım {step}/{steps}  kayıp " + " ".join(f"{v:.4f}" for v in win_loss / n_win)
                    + f"  {sp:.1f} adım/sn")
            win_loss[:] = 0.0
            n_win, t_win = 0, time.time()
        if step in eval_at:
            state = {k: v.detach() for k, v in model.state_dict().items()}
            for m, j in enumerate(jobs):
                res[m]["train_loss_last"] = float(run_loss[m] / n_loss)
                sd = S.unpack_state(state, m, M)
                if j["val_part"] is not None:
                    te = time.time()
                    probe.load_state_dict(sd)
                    probs, st = infer(probe, data, val_ids[m], cfg)
                    ev = evaluate(data, probs)
                    mean_u = ev["U"].mean(0)
                    k = int(mean_u.argmax())
                    res[m]["checkpoints"][str(step)] = {"train_loss": float(run_loss[m] / n_loss), "U_by_thr": mean_u.tolist(),
                                                        "best_thr": float(THRESHOLDS[k]), "best_U": float(mean_u[k]),
                                                        "eval_seconds": round(time.time() - te, 1), "snn": st}
                    res[m]["probs"][str(step)] = probs
                    res[m].setdefault("eval_U", {})[str(step)] = ev
                    rate = sum(st["spikes"]) / max(st["neuron_steps"], 1e-9) if st else float("nan")
                    log(f"      [{j['run_id']}] adım {step}/{steps}  kayıp {run_loss[m] / n_loss:.4f}  doğrulama U "
                        f"{mean_u[k]:.4f} (eşik {THRESHOLDS[k]:.2f})  ateşleme oranı {rate:.3f}")
                    if j.get("ckpt_weights") is not None:
                        Path(j["ckpt_weights"]).parent.mkdir(parents=True, exist_ok=True)
                        torch.save({"family": family, "cfg": cfg, "seed": j["seed"], "steps": steps, "step": step,
                                    "state_dict": sd}, Path(f"{j['ckpt_weights']}__step{step}.pt"))
            run_loss[:] = 0.0
            n_loss = 0
            t_win = time.time()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    state = {k: v.detach() for k, v in model.state_dict().items()}
    for m, j in enumerate(jobs):
        r = res[m]
        if dev.type == "cuda":
            r["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2)
        if "train_loss_last" not in r and n_loss:
            r["train_loss_last"] = float(run_loss[m] / n_loss)
        r["not_learned"] = bool(r.get("train_loss_last", 0.0) > NOT_LEARNED)
        r["train_seconds"] = round(t_train, 1)                 # of the whole group
        r["it_per_s"] = round(last / max(t_train, 1e-9), 2)
        r["stopped_at"] = last
        r["total_seconds"] = round(time.time() - t0, 1)
        if j.get("save_weights") is not None:
            Path(j["save_weights"]).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"family": family, "cfg": cfg, "seed": j["seed"], "steps": steps, "stopped_at": last,
                        "state_dict": S.unpack_state(state, m, M)}, j["save_weights"])
    del model, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res
