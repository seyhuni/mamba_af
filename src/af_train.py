"""One training run of a Faz 3 model family, with validation at several points of the run.

A run is defined by (family, config, validation fold, seed). Training uses the development folds other
than the validation fold; a "final" run (val_part=None) trains on all development folds and saves weights.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import cpsc2021_score as cs
from af_data import HOP, NATIVE_PER_OUT, OUT_HZ, DevData, beat_probs_to_grid
from af_eval import (THRESHOLDS, OfficialScorer, duration_counts, mask_from_episodes, match_episodes,
                     official_endpoints, postprocess, prf, runs)
from af_models import KIND, build, n_params
from common import FS


def autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


# ------------------------------------------------------------------ batches and loss
def boundary_weight(y: torch.Tensor, w: float, half: int) -> torch.Tensor:
    """Extra loss weight near label transitions (the 'masked BCE' idea of Wen & Kang)."""
    yy = y.clamp(min=0).float()
    edge = (yy[:, 1:] != yy[:, :-1]).float()
    edge = F.pad(edge, (1, 0))
    near = F.max_pool1d(edge[:, None], 2 * half + 1, 1, half)[:, 0]
    return 1.0 + w * near


def make_batch(kind: str, data: DevData, pool, cfg: dict, gen):
    """Optional sampling keys (defaults reproduce the first search round): boundary_frac, pat_balance, aug, pos_frac."""
    B = cfg["batch"]
    pb = bool(cfg.get("pat_balance", False))
    aug = float(cfg.get("aug", 1.0))
    if kind == "seq":
        x, y = data.sample_crops(pool, B, int(cfg["crop_s"] * FS), gen, float(cfg.get("boundary_frac", 0.5)), pb, aug)
        return x[:, None], y[:, HOP // 2::HOP]
    if kind == "win":
        x, y = data.sample_crops(pool, B, int(cfg["win_s"] * FS), gen, float(cfg.get("boundary_frac", 0.5)), pb, aug)
        valid = (y >= 0).float().mean(1)
        frac = (y == 1).float().sum(1) / (y >= 0).float().sum(1).clamp(min=1)
        t = torch.where(valid >= 0.5, (frac >= 0.5).to(torch.int8), torch.full_like(frac, -1, dtype=torch.int8))
        return x[:, None], t
    if kind == "beat":
        from af_data import augment
        g = data.sample_beats(pool, B, gen, float(cfg.get("pos_frac", 0.5)), pb)
        ch = torch.randint(2, (B,), device=data.device, generator=gen)
        x, t = data.beat_windows(g, int(cfg["win_s"] * FS), ch)
        return augment(x, gen, aug)[:, None], t
    if kind == "rr":
        return data.sample_rr_seqs(pool, B, int(cfg["seq_beats"]), gen, pb)
    raise ValueError(kind)


def loss_fn(logits, y, cfg, kind):
    m = (y >= 0)
    if not m.any():
        return logits.sum() * 0.0
    t = y.clamp(min=0).float()
    eps = float(cfg.get("label_smooth", 0.0))
    if eps > 0:
        t = t * (1 - eps) + 0.5 * eps
    l = F.binary_cross_entropy_with_logits(logits.float(), t, reduction="none")
    if kind == "seq" and cfg.get("boundary_w", 0) > 0:
        l = l * boundary_weight(y, cfg["boundary_w"], int(2 * OUT_HZ))
    return (l * m).sum() / m.sum()


# ------------------------------------------------------------------ inference -> probability trace on the 10 Hz grid
@torch.no_grad()
def infer(kind: str, model, data: DevData, rec_ids, cfg: dict) -> dict[str, np.ndarray]:
    """Probability traces of the given records (birincil kanal = first channel)."""
    dev = data.device
    model.eval()
    bs = int(cfg.get("infer_batch", 256))
    out: dict[str, np.ndarray] = {}
    recs = [data.recs[i] for i in rec_ids]

    if kind == "seq":
        L = int(cfg["crop_s"] * FS)
        T = L // HOP
        jobs_r, jobs_s = [], []
        for r in recs:
            starts = list(range(0, max(r.n - L, 0) + 1, L // 2))
            if r.n > L and starts[-1] < r.n - L:
                starts.append(r.n - L + (-(r.n - L)) % HOP)      # last window reaches the record end
            jobs_r += [r.idx] * len(starts)
            jobs_s += starts
        jr, js = torch.tensor(jobs_r, device=dev), torch.tensor(jobs_s, device=dev)
        acc = torch.zeros(data.n10_total, device=dev)
        cnt = torch.zeros(data.n10_total, device=dev)
        ar = torch.arange(T, device=dev)
        for a in range(0, len(jr), bs):
            rr, ss = jr[a:a + bs], js[a:a + bs]
            x, _, _ = data.gather(rr, ss, torch.zeros_like(rr), L)
            with autocast(dev):
                p = torch.sigmoid(model(x[:, None]).float())
            pos = ss[:, None] // HOP + ar[None]
            ok = pos < data.rec_n10[rr][:, None]
            idx = (data.rec_off10[rr][:, None] + pos)[ok]
            acc.index_add_(0, idx, p[ok])
            cnt.index_add_(0, idx, torch.ones_like(p[ok]))
        tr = (acc / cnt.clamp(min=1)).cpu().numpy()
        for r in recs:
            out[r.key] = tr[r.off10: r.off10 + r.n10]
        return out

    if kind == "win":
        W = int(cfg["win_s"] * FS)
        hop = int(cfg.get("hop_s", 0.5) * FS)
        rep = hop // HOP
        for r in recs:
            centers = torch.arange(hop // 2, r.n + hop // 2, hop, device=dev)
            ps = []
            for a in range(0, len(centers), bs):
                c = centers[a:a + bs]
                rr = torch.full_like(c, r.idx)
                x, _, _ = data.gather(rr, c - W // 2, torch.zeros_like(c), W)
                with autocast(dev):
                    ps.append(torch.sigmoid(model(x[:, None]).float()))
            p = torch.cat(ps).repeat_interleave(rep)[: r.n10]
            if len(p) < r.n10:
                p = F.pad(p, (0, r.n10 - len(p)), value=float(p[-1]) if len(p) else 0.0)
            out[r.key] = p.cpu().numpy()
        return out

    # beat-level models
    for r in recs:
        if r.nb == 0:
            out[r.key] = np.zeros(r.n10, dtype=np.float32)
            continue
        g = r.boff + torch.arange(r.nb, device=dev)
        if kind == "beat":
            W = int(cfg["win_s"] * FS)
            ps = []
            for a in range(0, r.nb, bs * 4):
                gg = g[a:a + bs * 4]
                x, _ = data.beat_windows(gg, W, torch.zeros_like(gg))
                with autocast(dev):
                    ps.append(torch.sigmoid(model(x[:, None]).float()))
            pb = torch.cat(ps)
        else:                                   # rr: the whole record's RR sequence in one pass
            with autocast(dev):
                pb = torch.sigmoid(model(data.rr_features(g)[None]).float())[0]
        out[r.key] = beat_probs_to_grid(data.beats_s[r.idx], pb.cpu().numpy(), r.n10)
    return out


# ------------------------------------------------------------------ evaluation of probability traces
def evaluate(data: DevData, probs: dict[str, np.ndarray], thresholds=THRESHOLDS) -> dict:
    """Official score per threshold (per record), so that folds can be pooled later."""
    keys = list(probs)
    U = np.zeros((len(keys), len(thresholds)), dtype=np.float32)
    Ur = np.zeros_like(U)
    for i, k in enumerate(keys):
        ref = data.ref(k)
        sc = OfficialScorer(ref)
        p = probs[k].astype(np.float32)
        for j, thr in enumerate(thresholds):
            ep = postprocess(p, thr)
            u, ur, _, _ = sc.score(official_endpoints(ep, len(p), ref["len_sig"], NATIVE_PER_OUT))
            U[i, j], Ur[i, j] = u, ur
    return {"keys": keys, "U": U, "Ur": Ur}


def detail_metrics(data: DevData, probs: dict[str, np.ndarray], thr: float) -> dict:
    """Episode-level, duration-level and record-class metrics at one threshold (development data)."""
    tp = fn = fp = 0
    d = np.zeros(4, dtype=np.int64)
    cls_true, cls_pred = [], []
    by_len = {"lt30": [0, 0], "30to300": [0, 0], "gt300": [0, 0]}
    for k, p in probs.items():
        ref = data.ref(k)
        ep = postprocess(p.astype(np.float32), thr)
        segs = data.segs[k]
        ref_ep = np.array([(int(round(s * OUT_HZ)), int(round(e * OUT_HZ))) for s, e, y in segs if y == 1],
                          dtype=np.int64).reshape(-1, 2)
        a, b, c, matched = match_episodes(ref_ep, ep)
        tp, fn, fp = tp + a, fn + b, fp + c
        for (s, e), mt in zip(ref_ep, matched):
            dur = (e - s) / OUT_HZ
            key = "lt30" if dur < 30 else "30to300" if dur <= 300 else "gt300"
            by_len[key][0] += int(mt)
            by_len[key][1] += 1
        n = len(p)
        d += np.array(duration_counts(mask_from_episodes(ref_ep, n), mask_from_episodes(ep, n)))
        cls_true.append(int(ref["class_true"]))
        cls_pred.append(cs.predicted_class(np.asarray(official_endpoints(ep, n, ref["len_sig"], NATIVE_PER_OUT),
                                                      dtype=np.int64).reshape(-1, 2), ref["len_sig"]))
    ct, cp = np.array(cls_true), np.array(cls_pred)
    f1s = []
    for c in (0, 1, 2):
        t, f_p, f_n = ((ct == c) & (cp == c)).sum(), ((ct != c) & (cp == c)).sum(), ((ct == c) & (cp != c)).sum()
        f1s.append(2 * t / (2 * t + f_p + f_n) if 2 * t + f_p + f_n else float("nan"))
    dur = prf(d[0], d[1], d[2])
    return {"episode": prf(tp, fp, fn) | {"tp": tp, "fn": fn, "fp": fp},
            "episode_se_by_length": {k: (v[0] / v[1] if v[1] else None) for k, v in by_len.items()},
            "episode_n_by_length": {k: v[1] for k, v in by_len.items()},
            "duration": dur | {"sp": float(d[3] / (d[3] + d[1])) if d[3] + d[1] else float("nan")},
            "record_class": {"accuracy": float((ct == cp).mean()), "macro_f1": float(np.nanmean(f1s)),
                             "af_any_se": float(((ct > 0) & (cp > 0)).sum() / max((ct > 0).sum(), 1)),
                             "af_any_sp": float(((ct == 0) & (cp == 0)).sum() / max((ct == 0).sum(), 1))}}


# ------------------------------------------------------------------ the run
def train_run(family: str, cfg: dict, data: DevData, train_parts, val_part, seed: int, steps: int,
              eval_fracs=(0.6, 0.8, 1.0), save_weights: Path | None = None, stop_at: int | None = None,
              log=print) -> dict:
    """steps defines the learning-rate schedule; stop_at (<= steps) ends the run early on that schedule."""
    kind = KIND[family]
    dev = data.device
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    pool = data.rec_ids(train_parts)
    val_ids = data.rec_ids([val_part]) if val_part is not None else np.zeros(0, int)

    model = build(family, cfg.get("model", {})).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.01))
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    eval_at = sorted({max(1, int(round(f * steps))) for f in eval_fracs}) if val_part is not None else []
    res = {"family": family, "kind": kind, "n_params": n_params(model), "steps": steps, "seed": seed,
           "val_part": val_part, "checkpoints": {}, "probs": {}}
    t0 = time.time()
    run_loss, n_loss = 0.0, 0
    t_train = 0.0
    last = min(stop_at or steps, steps)
    for step in range(1, last + 1):
        ts = time.time()
        model.train()
        x, y = make_batch(kind, data, pool, cfg, gen)
        with autocast(dev):
            logits = model(x)
        loss = loss_fn(logits, y, cfg, kind)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += float(loss.detach())
        n_loss += 1
        if dev.type == "cuda" and step % 50 == 0:
            torch.cuda.synchronize()
        t_train += time.time() - ts
        if not math.isfinite(run_loss):
            raise RuntimeError(f"{family}: loss is not finite at step {step}")
        if step in eval_at:
            te = time.time()
            probs = infer(kind, model, data, val_ids, cfg)
            ev = evaluate(data, probs)
            mean_u = ev["U"].mean(0)
            j = int(mean_u.argmax())
            res["checkpoints"][str(step)] = {"train_loss": run_loss / n_loss, "U_by_thr": mean_u.tolist(),
                                             "best_thr": float(THRESHOLDS[j]), "best_U": float(mean_u[j]),
                                             "eval_seconds": round(time.time() - te, 1)}
            res["probs"][str(step)] = probs
            res.setdefault("eval_U", {})[str(step)] = ev
            log(f"      adım {step}/{steps}  kayıp {run_loss / n_loss:.4f}  doğrulama U {mean_u[j]:.4f} (eşik {THRESHOLDS[j]:.2f})")
            run_loss, n_loss = 0.0, 0
    if dev.type == "cuda":
        torch.cuda.synchronize()
        res["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2)
    res["train_seconds"] = round(t_train, 1)
    res["it_per_s"] = round(last / max(t_train, 1e-9), 2)
    res["stopped_at"] = last
    res["total_seconds"] = round(time.time() - t0, 1)
    if save_weights is not None:
        save_weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"family": family, "cfg": cfg, "seed": seed, "steps": steps, "stopped_at": last,
                    "state_dict": model.state_dict()},
                   save_weights)
    res["model"] = model
    return res
