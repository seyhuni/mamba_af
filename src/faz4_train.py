"""Phase 4A: training and inference of the Mamba models.

Differences from the Phase 3 trainer (af_train.py):
  * decision delay: the logit at output step t is trained against the label at t - delay (the model stays causal
    but may wait `delay_s` seconds before it decides); inference shifts the trace back;
  * streaming inference: a recording is processed piece by piece and the state of every block is carried over;
  * windowed inference for the context ablation: the state is reset in every window (half-overlapping windows,
    probabilities averaged);
  * a run saves its progress every few minutes and continues from there after a crash;
  * if the GPU runs out of memory in the first steps, the batch is split into smaller parts whose gradients are
    accumulated (the effective batch stays the same);
  * two-stage training (second run of Phase 4A, plan section 14.2): with warm_s and warm_frac set, the first
    warm_frac of the steps use crops of warm_s seconds and the rest use crops of crop_s seconds, on one continuous
    learning-rate schedule. The first run trained 30-minute crops from the start (4 records per step) and the
    raw-ECG models did not converge.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from af_data import HOP, OUT_HZ, DevData
from af_eval import THRESHOLDS
from af_mamba import MambaNet, n_params
from af_train import autocast, evaluate
from common import FS

PIECE_S = 300          # streaming inference: seconds of signal per piece
MARGIN_S = 4           # encoder context on both sides of a piece (its receptive field is about 1 s)
SAVE_EVERY_S = 240     # progress file interval


def build(cfg: dict) -> MambaNet:
    return MambaNet(**cfg.get("model", {}))


def delay_steps(cfg: dict) -> int:
    return int(round(float(cfg.get("delay_s", 0.0)) * OUT_HZ))


def batch_size(cfg: dict) -> int:
    """The signal seen per step is the same for every context length: batch x crop = signal_s."""
    if "batch" in cfg:
        return int(cfg["batch"])
    return max(1, int(round(float(cfg["signal_s"]) / float(cfg["crop_s"]))))


def scan_bytes(cfg: dict, b: int) -> float:
    """Rough size of the tensors the state-space scans keep for the gradient, for b crops of cfg["crop_s"] seconds."""
    m = cfg.get("model", {})
    steps = float(cfg["crop_s"]) * OUT_HZ / int(m.get("down", 4))
    layers = 1 if steps >= 8000 else int(m.get("layers", 4))         # gradient checkpointing keeps one block
    return (b * steps * int(m.get("expand", 2)) * int(m.get("width", 64)) * int(m.get("d_state", 8)) * 4.0 * 6
            * layers * (2 if m.get("bidir") else 1))


def make_batch(data: DevData, pool, cfg: dict, gen, B: int):
    L = int(cfg["crop_s"] * FS)
    x, y = data.sample_crops(pool, B, L, gen, float(cfg.get("boundary_frac", 0.5)), bool(cfg.get("pat_balance", False)),
                             float(cfg.get("aug", 1.0)))
    y = y[:, HOP // 2::HOP]
    T = y.shape[1]
    d = delay_steps(cfg)
    if d:                                                       # target at step t is the label at t - d
        y = torch.cat([torch.full_like(y[:, :d], -1), y[:, : T - d]], dim=1)
    inputs = cfg.get("model", {}).get("inputs", "ecg")
    rr = data.gather_rr(data.last_crop[0], data.last_crop[1], T) if "rr" in inputs else None
    return (x[:, None] if "ecg" in inputs else None), rr, y


def loss_fn(logits, y, cfg):
    m = y >= 0
    if not m.any():
        return logits.sum() * 0.0
    t = y.clamp(min=0).float()
    eps = float(cfg.get("label_smooth", 0.0))
    if eps > 0:
        t = t * (1 - eps) + 0.5 * eps
    l = F.binary_cross_entropy_with_logits(logits.float(), t, reduction="none")
    return (l * m).sum() / m.sum()


# ------------------------------------------------------------------ inference
@torch.no_grad()
def infer_full(model: MambaNet, data: DevData, rec_ids, cfg: dict) -> dict[str, np.ndarray]:
    """Streaming inference over whole recordings (first channel): state carried from piece to piece.
    The recording is extended by the decision delay (the last sample is repeated, as in training crops that run past
    the end of a recording), and the trace is shifted back by the delay."""
    dev = data.device
    model.eval()
    d = delay_steps(cfg)
    inputs = model.inputs
    bs = 1 if model.bidir else int(cfg.get("infer_batch", 8))
    piece = PIECE_S * FS if not model.bidir else None
    margin = MARGIN_S * FS
    order = sorted(rec_ids, key=lambda i: data.recs[i].n)       # similar lengths together; padding only at the end
    out: dict[str, np.ndarray] = {}
    for a in range(0, len(order), bs):
        ids = order[a:a + bs]
        rec = torch.tensor([data.recs[i].idx for i in ids], device=dev)
        ch = torch.zeros_like(rec)
        n10 = max(data.recs[i].n10 for i in ids) + d
        total = n10 * HOP
        step = piece or total
        states, logits = None, []
        for s in range(0, total, step):
            L = min(step, total - s)
            left = margin if s > 0 else 0                        # the first piece starts like a training crop
            start = torch.full_like(rec, s - left)
            x = rr = None
            if "ecg" in inputs:
                x, _, _ = data.gather(rec, start, ch, left + L + margin)
            if "rr" in inputs:
                rr = data.gather_rr(rec, start, (left + L + margin) // HOP)
            with autocast(dev):
                tok = model.encode(None if x is None else x[:, None], rr)[:, left // HOP: (left + L) // HOP]
                lg, states = model.run_blocks(tok, states)
            logits.append(lg.float())
        p = torch.sigmoid(torch.cat(logits, dim=1))[:, d:].cpu().numpy()
        for row, i in enumerate(ids):
            r = data.recs[i]
            out[r.key] = p[row, : r.n10].astype(np.float32)
    return out


@torch.no_grad()
def infer_window(model: MambaNet, data: DevData, rec_ids, cfg: dict, win_s: float) -> dict[str, np.ndarray]:
    """Context limited to win_s seconds: half-overlapping windows, state reset in every window, probabilities averaged.
    Every window is extended by the decision delay so that all of its steps get a decision."""
    dev = data.device
    model.eval()
    d = delay_steps(cfg)
    inputs = model.inputs
    L = int(win_s * FS)
    T = L // HOP
    Lx = L + d * HOP
    bs = max(1, int(cfg.get("infer_signal_s", 14400) // max(win_s, 1)))
    recs = [data.recs[i] for i in rec_ids]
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
        rr_, ss = jr[a:a + bs], js[a:a + bs]
        x = rr = None
        if "ecg" in inputs:
            x, _, _ = data.gather(rr_, ss, torch.zeros_like(rr_), Lx)
        if "rr" in inputs:
            rr = data.gather_rr(rr_, ss, Lx // HOP)
        with autocast(dev):
            p = torch.sigmoid(model(None if x is None else x[:, None], rr).float())[:, d: d + T]
        pos = ss[:, None] // HOP + ar[None]
        ok = pos < data.rec_n10[rr_][:, None]
        idx = (data.rec_off10[rr_][:, None] + pos)[ok]
        acc.index_add_(0, idx, p[ok])
        cnt.index_add_(0, idx, torch.ones_like(p[ok]))
    tr = (acc / cnt.clamp(min=1)).cpu().numpy()
    return {r.key: tr[r.off10: r.off10 + r.n10] for r in recs}


def infer(model, data, rec_ids, cfg) -> dict[str, np.ndarray]:
    win = cfg.get("infer_window_s")
    if not win and model.bidir:
        # A bidirectional model cannot carry a state; a whole recording in one pass needs memory in proportion to
        # its length (a 6.9-hour recording overflowed the GPU on 30.11.2026). Use windows of the training length.
        win = cfg["crop_s"]
    return infer_window(model, data, rec_ids, cfg, float(win)) if win else infer_full(model, data, rec_ids, cfg)


# ------------------------------------------------------------------ training
def _is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def train_run(family: str, cfg: dict, data: DevData, train_parts, val_part, seed: int, steps: int,
              eval_fracs=(0.6, 0.8, 1.0), save_weights: Path | None = None, stop_at: int | None = None,
              progress: Path | None = None, ckpt_weights: Path | None = None, log=print) -> dict:
    """steps defines the learning-rate schedule; stop_at (<= steps) ends the run early on that schedule.
    progress: file for the resumable state. ckpt_weights: path prefix; the weights at every evaluation step are
    saved as <prefix>__step<S>.pt (used by the context ablation and later by distillation)."""
    dev = data.device
    pool = data.rec_ids(train_parts)
    val_ids = data.rec_ids([val_part]) if val_part is not None else np.zeros(0, int)
    eval_at = sorted({max(1, int(round(f * steps))) for f in eval_fracs}) if val_part is not None else []
    last = min(stop_at or steps, steps)
    B = batch_size(cfg)
    accum = int(cfg.get("accum", 1))
    warm_steps = 0
    cfg_warm = cfg
    if cfg.get("warm_s") and float(cfg["warm_s"]) < float(cfg["crop_s"]) and float(cfg.get("warm_frac", 0)) > 0:
        warm_steps = int(round(float(cfg["warm_frac"]) * steps))
        cfg_warm = {k: v for k, v in cfg.items() if k != "batch"}
        cfg_warm["crop_s"] = cfg["warm_s"]
    log_every = max(1, steps // 12)

    def fresh():
        torch.manual_seed(seed)
        np.random.seed(seed)
        g = torch.Generator(device=dev)
        g.manual_seed(seed)
        m = build(cfg).to(dev)
        o = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.01))
        warm = max(1, int(0.05 * steps))
        sc = torch.optim.lr_scheduler.LambdaLR(
            o, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
        return g, m, o, sc

    gen, model, opt, sched = fresh()
    res = {"family": family, "kind": "mamba", "n_params": n_params(model), "steps": steps, "seed": seed,
           "val_part": val_part, "checkpoints": {}, "probs": {}, "eval_U": {}, "loss_log": [], "warm_steps": warm_steps}
    step0, t_train, run_loss, n_loss, resumed = 0, 0.0, 0.0, 0, 0
    seg_loss, seg_n, seg_t = 0.0, 0, 0.0
    if progress is not None and progress.exists():
        try:
            st = torch.load(progress, map_location=dev, weights_only=False)
            if st.get("cfg") == cfg and st.get("steps") == steps and st.get("seed") == seed and st["step"] <= last:
                accum = st["accum"]
                model.load_state_dict(st["model"])
                opt.load_state_dict(st["opt"])
                sched.load_state_dict(st["sched"])
                try:
                    gen.set_state(st["gen"].to(gen.device) if hasattr(st["gen"], "to") else st["gen"])
                except Exception:
                    gen.manual_seed(seed + 100003 * st["step"])
                res.update(checkpoints=st["checkpoints"], probs=st["probs"], eval_U=st["eval_U"],
                           loss_log=st.get("loss_log", []))
                step0, t_train, run_loss, n_loss = st["step"], st["t_train"], st["run_loss"], st["n_loss"]
                resumed = st.get("resumed", 0) + 1
                log(f"      kaldığı yerden devam: adım {step0}/{last}")
        except Exception as e:                                   # a damaged progress file: start the run again
            log(f"      ilerleme dosyası okunamadı ({type(e).__name__}); koşu baştan başlıyor")
            gen, model, opt, sched = fresh()

    def save_progress(step):
        if progress is None:
            return
        progress.parent.mkdir(parents=True, exist_ok=True)
        tmp = progress.with_suffix(".tmp")
        try:
            gen_state = gen.get_state()
        except Exception:                                        # resume then reseeds the sampler instead
            gen_state = None
        torch.save({"cfg": cfg, "steps": steps, "seed": seed, "step": step, "accum": accum, "model": model.state_dict(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": gen_state,
                    "checkpoints": res["checkpoints"], "probs": res["probs"], "eval_U": res["eval_U"],
                    "loss_log": res["loss_log"], "t_train": t_train, "run_loss": run_loss, "n_loss": n_loss, "resumed": resumed}, tmp)
        tmp.replace(progress)

    mem_budget = mem_avail = None
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        try:
            free, _ = torch.cuda.mem_get_info()
            mem_avail = free + torch.cuda.memory_reserved()      # dedicated memory this process can use
            mem_budget = 0.75 * mem_avail                        # peak of allocated tensors tolerated after a step
        except Exception:
            mem_budget = mem_avail = None
    base_alloc = torch.cuda.memory_allocated() if dev.type == "cuda" else 0

    def fit(cur, acc):
        """Split the batch BEFORE a step when the predicted peak does not fit: on Windows an overflow is not an
        error, it spills into system memory, slows the step hundreds of times and can take the machine down."""
        if mem_budget is None:
            return acc
        b = batch_size(cur)
        a0 = acc
        # 0.55: the allocator reserves clearly more than the tensors need (the bidirectional model, predicted at
        # 11.3 GB with 9.9 GB of tensors measured, did not fit into 13.9 GB of free memory on 30.11.2026)
        limit = 0.55 * mem_avail
        while b // (acc * 2) >= 1 and base_alloc + 1.5 * scan_bytes(cur, max(1, b // acc)) + 0.5 * 1024**3 > limit:
            acc *= 2
        if acc != a0:
            log(f"      bellek öngörüsü sınırı aşıyor ({limit / 1024**3:.1f} GB); yığın baştan {acc} parçaya bölündü "
                f"({max(1, b // acc)} x {acc}; etkin yığın aynı)")
        return acc

    t0 = time.time()
    t_saved = time.time()
    step = step0
    accum = fit(cfg_warm if step < warm_steps else cfg, accum)
    while step < last:
        if step == warm_steps and warm_steps:
            accum = fit(cfg, accum)
            if dev.type == "cuda":                               # drop the cached blocks of the short-crop stage
                x = rr = y = logits = loss = None
                torch.cuda.empty_cache()
        ts = time.time()
        model.train()
        try:
            opt.zero_grad(set_to_none=True)
            loss_val = 0.0
            cur = cfg_warm if step < warm_steps else cfg
            Bc = batch_size(cur)
            for _ in range(accum):
                x, rr, y = make_batch(data, pool, cur, gen, max(1, Bc // accum))
                with autocast(dev):
                    logits = model(x, rr)
                loss = loss_fn(logits, y, cfg) / accum
                loss.backward()
                loss_val += float(loss.detach())
        except Exception as e:
            early = step < step0 + 20 or warm_steps <= step < warm_steps + 20
            if not (_is_oom(e) and early and B // (accum * 2) >= 1):
                raise
            accum *= 2                                           # same effective batch, smaller pieces
            log(f"      GPU belleği yetmedi; yığın {accum} parçaya bölünüyor")
            del e
            x = rr = y = logits = loss = None                    # release the failed step before trying again
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        # On Windows the driver does not raise an out-of-memory error: it moves the overflow to system memory and
        # the step becomes hundreds of times slower. Split the batch as soon as the peak exceeds the budget.
        if mem_avail is not None and torch.cuda.memory_reserved() > 0.85 * mem_avail:
            x = rr = y = logits = loss = None
            torch.cuda.empty_cache()                             # give cached blocks back before the next step
        if mem_avail is not None and Bc // (accum * 2) < 1 and torch.cuda.max_memory_allocated() > 0.92 * mem_avail:
            # cannot be split further: stop this run instead of letting the driver spill into system memory
            raise RuntimeError(f"{family}: GPU belleği bütçesi aşıldı ve yığın daha fazla bölünemiyor "
                               f"(tepe {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB, bütçe {mem_budget / 1024**3:.1f} GB)")
        if mem_budget is not None and Bc // (accum * 2) >= 1 and torch.cuda.max_memory_allocated() > mem_budget:
            peak = torch.cuda.max_memory_allocated() / 1024**3
            accum *= 2
            x = rr = y = logits = loss = None
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            log(f"      GPU belleği sınırda (tepe {peak:.1f} GB, bütçe {mem_budget / 1024**3:.1f} GB); "
                f"yığın {accum} parçaya bölünüyor (etkin yığın aynı)")
        run_loss += loss_val
        n_loss += 1
        if dev.type == "cuda" and step % 20 == 0:
            torch.cuda.synchronize()
        t_train += time.time() - ts
        seg_loss += loss_val
        seg_n += 1
        seg_t += time.time() - ts
        if step % log_every == 0 or step == warm_steps or step == last:
            res["loss_log"].append([step, round(seg_loss / seg_n, 4), round(seg_n / max(seg_t, 1e-9), 2)])
            log(f"      adım {step}/{steps}  kayıp {seg_loss / seg_n:.4f}  {seg_n / max(seg_t, 1e-9):.2f} adım/sn"
                + ("  (kısa kırpıntı aşaması bitti)" if step == warm_steps else ""))
            seg_loss, seg_n, seg_t = 0.0, 0, 0.0
        if not math.isfinite(run_loss):
            raise RuntimeError(f"{family}: loss is not finite at step {step}")
        if step in eval_at:
            te = time.time()
            if dev.type == "cuda":                               # give the training cache back before inference
                x = rr = y = logits = loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            probs = infer(model, data, val_ids, cfg)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            ev = evaluate(data, probs)
            mean_u = ev["U"].mean(0)
            j = int(mean_u.argmax())
            res["checkpoints"][str(step)] = {"train_loss": run_loss / n_loss, "U_by_thr": mean_u.tolist(),
                                             "best_thr": float(THRESHOLDS[j]), "best_U": float(mean_u[j]),
                                             "eval_seconds": round(time.time() - te, 1)}
            res["probs"][str(step)] = {k: v.astype(np.float16) for k, v in probs.items()}
            res["eval_U"][str(step)] = ev
            log(f"      adım {step}/{steps}  kayıp {run_loss / n_loss:.4f}  doğrulama U {mean_u[j]:.4f} (eşik {THRESHOLDS[j]:.2f})")
            run_loss, n_loss = 0.0, 0
            if ckpt_weights is not None:
                ckpt_weights.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"family": family, "cfg": cfg, "seed": seed, "steps": steps, "step": step,
                            "state_dict": model.state_dict()}, Path(f"{ckpt_weights}__step{step}.pt"))
            save_progress(step)
            t_saved = time.time()
        elif time.time() - t_saved > SAVE_EVERY_S:
            save_progress(step)
            t_saved = time.time()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        res["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2)
    res["train_seconds"] = round(t_train, 1)
    res["it_per_s"] = round(last / max(t_train, 1e-9), 2)
    res["stopped_at"] = last
    res["accum"] = accum
    res["batch"] = B
    res["resumed"] = resumed
    last_ck = res["checkpoints"].get(str(eval_at[-1])) if eval_at else None
    res["train_loss_last"] = None if last_ck is None else last_ck["train_loss"]
    res["not_learned"] = bool(last_ck is not None and last_ck["train_loss"] > 0.5)    # criterion of plan section 14.2
    res["total_seconds"] = round(time.time() - t0, 1)
    if save_weights is not None:
        save_weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"family": family, "cfg": cfg, "seed": seed, "steps": steps, "stopped_at": last,
                    "state_dict": model.state_dict()}, save_weights)
    res["model"] = model
    return res
