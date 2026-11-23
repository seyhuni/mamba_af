"""CPSC2021 development data on the GPU: signals, labels, beats, crop sampling.

Everything is kept in a few large tensors so that a training batch is one indexing operation on the
device (no DataLoader workers, which are slow to start on Windows).

Only the parts listed in `parts` are loaded. Part 0 is the internal test set: it is refused unless
allow_test=True, which no Faz 3 script sets.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from common import BEAT_DIR, CPSC_REF_DIR, ECG_DIR, FS, PROCESSED, SPLITS_JSON
from labels import record_segments, to_mask

CPSC = "cpsc2021_1.0.0"
OUT_HZ = 10                    # common output grid of every model (0.1 s)
HOP = FS // OUT_HZ             # 10 samples
NATIVE_PER_OUT = 200 // OUT_HZ  # CPSC2021 native 200 Hz samples per output step


@dataclass
class Rec:
    idx: int
    key: str
    record: str
    patient: int
    part: int
    cls: int
    n: int             # samples at 100 Hz
    n10: int           # output steps
    off: int           # offset in the concatenated 100 Hz arrays
    off10: int         # offset in the concatenated output-grid arrays
    boff: int          # offset in the concatenated beat arrays
    nb: int            # number of beats
    duration_s: float


def load_ref(key: str) -> dict:
    z = np.load(CPSC_REF_DIR / f"{key}.npz")
    return {"len_sig": int(z["len_sig"]), "beat_loc": z["beat_loc"], "af_starts": z["af_starts"],
            "af_ends": z["af_ends"], "class_true": int(z["class_true"])}


class DevData:
    def __init__(self, parts=(1, 2, 3, 4, 5), device="cpu", allow_test=False, max_records_per_part=None):
        if 0 in parts and not allow_test:
            raise RuntimeError("Part 0 is the internal test set and must not be loaded before Faz 5.")
        self.device = torch.device(device)
        split = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
        part_of = {int(r["patient"]): int(r["part"]) for r in split["patients"]}
        meta = pd.read_parquet(PROCESSED / "meta.parquet")
        meta = meta[meta.dataset == CPSC].copy()
        meta["part"] = meta.cpsc_patient.astype(int).map(part_of)
        if meta.part.isna().any():
            raise RuntimeError("CPSC2021 record without a split part")
        meta = meta[meta.part.isin(parts)].sort_values("record")
        if max_records_per_part:          # smoke test: a small, class-balanced subset
            meta = (meta.sort_values(["part", "cpsc_class", "duration_s"])
                    .groupby(["part", "cpsc_class"], group_keys=False).head(max_records_per_part).sort_values("record"))
        iv = pd.read_parquet(PROCESSED / "intervals.parquet")
        iv = iv[iv.dataset == CPSC]
        groups = {k: g for k, g in iv.groupby("record", sort=False)}

        self.recs: list[Rec] = []
        ecg, lab, beats_s, beat_idx, beat_lab, scales, self.segs, self.refs = [], [], [], [], [], [], {}, {}
        off = off10 = boff = 0
        for i, r in enumerate(meta.itertuples()):
            x = np.load(ECG_DIR / CPSC / f"{r.key}.npy")
            n = x.shape[0]
            b = np.load(BEAT_DIR / CPSC / f"{r.key}.npy").astype(np.float64)
            g = groups.get(r.record)
            raw = [] if g is None else list(zip(g.start_s, g.end_s, g.label))
            segs = record_segments(CPSC, raw, float(r.duration_s), b)
            m = to_mask(segs, n, FS)
            m[m < 0] = 0                                 # CPSC2021 has no ignored time; guard against rounding gaps
            bi = np.clip(np.rint(b * FS).astype(np.int64), 0, n - 1)
            n10 = int(np.ceil(n / HOP))
            self.recs.append(Rec(i, r.key, r.record, int(r.cpsc_patient), int(r.part), int(r.cpsc_class), n, n10,
                                 off, off10, boff, len(b), float(r.duration_s)))
            sc = np.maximum(np.clip(x.astype(np.float32), -5000, 5000).std(axis=0), 10.0)
            ecg.append(x)
            lab.append(m)
            beats_s.append(b)
            beat_idx.append(bi)
            beat_lab.append(m[bi] if len(bi) else np.zeros(0, np.int8))
            scales.append(sc)
            self.segs[r.key] = segs
            off += n
            off10 += n10
            boff += len(b)
        self.n_total, self.n10_total, self.nb_total = off, off10, boff
        dev = self.device
        self.ecg = torch.from_numpy(np.concatenate(ecg)).to(dev)                      # int16 [N, 2]
        self.lab = torch.from_numpy(np.concatenate(lab)).to(dev)                      # int8  [N]
        self.scale = torch.from_numpy(np.stack(scales)).to(dev)                       # float32 [R, 2]
        self.rec_off = torch.tensor([r.off for r in self.recs], device=dev)
        self.rec_n = torch.tensor([r.n for r in self.recs], device=dev)
        self.rec_off10 = torch.tensor([r.off10 for r in self.recs], device=dev)
        self.rec_n10 = torch.tensor([r.n10 for r in self.recs], device=dev)
        self.rec_part = np.array([r.part for r in self.recs])
        self.rec_pat = np.array([r.patient for r in self.recs])
        self.beats_s = beats_s                                                         # list of numpy arrays
        bs = np.concatenate(beat_idx) if boff else np.zeros(0, np.int64)
        self.beat_idx = torch.from_numpy(bs).to(dev)                                   # sample index inside the record
        self.beat_lab = torch.from_numpy(np.concatenate(beat_lab).astype(np.int8)).to(dev)
        self.beat_rec = torch.from_numpy(np.repeat(np.arange(len(self.recs)), [r.nb for r in self.recs])).to(dev)
        rr = [np.diff(b, prepend=b[0] - (np.median(np.diff(b)) if len(b) > 1 else 0.8)) if len(b) else np.zeros(0)
              for b in beats_s]
        self.rr = torch.from_numpy(np.concatenate(rr).astype(np.float32)).to(dev)      # seconds, one per beat
        self.rec_boff = torch.tensor([r.boff for r in self.recs], device=dev)
        self.rec_nb = torch.tensor([r.nb for r in self.recs], device=dev)
        # label transitions (for boundary-centred crops): concatenated sample positions and their record
        lab_np = np.concatenate(lab)
        tr = np.flatnonzero(np.diff(lab_np.astype(np.int16)) != 0) + 1
        rec_starts = np.array([r.off for r in self.recs])
        tr = tr[~np.isin(tr, rec_starts)]                                              # record joins are not transitions
        self.trans_pos = tr
        self.trans_rec = np.searchsorted(rec_starts, tr, side="right") - 1

    # ------------------------------------------------------------------ helpers
    def rec_ids(self, parts) -> np.ndarray:
        return np.flatnonzero(np.isin(self.rec_part, list(parts)))

    def ref(self, key: str) -> dict:
        if key not in self.refs:
            self.refs[key] = load_ref(key)
        return self.refs[key]

    def gather(self, rec: torch.Tensor, start: torch.Tensor, ch: torch.Tensor, L: int):
        """Windows of L samples. Indices beyond the record are clamped; `valid` marks real samples."""
        ar = torch.arange(L, device=self.device)
        pos = start[:, None] + ar[None, :]
        n = self.rec_n[rec][:, None]
        valid = (pos >= 0) & (pos < n)
        idx = self.rec_off[rec][:, None] + pos.clamp(min=0).minimum(n - 1)
        x = self.ecg[idx, ch[:, None]].float() / self.scale[rec, ch][:, None]
        y = self.lab[idx]
        y = torch.where(valid, y, torch.full_like(y, -1))
        return x, y, valid

    def build_rr10(self):
        """RR-interval trace on the 10 Hz output grid, causal: at every step the values of the last completed beat.
        Channels: last RR interval, its change against the one before, time since the last beat (all scaled)."""
        if hasattr(self, "rr10"):
            return
        out = []
        for r, b in zip(self.recs, self.beats_s):
            out.append(rr_trace(np.asarray(b, dtype=np.float64), r.n10))
        self.rr10 = torch.from_numpy(np.concatenate(out)).to(self.device)             # float32 [N10, 3]

    def gather_rr(self, rec: torch.Tensor, start: torch.Tensor, T: int) -> torch.Tensor:
        """RR trace for windows that start at sample `start` (100 Hz) and span T output steps."""
        self.build_rr10()
        pos = start[:, None] // HOP + torch.arange(T, device=self.device)[None, :]
        n = self.rec_n10[rec][:, None]
        idx = self.rec_off10[rec][:, None] + pos.clamp(min=0).minimum(n - 1)
        return self.rr10[idx]

    def _patient_share(self, ids: np.ndarray, size: np.ndarray) -> np.ndarray:
        """Weights that give every patient the same total sampling mass (size-proportional inside a patient)."""
        pat = self.rec_pat[ids]
        tot = np.zeros(int(pat.max()) + 1 if len(pat) else 1, dtype=np.float64)
        np.add.at(tot, pat, size.astype(np.float64))
        return (size / np.maximum(tot[pat], 1e-12)).astype(np.float32)

    def sample_crops(self, pool: np.ndarray, B: int, L: int, gen: torch.Generator, boundary_frac: float = 0.5,
                     pat_balance: bool = False, aug: float = 1.0):
        """Random training crops from the records in `pool`: time-uniform and boundary-centred mixed.
        pat_balance: every patient gets the same sampling mass (both for the uniform and the boundary part)."""
        dev = self.device
        if not hasattr(self, "_pool_cache") or self._pool_cache[0] is not pool or self._pool_cache[1] != pat_balance:
            n = np.array([self.recs[i].n for i in pool], dtype=np.float64)
            tmask = np.isin(self.trans_rec, pool)
            trec = self.trans_rec[tmask]
            if pat_balance:
                w = self._patient_share(np.asarray(pool), n)
                tw = self._patient_share(trec, np.ones(len(trec)))
            else:
                w, tw = n.astype(np.float32), None
            self._pool_cache = (pool, pat_balance, torch.as_tensor(pool, device=dev),
                                torch.as_tensor(w, dtype=torch.float, device=dev),
                                torch.as_tensor(self.trans_pos[tmask], device=dev), torch.as_tensor(trec, device=dev),
                                None if tw is None else torch.as_tensor(tw, dtype=torch.float, device=dev))
        _, _, pool_t, w, tpos, trec, tw = self._pool_cache
        nb = int(round(B * boundary_frac)) if len(tpos) else 0
        rec_u = pool_t[torch.multinomial(w, B - nb, replacement=True, generator=gen)]
        n_u = self.rec_n[rec_u]
        start_u = (torch.rand(B - nb, device=dev, generator=gen) * (n_u - L).clamp(min=0).float()).long()
        if nb:
            if tw is None:
                j = torch.randint(len(tpos), (nb,), device=dev, generator=gen)
            else:
                j = torch.multinomial(tw, nb, replacement=True, generator=gen)
            rec_b = trec[j]
            p = tpos[j] - self.rec_off[rec_b]
            start_b = p - (L * (0.1 + 0.8 * torch.rand(nb, device=dev, generator=gen))).long()
            start_b = start_b.clamp(min=0).minimum((self.rec_n[rec_b] - L).clamp(min=0))
            rec, start = torch.cat([rec_u, rec_b]), torch.cat([start_u, start_b])
        else:
            rec, start = rec_u, start_u
        ch = torch.randint(2, (B,), device=dev, generator=gen)
        x, y, valid = self.gather(rec, start, ch, L)
        self.last_crop = (rec, start, ch)                 # for inputs that are gathered separately (RR trace)
        return augment(x, gen, aug), y

    def sample_beats(self, pool: np.ndarray, B: int, gen: torch.Generator, pos_frac: float = 0.5,
                     pat_balance: bool = False):
        """Random beats (global beat indices) from the records in `pool`; pos_frac of them are AF beats.
        pat_balance: inside each class a patient is drawn first (uniformly), then one of that patient's beats."""
        dev = self.device
        if not hasattr(self, "_beat_cache") or self._beat_cache[0] is not pool or self._beat_cache[1] != pat_balance:
            m = torch.isin(self.beat_rec, torch.as_tensor(pool, device=dev))
            groups = []
            for cls in (1, 0):
                idx = torch.nonzero(m & (self.beat_lab == cls)).squeeze(1)
                off = cnt = None
                if pat_balance and len(idx):
                    pat = self.rec_pat[self.beat_rec[idx].cpu().numpy()]
                    order = np.argsort(pat, kind="stable")
                    idx = idx[torch.as_tensor(order, device=dev)]
                    _, first, count = np.unique(pat[order], return_index=True, return_counts=True)
                    off, cnt = torch.as_tensor(first, device=dev), torch.as_tensor(count, device=dev)
                groups.append((idx, off, cnt))
            self._beat_cache = (pool, pat_balance, groups[0], groups[1])
        _, _, pos, neg = self._beat_cache

        def draw(group, k):
            idx, off, cnt = group
            if off is None:
                return idx[torch.randint(len(idx), (k,), device=dev, generator=gen)]
            q = torch.randint(len(off), (k,), device=dev, generator=gen)
            within = (torch.rand(k, device=dev, generator=gen) * cnt[q].float()).long().minimum(cnt[q] - 1)
            return idx[off[q] + within]

        k = int(round(B * pos_frac)) if len(pos[0]) else 0
        parts = [draw(neg, B - k)]
        if k:
            parts.append(draw(pos, k))
        return torch.cat(parts)

    def beat_windows(self, gidx: torch.Tensor, L: int, ch: torch.Tensor):
        rec = self.beat_rec[gidx]
        start = self.beat_idx[gidx] - L // 2
        x, _, _ = self.gather(rec, start, ch, L)
        return x, self.beat_lab[gidx]

    def rr_features(self, gidx: torch.Tensor) -> torch.Tensor:
        """Per-beat input of the RR sequence model: clipped RR, its change, and RR relative to a local mean."""
        rr = self.rr[gidx].clamp(0.2, 3.0)
        first = gidx == self.rec_boff[self.beat_rec[gidx]]            # never look into the previous record
        prev = torch.where(first, rr, self.rr[(gidx - 1).clamp(min=0)].clamp(0.2, 3.0))
        return torch.stack([rr - 0.8, rr - prev, torch.log(rr / prev)], dim=-1)

    def sample_rr_seqs(self, pool: np.ndarray, B: int, T: int, gen: torch.Generator, pat_balance: bool = False):
        dev = self.device
        pool_t = torch.as_tensor(pool, device=dev)
        w = self.rec_nb[pool_t].float()                                # records without beats are never drawn
        if pat_balance:
            w = torch.as_tensor(self._patient_share(np.asarray(pool), w.cpu().numpy()), dtype=torch.float, device=dev)
        rec = pool_t[torch.multinomial(w, B, replacement=True, generator=gen)]
        nb = self.rec_nb[rec]
        start = (torch.rand(B, device=dev, generator=gen) * (nb - T).clamp(min=0).float()).long()
        pos = start[:, None] + torch.arange(T, device=dev)[None, :]
        valid = pos < nb[:, None]
        g = self.rec_boff[rec][:, None] + pos.minimum((nb - 1).clamp(min=0)[:, None])
        y = torch.where(valid, self.beat_lab[g], torch.full_like(self.beat_lab[g], -1))
        return self.rr_features(g), y


def rr_trace(beats_s: np.ndarray, n10: int) -> np.ndarray:
    """See DevData.build_rr10. beats_s: beat times in seconds; returns float32 [n10, 3]."""
    f = np.zeros((n10, 3), dtype=np.float32)
    if len(beats_s) < 2 or n10 == 0:
        return f
    t = (np.arange(n10) + 0.5) / OUT_HZ
    j = np.searchsorted(beats_s, t, side="right") - 1          # index of the last beat at or before t
    ok = j >= 1
    jj = np.clip(j, 1, len(beats_s) - 1)
    rr = beats_s[jj] - beats_s[jj - 1]
    prev = beats_s[jj - 1] - beats_s[np.clip(jj - 2, 0, None)]
    prev = np.where(jj >= 2, prev, rr)
    since = t - beats_s[jj]
    f[:, 0] = (np.clip(rr, 0.2, 3.0) - 0.8) / 0.3
    f[:, 1] = np.clip(rr - prev, -1.0, 1.0) / 0.2
    f[:, 2] = np.clip(since, 0.0, 3.0) - 0.4
    f[~ok] = 0.0
    return f


def augment(x: torch.Tensor, gen: torch.Generator, strength: float = 1.0) -> torch.Tensor:
    """The same light augmentation for every waveform model: amplitude scale, polarity flip, noise.
    strength 1 is the default; larger values widen the scale range and raise the flip rate and the noise."""
    B = x.shape[0]
    dev = x.device
    if strength == 1.0:
        scale = 0.7 + 0.7 * torch.rand(B, 1, device=dev, generator=gen)
        p_flip, sd = 0.3, 0.05
    else:
        lo, hi = math.log(0.7) * strength, math.log(1.4) * strength
        scale = torch.exp(lo + (hi - lo) * torch.rand(B, 1, device=dev, generator=gen))
        p_flip, sd = min(0.5, 0.3 * strength), 0.05 * strength
    flip = (torch.rand(B, 1, device=dev, generator=gen) < p_flip).float() * -2 + 1
    noise = sd * torch.randn(x.shape, device=dev, generator=gen)
    return x * scale * flip + noise


def beat_probs_to_grid(beats_s: np.ndarray, p: np.ndarray, n10: int, max_gap_s: float = 2.5) -> np.ndarray:
    """Per-beat probabilities -> output grid: every grid point takes the nearest beat's value (0 if none near)."""
    out = np.zeros(n10, dtype=np.float32)
    if len(beats_s) == 0:
        return out
    t = (np.arange(n10) + 0.5) / OUT_HZ
    j = np.clip(np.searchsorted(beats_s, t), 1, len(beats_s) - 1) if len(beats_s) > 1 else np.zeros(n10, int)
    if len(beats_s) > 1:
        j = np.where(np.abs(t - beats_s[j - 1]) <= np.abs(beats_s[j] - t), j - 1, j)
    near = np.abs(beats_s[j] - t) <= max_gap_s
    out[near] = p[j][near]
    return out
