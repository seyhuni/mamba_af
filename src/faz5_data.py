"""Phase 5 data access: the internal test set and the external databases, for inference and for scoring.

Inference never sees labels. `EvalData` offers the attributes and methods of `DevData` that the inference code of
Phases 3, 4A and 4B uses (signals, beats, RR features), for any database and for a group of recordings that fits in
memory; labels are filled with zeros. Reference labels are built separately, at scoring time, by `reference()`.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from af_data import CPSC, HOP, OUT_HZ, DevData, Rec
from common import BEAT_DIR, ECG_DIR, FS, PROCESSED, QUAL_DIR, SPLITS_JSON
from labels import record_segments

EXTERNAL = ("shdb-af_1.0.1", "ltafdb_1.0.0", "afdb_1.0.0")      # P2: arithmetic mean over these three
NSRDB = "nsrdb_1.0.0"
ALL_SETS = (CPSC,) + EXTERNAL + (NSRDB,)


def meta_of(dataset: str) -> pd.DataFrame:
    """Recordings of a database that take part in Phase 5, in a fixed order."""
    meta = pd.read_parquet(PROCESSED / "meta.parquet")
    meta = meta[meta.dataset == dataset].copy()
    if dataset == CPSC:                                   # internal test set: part 0 of the frozen split
        split = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
        test = {int(r["patient"]) for r in split["patients"] if int(r["part"]) == 0}
        meta = meta[meta.cpsc_patient.astype(int).isin(test)]
    elif dataset != NSRDB:
        meta = meta[meta.has_rhythm.astype(bool)]         # recordings without rhythm annotations cannot be scored
    return meta.sort_values("record").reset_index(drop=True)


def chunks(meta: pd.DataFrame, max_samples: int = 400_000_000) -> list[list[int]]:
    """Row indices grouped so that a group holds at most max_samples samples (long recordings alone)."""
    out, cur, tot = [], [], 0
    for i, n in enumerate(np.maximum(meta.n.to_numpy(), (meta.duration_s.to_numpy() * FS).astype(np.int64))):
        if cur and tot + n > max_samples:
            out.append(cur)
            cur, tot = [], 0
        cur.append(i)
        tot += int(n)
    if cur:
        out.append(cur)
    return out


class EvalData(DevData):
    """A group of recordings of one database on the device (no labels)."""

    def __init__(self, dataset: str, rows: pd.DataFrame, device="cpu"):
        self.device = torch.device(device)
        self.dataset = dataset
        self.recs: list[Rec] = []
        self.has_signal: list[bool] = []
        ecg, beats_s, beat_idx, scales = [], [], [], []
        self.segs, self.refs = {}, {}
        off = off10 = boff = 0
        for i, r in enumerate(rows.itertuples()):
            f = ECG_DIR / dataset / f"{r.key}.npy"
            sig = bool(r.has_signal) and f.exists()
            if sig:
                x = np.load(f)
                n = x.shape[0]
            else:                                          # AFDB 00735 and 03665: beats only; RR models still run
                n = int(round(float(r.duration_s) * FS))
                x = np.zeros((n, 2), dtype=np.int16)
            bf = BEAT_DIR / dataset / f"{r.key}.npy"
            b = np.load(bf).astype(np.float64) if bf.exists() else np.zeros(0)
            bi = np.clip(np.rint(b * FS).astype(np.int64), 0, max(n - 1, 0))
            n10 = int(np.ceil(n / HOP))
            pat = int(r.cpsc_patient) if dataset == CPSC and not pd.isna(r.cpsc_patient) else i
            self.recs.append(Rec(i, r.key, r.record, pat, 0, -1, n, n10, off, off10, boff, len(b), float(r.duration_s)))
            self.has_signal.append(sig)
            scales.append(np.maximum(np.clip(x.astype(np.float32), -5000, 5000).std(axis=0), 10.0) if n else np.full(2, 10.0, np.float32))
            ecg.append(x)
            beats_s.append(b)
            beat_idx.append(bi)
            off += n
            off10 += n10
            boff += len(b)
        self.n_total, self.n10_total, self.nb_total = off, off10, boff
        dev = self.device
        self.ecg = torch.from_numpy(np.concatenate(ecg)).to(dev)
        self.lab = torch.zeros(off, dtype=torch.int8, device=dev)
        self.scale = torch.from_numpy(np.stack(scales).astype(np.float32)).to(dev)
        self.rec_off = torch.tensor([r.off for r in self.recs], device=dev)
        self.rec_n = torch.tensor([r.n for r in self.recs], device=dev)
        self.rec_off10 = torch.tensor([r.off10 for r in self.recs], device=dev)
        self.rec_n10 = torch.tensor([r.n10 for r in self.recs], device=dev)
        self.rec_part = np.zeros(len(self.recs), dtype=int)
        self.rec_pat = np.array([r.patient for r in self.recs])
        self.beats_s = beats_s
        bs = np.concatenate(beat_idx) if boff else np.zeros(0, np.int64)
        self.beat_idx = torch.from_numpy(bs).to(dev)
        self.beat_lab = torch.zeros(boff, dtype=torch.int8, device=dev)
        self.beat_rec = torch.from_numpy(np.repeat(np.arange(len(self.recs)), [r.nb for r in self.recs])).to(dev)
        rr = [np.diff(b, prepend=b[0] - (np.median(np.diff(b)) if len(b) > 1 else 0.8)) if len(b) else np.zeros(0)
              for b in beats_s]
        self.rr = torch.from_numpy(np.concatenate(rr).astype(np.float32) if boff else np.zeros(0, np.float32)).to(dev)
        self.rec_boff = torch.tensor([r.boff for r in self.recs], device=dev)
        self.rec_nb = torch.tensor([r.nb for r in self.recs], device=dev)

    def ids(self, need_signal: bool) -> np.ndarray:
        return np.array([i for i, s in enumerate(self.has_signal) if s or not need_signal], dtype=int)


# ------------------------------------------------------------------ reference labels (scoring time only)
_IV = None


def _intervals():
    global _IV
    if _IV is None:
        iv = pd.read_parquet(PROCESSED / "intervals.parquet")
        _IV = {k: g for k, g in iv.groupby(["dataset", "record"], sort=False)}
    return _IV


def reference(dataset: str, row, variant: str = "primary") -> dict:
    """Scored segments of one recording under the frozen label rules, on the 10 Hz output grid.

    Returns n10, label [n10] (1 AF, 0 non-AF, -1 ignored), ref_ep [k, 2] and ignore [m, 2] (index pairs)."""
    bf = BEAT_DIR / dataset / f"{row.key}.npy"
    b = np.load(bf).astype(np.float64) if bf.exists() else np.zeros(0)
    qf = QUAL_DIR / dataset / f"{row.key}.npy"
    qual = np.load(qf) if qf.exists() else None
    g = _intervals().get((dataset, row.record))
    raw = [] if g is None else list(zip(g.start_s, g.end_s, g.label))
    segs = record_segments(dataset, raw, float(row.duration_s), b, variant=variant, qual=qual)
    n = int(row.n) if int(row.n) > 0 else int(round(float(row.duration_s) * FS))
    n10 = int(np.ceil(n / HOP))
    lab = np.full(n10, -1, dtype=np.int8)
    for s, e, y in segs:
        lab[int(round(s * OUT_HZ)): int(round(e * OUT_HZ))] = y
    if dataset == CPSC:
        lab[lab < 0] = 0                                  # CPSC2021 has no ignored time (as in training)
    from af_eval import runs
    return {"n10": n10, "label": lab, "ref_ep": runs(lab == 1), "ignore": runs(lab < 0), "segs": segs, "beats_s": b}
