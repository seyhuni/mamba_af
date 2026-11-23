"""Common post-processing and metrics (docs/analiz_plani.md, sections 7 and 9).

All models hand over an AF probability trace on the 10 Hz output grid. From there on everything is shared.
"""
from __future__ import annotations

import numpy as np

import cpsc2021_score as cs

OUT_HZ = 10
GAP_S = 3.0             # fill non-AF gaps shorter than this between AF regions   (fixed, never tuned)
MIN_S = 3.0             # remove AF regions shorter than this                      (fixed, never tuned)
PERSISTENT_FRAC = 0.95  # official score only: more AF than this -> whole record is one episode (fixed)
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def runs(mask: np.ndarray) -> np.ndarray:
    """[start, end) index pairs of the True runs of a boolean vector."""
    if mask.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    d = np.diff(mask.astype(np.int8), prepend=0, append=0)
    return np.stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1)], axis=1)


def postprocess(p: np.ndarray, thr: float, hz: int = OUT_HZ) -> np.ndarray:
    """Probability trace -> AF episodes as [start, end) indices on the output grid."""
    r = runs(p >= thr)
    if len(r) == 0:
        return r
    gap, mn = int(round(GAP_S * hz)), int(round(MIN_S * hz))
    keep = np.r_[True, (r[1:, 0] - r[:-1, 1]) >= gap]            # a new episode starts after a long enough gap
    starts = r[keep, 0]
    ends = r[np.r_[keep[1:], True], 1]
    ep = np.stack([starts, ends], axis=1)
    return ep[(ep[:, 1] - ep[:, 0]) >= mn]


def official_endpoints(ep: np.ndarray, n_out: int, len_sig: int, native_per_out: int) -> list[list[int]]:
    """Episodes on the output grid -> endpoints in native sample indices, with the persistent-AF rule."""
    if len(ep) == 0:
        return []
    if (ep[:, 1] - ep[:, 0]).sum() > PERSISTENT_FRAC * n_out:
        return [[0, len_sig - 1]]
    s = np.minimum(ep[:, 0] * native_per_out, len_sig - 1)
    e = np.minimum(ep[:, 1] * native_per_out - 1, len_sig - 1)
    return np.stack([s, e], axis=1).tolist()


class OfficialScorer:
    """Official CPSC2021 score of one record for many predictions (the score ranges are built once)."""

    def __init__(self, ref: dict):
        self.ref = ref
        self.cls = int(ref["class_true"])
        self.ma = len(ref["af_starts"])
        self.ranges = cs.endpoint_score_ranges(ref) if self.cls in (1, 2) else None

    def score(self, endpoints) -> tuple[float, float, float, int]:
        ep = np.asarray(endpoints, dtype=np.int64).reshape(-1, 2)
        cp = cs.predicted_class(ep, self.ref["len_sig"])
        ur = float(cs.R[self.cls, cp])
        ue = 0.0
        if self.ranges is not None and len(ep):
            on, off = self.ranges
            ue = float(on[ep[:, 0]].sum() + off[ep[:, 1]].sum()) * self.ma / max(self.ma, len(ep))
        return ur + ue, ur, ue, cp


# ------------------------------------------------------------------ episode and duration metrics
def cut_by_ignore(ep: np.ndarray, ignore: np.ndarray) -> np.ndarray:
    """Remove ignored spans from episodes (both arrays are [start, end) in the same unit)."""
    if len(ep) == 0 or len(ignore) == 0:
        return ep
    out = []
    for s, e in ep:
        cur = s
        for a, b in ignore:
            if b <= cur or a >= e:
                continue
            if a > cur:
                out.append((cur, a))
            cur = max(cur, b)
            if cur >= e:
                break
        if cur < e:
            out.append((cur, e))
    return np.array(out, dtype=ep.dtype).reshape(-1, 2)


def match_episodes(ref: np.ndarray, pred: np.ndarray, iou_min: float = 0.5) -> tuple[int, int, int, np.ndarray]:
    """One-to-one matching by IoU (greedy from the best pair). Returns TP, FN, FP and a matched-flag per ref."""
    matched = np.zeros(len(ref), dtype=bool)
    if len(ref) == 0 or len(pred) == 0:
        return 0, len(ref), len(pred), matched
    cand = []
    j0 = 0
    for i, (rs, re) in enumerate(ref):
        while j0 < len(pred) and pred[j0, 1] <= rs:
            j0 += 1
        j = j0
        while j < len(pred) and pred[j, 0] < re:
            inter = min(re, pred[j, 1]) - max(rs, pred[j, 0])
            union = max(re, pred[j, 1]) - min(rs, pred[j, 0])
            if inter > 0 and inter / union >= iou_min:
                cand.append((inter / union, i, j))
            j += 1
    used = set()
    for iou, i, j in sorted(cand, reverse=True):
        if not matched[i] and j not in used:
            matched[i] = True
            used.add(j)
    tp = int(matched.sum())
    return tp, len(ref) - tp, len(pred) - tp, matched


def duration_counts(ref_mask: np.ndarray, pred_mask: np.ndarray, valid: np.ndarray | None = None):
    if valid is not None:
        ref_mask, pred_mask = ref_mask[valid], pred_mask[valid]
    tp = int((ref_mask & pred_mask).sum())
    fp = int((~ref_mask & pred_mask).sum())
    fn = int((ref_mask & ~pred_mask).sum())
    tn = int((~ref_mask & ~pred_mask).sum())
    return tp, fp, fn, tn


def prf(tp, fp, fn) -> dict:
    se = tp / (tp + fn) if tp + fn else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan")
    return {"se": se, "ppv": ppv, "f1": f1}


def mask_from_episodes(ep: np.ndarray, n: int) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for s, e in ep:
        m[s:e] = True
    return m
