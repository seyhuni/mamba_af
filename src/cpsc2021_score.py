"""CPSC2021 official score, ported from python_entry/score_2021.py (Xingyao Wang, Chengyu Liu).

The logic is unchanged. Differences from the original file:
  * np.float (removed in NumPy 1.24) is replaced by float
  * the reference is passed as arrays instead of being re-read from the WFDB files
  * predictions are passed in memory instead of through .json files
src/faz2_checks.py verifies on the real data that this port returns the same numbers as the original.
"""
from __future__ import annotations

import numpy as np

R = np.array([[1, -1, -.5], [-2, 1, 0], [-1, 0, 1]])
CLASS_FROM_COMMENT = (("non atrial fibrillation", 0), ("persistent atrial fibrillation", 1),
                      ("paroxysmal atrial fibrillation", 2))


def class_from_comments(comments) -> int:
    for text, cls in CLASS_FROM_COMMENT:
        if text in comments:
            return cls
    raise ValueError("record class not found in header comments")


def reference_from_annotation(ann_sample, ann_aux, comments, sig_len: int) -> dict:
    """Build the reference exactly like RefInfo._load_ref (indices are annotation indices)."""
    note = np.array([a if a is not None else "" for a in ann_aux])
    return {
        "len_sig": int(sig_len),
        "beat_loc": np.asarray(ann_sample, dtype=np.int64),
        "af_starts": np.where((note == "(AFIB") | (note == "(AFL"))[0],
        "af_ends": np.where(note == "(N")[0],
        "class_true": class_from_comments(list(comments)),
    }


def endpoint_score_ranges(ref: dict):
    len_sig, beat_loc, cls = ref["len_sig"], ref["beat_loc"], ref["class_true"]
    onset_range = np.zeros((len_sig,), dtype=float)
    offset_range = np.zeros((len_sig,), dtype=float)
    for af_start in ref["af_starts"]:
        if cls == 2:
            if max(af_start - 1, 0) == 0:
                onset_range[: beat_loc[af_start + 2]] += 1
            elif max(af_start - 2, 0) == 0:
                onset_range[beat_loc[af_start - 1]: beat_loc[af_start + 2]] += 1
                onset_range[: beat_loc[af_start - 1]] += .5
            else:
                onset_range[beat_loc[af_start - 1]: beat_loc[af_start + 2]] += 1
                onset_range[beat_loc[af_start - 2]: beat_loc[af_start - 1]] += .5
            onset_range[beat_loc[af_start + 2]: beat_loc[af_start + 3]] += .5
        elif cls == 1:
            onset_range[: beat_loc[af_start + 2]] += 1
            onset_range[beat_loc[af_start + 2]: beat_loc[af_start + 3]] += .5
    for af_end in ref["af_ends"]:
        if cls == 2:
            if min(af_end + 1, len(beat_loc) - 1) == len(beat_loc) - 1:
                offset_range[beat_loc[af_end - 2]:] += 1
            elif min(af_end + 2, len(beat_loc) - 1) == len(beat_loc) - 1:
                offset_range[beat_loc[af_end - 2]: beat_loc[af_end + 1]] += 1
                offset_range[beat_loc[af_end + 1]:] += 0.5
            else:
                offset_range[beat_loc[af_end - 2]: beat_loc[af_end + 1]] += 1
                offset_range[beat_loc[af_end + 1]: min(beat_loc[af_end + 2], len_sig - 1)] += .5
            offset_range[beat_loc[af_end - 3]: beat_loc[af_end - 2]] += .5
        elif cls == 1:
            offset_range[beat_loc[af_end - 2]:] += 1
            offset_range[beat_loc[af_end - 3]: beat_loc[af_end - 2]] += .5
    return onset_range, offset_range


def predicted_class(endpoints_pred, len_sig: int) -> int:
    ep = np.asarray(endpoints_pred)
    if len(ep) == 0:
        return 0
    if len(ep) == 1 and np.diff(ep)[-1] == len_sig - 1:
        return 1
    return 2


def score_record(ref: dict, endpoints_pred) -> dict:
    """endpoints_pred: [[start_sample, end_sample], ...] in the record's native sample indices."""
    ep = np.asarray(endpoints_pred, dtype=np.int64).reshape(-1, 2)
    cls_pred = predicted_class(ep, ref["len_sig"])
    ur = float(R[int(ref["class_true"]), int(cls_pred)])
    ue = 0.0
    if ref["class_true"] in (1, 2):
        onset_range, offset_range = endpoint_score_ranges(ref)
        for start, end in ep:
            ue += onset_range[int(start)]
            ue += offset_range[int(end)]
        ma, mr = len(ref["af_starts"]), len(ep)
        ue *= ma / max(ma, mr)
    return {"u": ur + ue, "ur": ur, "ue": ue, "class_true": int(ref["class_true"]), "class_pred": int(cls_pred)}


def score_dataset(refs: dict, preds: dict) -> dict:
    """Mean score over the records in preds (same averaging as the official script)."""
    rows = {k: score_record(refs[k], preds[k]) for k in preds}
    u = [r["u"] for r in rows.values()]
    return {"U": float(np.mean(u)) if u else float("nan"), "n": len(u),
            "Ur": float(np.mean([r["ur"] for r in rows.values()])) if u else float("nan"),
            "Ue": float(np.mean([r["ue"] for r in rows.values()])) if u else float("nan"), "per_record": rows}


def perfect_endpoints(ref: dict) -> list[list[int]]:
    """The reference written in the prediction format (used for sanity checks and score ceilings)."""
    b = ref["beat_loc"]
    if ref["class_true"] == 0:
        return []
    if ref["class_true"] == 1:
        return [[0, ref["len_sig"] - 1]]
    return [[int(b[s]), int(min(b[e], ref["len_sig"] - 1))] for s, e in zip(ref["af_starts"], ref["af_ends"])]
