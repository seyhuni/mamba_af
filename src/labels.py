"""Label rules (frozen in docs/analiz_plani.md, section 4).

A record's rhythm annotation is a list of raw intervals (start_s, end_s, label). These functions turn
it into scored segments with y in {1: AF, 0: non-AF, -1: ignored}.

Variants
    primary  external sets: AFIB = 1, AFL = ignored
    afl_pos  external sets: AFIB = 1, AFL = 1      (sensitivity analysis)
    afl_neg  external sets: AFIB = 1, AFL = 0      (sensitivity analysis)
CPSC2021 always follows the official challenge definition (AFIB and AFL = 1) and is never modified.
"""
from __future__ import annotations

import numpy as np

UNLABELED = "etiketsiz"
IGNORE = -1


def base_segments(dataset: str, intervals: list[tuple[float, float, str]], duration_s: float,
                  variant: str = "primary") -> list[tuple[float, float, int]]:
    """Map raw labels to y. Returns contiguous segments covering [0, duration_s)."""
    if variant not in ("primary", "afl_pos", "afl_neg"):
        raise ValueError(variant)
    ds = dataset.split("_")[0]
    if not intervals:
        return [(0.0, duration_s, 0 if ds in ("cpsc2021", "nsrdb") else IGNORE)]
    out = []
    for s, e, lab in intervals:
        if ds == "cpsc2021":
            y = 1 if lab in ("AFIB", "AFL") else 0
        elif ds == "nsrdb":
            y = 0
        else:  # shdb-af, ltafdb, afdb
            if lab == "AFIB":
                y = 1
            elif lab == "AFL":
                y = {"primary": IGNORE, "afl_pos": 1, "afl_neg": 0}[variant]
            elif lab == UNLABELED:
                y = IGNORE
            else:
                y = 0
        out.append((float(s), float(e), y))
    return merge_adjacent(out)


def merge_adjacent(segs: list[tuple[float, float, int]]) -> list[tuple[float, float, int]]:
    out: list[tuple[float, float, int]] = []
    for s, e, y in segs:
        if e <= s:
            continue
        if out and out[-1][2] == y and abs(out[-1][1] - s) < 1e-9:
            out[-1] = (out[-1][0], e, y)
        else:
            out.append((s, e, y))
    return out


def n_beats_in(beats_s: np.ndarray, s: float, e: float) -> int:
    return int(np.searchsorted(beats_s, e, side="left") - np.searchsorted(beats_s, s, side="left"))


def harmonise(segs: list[tuple[float, float, int]], beats_s: np.ndarray,
              min_beats: int = 5) -> list[tuple[float, float, int]]:
    """Bring an external annotation to the CPSC2021 episode definition (>= min_beats beats).

    1. a non-AF (y=0) segment with fewer than min_beats beats lying between two AF segments becomes AF
    2. an AF segment with fewer than min_beats beats becomes ignored (it is neither rewarded nor penalised)
    """
    segs = merge_adjacent(segs)
    changed = True
    while changed:                                   # bridging can chain, so iterate to a fixed point
        changed = False
        for i in range(1, len(segs) - 1):
            s, e, y = segs[i]
            if y == 0 and segs[i - 1][2] == 1 and segs[i + 1][2] == 1 and n_beats_in(beats_s, s, e) < min_beats:
                segs[i] = (s, e, 1)
                changed = True
        segs = merge_adjacent(segs)
    segs = [(s, e, IGNORE if (y == 1 and n_beats_in(beats_s, s, e) < min_beats) else y) for s, e, y in segs]
    return merge_adjacent(segs)


def overlay_ignore(segs: list[tuple[float, float, int]], spans: list[tuple[float, float]]) -> list[tuple[float, float, int]]:
    """Set the given time spans to ignored, splitting segments where necessary."""
    if not spans:
        return segs
    cuts = sorted({t for s, e, _ in segs for t in (s, e)} | {t for s, e in spans for t in (s, e)})
    lo, hi = segs[0][0], segs[-1][1]
    cuts = [t for t in cuts if lo <= t <= hi]
    starts = np.array([s for s, _, _ in segs])
    sp = np.array(sorted(spans))
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        mid = (a + b) / 2
        y = segs[int(np.searchsorted(starts, mid, side="right") - 1)][2]
        j = int(np.searchsorted(sp[:, 0], mid, side="right") - 1)
        if j >= 0 and mid < sp[j, 1]:
            y = IGNORE
        out.append((a, b, y))
    return merge_adjacent(out)


def signal_loss_spans(qual: np.ndarray | None, win_s: float = 10.0) -> list[tuple[float, float]]:
    """10-s windows that are flat (quality bit 1) on BOTH channels: no ECG was recorded there."""
    if qual is None or len(qual) == 0:
        return []
    lost = ((qual[:, 0] & 1) & (qual[:, 1] & 1)).astype(bool)
    idx = np.flatnonzero(lost)
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    first = np.r_[idx[0], idx[breaks + 1]]
    last = np.r_[idx[breaks], idx[-1]]
    return [(float(a * win_s), float((b + 1) * win_s)) for a, b in zip(first, last)]


def record_segments(dataset: str, intervals, duration_s: float, beats_s: np.ndarray,
                    variant: str = "primary", qual: np.ndarray | None = None) -> list[tuple[float, float, int]]:
    """The scored segments of one record under the frozen rules.

    qual: the record's quality array (n_windows x 2). When given, windows without signal on both channels
    are ignored in every database except CPSC2021, whose official definition is never modified.
    """
    segs = base_segments(dataset, intervals, duration_s, variant)
    ds = dataset.split("_")[0]
    if ds == "cpsc2021":
        return segs
    if ds != "nsrdb":
        segs = harmonise(segs, np.asarray(beats_s, dtype=float))
    return overlay_ignore(segs, signal_loss_spans(qual))


def episodes(segs: list[tuple[float, float, int]]) -> list[tuple[float, float]]:
    return [(s, e) for s, e, y in segs if y == 1]


def to_mask(segs: list[tuple[float, float, int]], n: int, fs: float) -> np.ndarray:
    """Sample-level labels (int8: 1, 0, -1) at sampling rate fs for n samples."""
    m = np.full(n, IGNORE, dtype=np.int8)
    for s, e, y in segs:
        m[int(round(s * fs)): int(round(e * fs))] = y
    return m
