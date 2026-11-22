"""Faz 0 - step 3: exploratory analysis of the five extracted databases.

Reads every WFDB header, rhythm annotation and (unless --skip-quality) signal, then writes
    results/eda/kayit_envanteri.csv     one row per record
    results/eda/ritim_araliklari.csv    one row per rhythm interval (start/end in seconds)
    results/eda/aux_note_sayilari.csv   raw annotation strings and their counts
    results/eda/ozet.json               the aggregated numbers used in the report
    figures/eda/*.png
    docs/faz_0_rapor.md                 Turkish phase report (numbers only come from the data)

Usage (from the project root):
    python src/faz0_eda.py
    python src/faz0_eda.py --workers 8
    python src/faz0_eda.py --skip-quality        # headers + annotations only (a few minutes)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATASETS, DOCS, FIGURES, RESULTS, ROOT, SEED, SHORT, ensure_dirs,  # noqa: E402
                    extracted_dir, log_experiment, set_seed, write_json)

BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")
UNLABELED = "etiketsiz"
WIN_S = 10            # quality window length (s)
FLAT_STD_MV = 0.01    # window std below this  -> "flat" (lead-off / zero signal)
HIGH_PTP_MV = 10.0    # window peak-to-peak above this -> "high amplitude" (artefact / saturation)
CPSC_RE = re.compile(r"data_(\d+)_(\d+)$")


# --------------------------------------------------------------------------------------
# per-record worker (runs in a subprocess)
# --------------------------------------------------------------------------------------
def analyse_record(dataset: str, base: str, rel: str, skip_quality: bool) -> dict:
    import wfdb

    out: dict = {"dataset": dataset, "record": rel, "errors": []}
    intervals: list[tuple] = []
    aux_counts: Counter = Counter()
    try:
        h = wfdb.rdheader(base)
    except Exception as e:
        out["errors"].append(f"header: {type(e).__name__}: {e}")
        return {"row": out, "intervals": intervals, "aux": aux_counts}

    fs = float(h.fs)
    sig_len = int(h.sig_len or 0)
    files = set(h.file_name or [])
    has_dat = bool(h.n_sig) and bool(files) and all(
        os.path.exists(os.path.join(os.path.dirname(base), f)) for f in files)
    duration_estimated = False
    if sig_len == 0:
        # header without signal description (e.g. AFDB 00735, 03665): take the record end from
        # the last annotation so that rhythm intervals and AF burden stay defined
        last = 0
        for ext in ("atr", "qrsc", "qrs"):
            if os.path.exists(f"{base}.{ext}"):
                try:
                    smp = wfdb.rdann(base, ext).sample
                    last = max(last, int(smp[-1]) + 1 if len(smp) else 0)
                except Exception as e:
                    out["errors"].append(f"{ext}: {type(e).__name__}: {e}")
        sig_len, duration_estimated = last, last > 0
    out.update(
        fs=fs, n_sig=h.n_sig, sig_len=sig_len, duration_s=sig_len / fs if fs else np.nan,
        duration_estimated=duration_estimated,
        sig_names=";".join(h.sig_name or []), units=";".join(h.units or []),
        comments=" | ".join(h.comments or []),
        has_dat=has_dat,
        has_atr=os.path.exists(base + ".atr"), has_qrs=os.path.exists(base + ".qrs"),
        has_qrsc=os.path.exists(base + ".qrsc"),
    )

    if dataset.startswith("cpsc2021"):
        m = CPSC_RE.search(rel)
        out["cpsc_patient"] = int(m.group(1)) if m else None
        out["cpsc_subset"] = Path(rel).parent.name
        c = out["comments"].lower()
        out["cpsc_class"] = ("non-AF" if "non atrial fibrillation" in c else
                             "persistent AF" if "persistent atrial fibrillation" in c else
                             "paroxysmal AF" if "paroxysmal atrial fibrillation" in c else "bilinmiyor")

    # ---- rhythm annotations (aux_note beginning with "(" marks the start of a rhythm)
    n_beats, beat_src = 0, ""
    if out["has_atr"]:
        try:
            ann = wfdb.rdann(base, "atr")
            changes = []
            for s, sym, aux in zip(ann.sample, ann.symbol, ann.aux_note):
                a = (aux or "").replace("\x00", "").strip()
                if a and a != "None":       # some CPSC2021 files store the literal text "None"
                    aux_counts[a] += 1
                    if a.startswith("("):
                        changes.append((int(s), a[1:].strip() or "?"))
            nb = sum(1 for sym in ann.symbol if sym in BEAT_SYMBOLS)
            if nb:
                n_beats, beat_src = nb, "atr"
            out["n_rhythm_marks"] = len(changes)
            raw = []
            if not changes:
                raw.append((0, sig_len, UNLABELED))
            else:
                if changes[0][0] > 0:
                    raw.append((0, changes[0][0], UNLABELED))
                for i, (s, lab) in enumerate(changes):
                    e = changes[i + 1][0] if i + 1 < len(changes) else sig_len
                    if e > s:
                        raw.append((s, e, lab))
            for s, e, lab in raw:                       # merge consecutive identical labels
                if intervals and intervals[-1][2] == lab and intervals[-1][1] == s:
                    intervals[-1] = (intervals[-1][0], e, lab)
                else:
                    intervals.append((s, e, lab))
        except Exception as e:
            out["errors"].append(f"atr: {type(e).__name__}: {e}")
    if not n_beats:
        for ext in ("qrsc", "qrs"):
            if os.path.exists(f"{base}.{ext}"):
                try:
                    n_beats, beat_src = len(wfdb.rdann(base, ext).sample), ext
                    break
                except Exception as e:
                    out["errors"].append(f"{ext}: {type(e).__name__}: {e}")
    out["n_beats"], out["beat_source"] = n_beats, beat_src
    if n_beats and out["duration_s"]:
        out["mean_hr_bpm"] = n_beats / out["duration_s"] * 60

    def dur(label):
        return sum(e - s for s, e, lab in intervals if lab == label) / fs

    af = [(s, e) for s, e, lab in intervals if lab == "AFIB"]
    out["af_s"], out["afl_s"] = dur("AFIB"), dur("AFL")
    out["n_af_episodes"] = len(af)
    out["n_afl_episodes"] = sum(1 for *_, lab in intervals if lab == "AFL")
    out["af_burden_pct"] = out["af_s"] / out["duration_s"] * 100 if out["duration_s"] else np.nan

    # ---- crude signal-quality flags on 10-s windows, read in 1-hour chunks
    if out["has_dat"] and not skip_quality and sig_len > 0:
        try:
            win = int(round(WIN_S * fs))
            chunk = win * 360
            nch = min(h.n_sig, 2)
            stds = [[] for _ in range(nch)]
            n_win = 0
            flat = np.zeros(nch)
            high = np.zeros(nch)
            bad = np.zeros(nch)
            n_nan = 0
            for a in range(0, sig_len - win + 1, chunk):
                b = min(a + chunk, sig_len)
                b = a + (b - a) // win * win
                x = wfdb.rdrecord(base, sampfrom=a, sampto=b, physical=True, return_res=32).p_signal
                n_nan += int(np.isnan(x[:, :nch]).sum())
                w = x[:, :nch].reshape(-1, win, nch)
                with np.errstate(invalid="ignore"):
                    sd = np.nanstd(w, axis=1)
                    pp = np.nanmax(w, axis=1) - np.nanmin(w, axis=1)
                has_nan = np.isnan(w).any(axis=1)
                f_, h_ = sd < FLAT_STD_MV, pp > HIGH_PTP_MV
                n_win += w.shape[0]
                flat += f_.sum(0)
                high += h_.sum(0)
                bad += (f_ | h_ | has_nan).sum(0)
                for c in range(nch):
                    stds[c].append(sd[:, c])
            if n_win:
                out["q_windows"] = n_win
                out["q_nan_pct"] = n_nan / (n_win * win * nch) * 100
                for c in range(nch):
                    out[f"q_flat_pct_ch{c + 1}"] = flat[c] / n_win * 100
                    out[f"q_highamp_pct_ch{c + 1}"] = high[c] / n_win * 100
                    out[f"q_bad_pct_ch{c + 1}"] = bad[c] / n_win * 100
                    out[f"q_std_median_ch{c + 1}"] = float(np.nanmedian(np.concatenate(stds[c])))
        except Exception as e:
            out["errors"].append(f"signal: {type(e).__name__}: {e}")

    return {"row": out,
            "intervals": [(dataset, rel, lab, s / fs, e / fs, (e - s) / fs) for s, e, lab in intervals],
            "aux": aux_counts}


# --------------------------------------------------------------------------------------
# aggregation helpers
# --------------------------------------------------------------------------------------
def fmt(x, nd=1):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}".replace(",", ".")
    return f"{x:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def uniq(series) -> str:
    vals = sorted(set(series.dropna().tolist()))
    return ", ".join(f"{v:g}" if isinstance(v, (float, int)) else str(v) for v in vals) or "-"


def af_runs(labels, durs, gap_s: float) -> list[float]:
    """AFIB run lengths (s) when non-AFIB gaps shorter than gap_s between two AFIB intervals are bridged."""
    is_af = [lab == "AFIB" for lab in labels]
    n = len(is_af)
    for i in range(1, n - 1):
        if not is_af[i] and labels[i - 1] == "AFIB" and labels[i + 1] == "AFIB" and durs[i] < gap_s:
            is_af[i] = True
    runs, cur, on = [], 0.0, False
    for a, dd in zip(is_af, durs):
        if a:
            cur, on = cur + dd, True
        elif on:
            runs.append(cur)
            cur, on = 0.0, False
    if on:
        runs.append(cur)
    return runs


def summarise(inv: pd.DataFrame, iv: pd.DataFrame) -> dict:
    summ: dict = {}
    for ds in DATASETS:
        d = inv[inv.dataset == ds]
        if d.empty:
            continue
        ann = d[d.has_atr]
        ep = iv[(iv.dataset == ds) & (iv.label == "AFIB")]
        afl = iv[(iv.dataset == ds) & (iv.label == "AFL")]
        s: dict = {
            "n_records": int(len(d)),
            "n_with_signal": int(d.has_dat.sum()),
            "n_with_rhythm_ann": int(len(ann)),
            "fs": uniq(d.fs), "n_sig": uniq(d.n_sig),
            "sig_names": "; ".join(f"{k if isinstance(k, str) and k else 'sinyal yok'} (x{v})"
                                   for k, v in Counter(d.sig_names.fillna("")).most_common(4)),
            "units": uniq(d.units[d.units.fillna("") != ""]),
            "total_hours": float(d.duration_s.sum() / 3600),
            "dur_median_min": float(d.duration_s.median() / 60),
            "dur_min_min": float(d.duration_s.min() / 60),
            "dur_max_min": float(d.duration_s.max() / 60),
            "annotated_hours": float(ann.duration_s.sum() / 3600),
            "n_records_with_af": int((ann.n_af_episodes > 0).sum()),
            "n_af_episodes": int(len(ep)),
            "af_hours": float(ep.dur_s.sum() / 3600),
            "af_burden_overall_pct": (float(ep.dur_s.sum() / ann.duration_s.sum() * 100)
                                      if len(ann) and ann.duration_s.sum() > 0 else None),
            "n_afl_episodes": int(len(afl)),
            "afl_hours": float(afl.dur_s.sum() / 3600),
            "n_beats": int(d.n_beats.sum()),
            "beat_sources": "; ".join(f"{k or 'yok'} (x{v})" for k, v in Counter(d.beat_source).most_common()),
        }
        if len(ep):
            q = ep.dur_s.quantile([0.25, 0.5, 0.75])
            s.update(af_ep_median_s=float(q[0.5]), af_ep_q1_s=float(q[0.25]), af_ep_q3_s=float(q[0.75]),
                     af_ep_min_s=float(ep.dur_s.min()), af_ep_max_s=float(ep.dur_s.max()),
                     n_af_ep_lt30s=int((ep.dur_s < 30).sum()), n_af_ep_lt5min=int((ep.dur_s < 300).sum()),
                     n_af_ep_ge30min=int((ep.dur_s >= 1800).sum()))
        lab = iv[iv.dataset == ds].groupby("label").dur_s.agg(["sum", "count"]).sort_values("sum", ascending=False)
        s["label_hours"] = {k: float(v) / 3600 for k, v in lab["sum"].items()}
        s["label_intervals"] = {k: int(v) for k, v in lab["count"].items()}
        qcols = [c for c in d.columns if c.startswith("q_") and c != "q_windows"]
        if "q_windows" in d and d.q_windows.notna().any():
            s["quality"] = {c: {"median": float(d[c].median()), "mean": float(d[c].mean()),
                                "max": float(d[c].max())} for c in qcols if d[c].notna().any()}
            s["n_records_bad_gt20pct_ch1"] = int((d.get("q_bad_pct_ch1", pd.Series(dtype=float)) > 20).sum())
        # record categories by AF burden, unlabeled lead-in, sensitivity of episode count to bridging
        b = ann[ann.duration_s > 0].af_burden_pct
        s["n_rec_no_af"] = int((b == 0).sum())
        s["n_rec_af_partial"] = int(((b > 0) & (b < 95)).sum())
        s["n_rec_af_ge95"] = int((b >= 95).sum())
        head = iv[(iv.dataset == ds) & (iv.label == UNLABELED) & (iv.start_s == 0)]
        s["unlabeled_head_median_s"] = float(head.dur_s.median()) if len(head) else None
        s["unlabeled_head_max_s"] = float(head.dur_s.max()) if len(head) else None
        s["unlabeled_head_max_record"] = str(head.loc[head.dur_s.idxmax(), "record"]) if len(head) else None
        s["bridging"] = {}
        for gap in (0, 5, 30):
            runs = []
            for _, g in iv[iv.dataset == ds].groupby("record", sort=False):
                runs += af_runs(g.label.values, g.dur_s.values, gap)
            runs = np.array(runs)
            s["bridging"][str(gap)] = {"n": int(len(runs)),
                                       "median_s": float(np.median(runs)) if len(runs) else None,
                                       "lt30s": int((runs < 30).sum())}
        nodat = d[~d.has_dat]
        s["records_without_signal"] = nodat.record.astype(str).tolist()
        if "q_bad_pct_ch1" in d and "q_bad_pct_ch2" in d:
            worst = d.assign(w_bad=d[["q_bad_pct_ch1", "q_bad_pct_ch2"]].max(axis=1)).nlargest(3, "w_bad")
            s["quality_worst"] = [{"record": str(r.record), "bad_pct_ch1": float(r.q_bad_pct_ch1),
                                   "bad_pct_ch2": float(r.q_bad_pct_ch2),
                                   "std_median_ch1": float(r.q_std_median_ch1),
                                   "std_median_ch2": float(r.q_std_median_ch2)}
                                  for r in worst.itertuples() if np.isfinite(r.w_bad) and r.w_bad > 0]
        summ[ds] = s

    c = inv[inv.dataset == "cpsc2021_1.0.0"]
    if len(c):
        per_pat = c.groupby("cpsc_patient")
        pat_classes = per_pat.cpsc_class.agg(lambda x: " + ".join(sorted(set(x))))
        summ["cpsc_detail"] = {
            "n_patients": int(per_pat.ngroups),
            "records_per_patient_median": float(per_pat.size().median()),
            "records_per_patient_min": int(per_pat.size().min()),
            "records_per_patient_max": int(per_pat.size().max()),
            "class_by_record": {k: int(v) for k, v in c.cpsc_class.value_counts().items()},
            "class_combo_by_patient": {k: int(v) for k, v in pat_classes.value_counts().items()},
            "n_patients_mixed_class": int((per_pat.cpsc_class.nunique() > 1).sum()),
            "subset_records": {k: int(v) for k, v in c.cpsc_subset.value_counts().items()},
            "subset_patients": {k: int(v) for k, v in c.groupby("cpsc_subset").cpsc_patient.nunique().items()},
            "n_patients_in_both_subsets": int((per_pat.cpsc_subset.nunique() > 1).sum()),
            "hours_by_class": {k: float(v) / 3600 for k, v in c.groupby("cpsc_class").duration_s.sum().items()},
        }
        cd = summ["cpsc_detail"]
        par = c[c.cpsc_class == "paroxysmal AF"]
        cd["length_thresholds"] = {
            str(t): {"n_records": int((c.duration_s >= t).sum()),
                     "pct_records": float((c.duration_s >= t).mean() * 100),
                     "pct_hours": float(c.duration_s[c.duration_s >= t].sum() / c.duration_s.sum() * 100),
                     "n_paroxysmal_records": int((par.duration_s >= t).sum()),
                     "n_patients": int(c[c.duration_s >= t].cpsc_patient.nunique())}
            for t in (60, 300, 1800, 3600)}
        ci = iv[(iv.dataset == "cpsc2021_1.0.0") & iv.record.isin(par.record) & iv.label.isin(["AFIB", "AFL"])]
        cd["paroxysmal"] = {
            "n_records": int(len(par)), "n_patients": int(par.cpsc_patient.nunique()),
            "record_median_min": float(par.duration_s.median() / 60),
            "n_episodes_afib_or_afl": int(len(ci)),
            "episode_median_s": float(ci.dur_s.median()) if len(ci) else None,
            "episode_q1_s": float(ci.dur_s.quantile(0.25)) if len(ci) else None,
            "episode_q3_s": float(ci.dur_s.quantile(0.75)) if len(ci) else None,
            "n_episodes_lt30s": int((ci.dur_s < 30).sum()),
            "n_records_afl_only": int(((par.n_af_episodes == 0) & (par.n_afl_episodes > 0)).sum()),
            "n_records_with_afl": int((par.n_afl_episodes > 0).sum()),
            "patients_with_afl": sorted(int(x) for x in c[c.n_afl_episodes > 0].cpsc_patient.unique()),
        }
        pat_h = per_pat.duration_s.sum() / 3600
        cd["patient_hours_median"] = float(pat_h.median())
        cd["patient_hours_min"] = float(pat_h.min())
        cd["patient_hours_max"] = float(pat_h.max())
    return summ


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
DS_COLOR = dict(zip(DATASETS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
LABEL_COLOR = {"AFIB": "#2a78d6", "AFL": "#eb6834", "Diğer etiketli ritim": "#1baf7a", "Etiketsiz": "#c9c8c2"}


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "font.size": 9, "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def make_figures(inv: pd.DataFrame, iv: pd.DataFrame, out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style()
    out.mkdir(parents=True, exist_ok=True)
    made = []
    present = [d for d in DATASETS if (inv.dataset == d).any()]
    rng = np.random.default_rng(SEED)

    def save(fig, name):
        fig.savefig(out / name)
        plt.close(fig)
        made.append(name)

    # 1) record durations
    fig, ax = plt.subplots(figsize=(7.2, 0.62 * len(present) + 1.3))
    for i, ds in enumerate(present):
        v = inv[inv.dataset == ds].duration_s.dropna().values / 3600
        v = v[v > 0]
        ax.scatter(v, i + rng.uniform(-0.22, 0.22, len(v)), s=9, color=DS_COLOR[ds], alpha=0.45, linewidths=0)
        if len(v):
            ax.plot([np.median(v)] * 2, [i - 0.34, i + 0.34], color=INK, lw=1.6)
    ax.set_yticks(range(len(present)), [f"{SHORT[d]} (n={int((inv.dataset == d).sum())})" for d in present])
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Kayıt süresi (saat, log ölçek) - siyah çizgi: medyan")
    ax.set_title("Kayıt süreleri")
    save(fig, "fig1_kayit_sureleri.png")

    # 2) AF episode durations (small multiples, shared log x-axis)
    ep = iv[iv.label == "AFIB"]
    with_af = [d for d in present if (ep.dataset == d).any()]
    if with_af:
        lo = max(0.5, ep.dur_s.min())
        bins = np.logspace(np.log10(lo), np.log10(max(ep.dur_s.max(), lo * 10)), 41)
        fig, axes = plt.subplots(len(with_af), 1, figsize=(7.2, 1.55 * len(with_af) + 0.9), sharex=True,
                                 squeeze=False)
        for ax, ds in zip(axes[:, 0], with_af):
            v = ep[ep.dataset == ds].dur_s.values
            ax.hist(v, bins=bins, color=DS_COLOR[ds], edgecolor=SURFACE, linewidth=0.6)
            ax.set_xscale("log")
            ax.set_title(f"{SHORT[ds]} - {len(v)} AF atağı, medyan {np.median(v):.0f} sn", fontsize=9.5)
            ax.set_ylabel("Atak sayısı")
            for x in (30, 300, 1800):
                ax.axvline(x, color=MUTED, lw=0.8, ls=(0, (3, 3)))
            ax.grid(axis="x", visible=False)
        top = axes[0, 0]
        for x, t in ((30, "30 sn"), (300, "5 dk"), (1800, "30 dk")):
            top.annotate(t, (x, 1.0), xycoords=("data", "axes fraction"), xytext=(2, -9),
                         textcoords="offset points", fontsize=7.5, color=MUTED)
        axes[-1, 0].set_xlabel("AF atak süresi (saniye, log ölçek) - kesikli çizgiler: bağlam ablasyonu uzunlukları")
        fig.suptitle("AF atak süresi dağılımı", x=0.01, ha="left", fontsize=11, fontweight="bold")
        fig.tight_layout()
        save(fig, "fig2_af_atak_sureleri.png")

    # 3) per-record AF burden
    ann = inv[inv.has_atr & inv.af_burden_pct.notna()]
    with_ann = [d for d in present if (ann.dataset == d).any() and not d.startswith("nsrdb")]
    if with_ann:
        fig, axes = plt.subplots(1, len(with_ann), figsize=(2.6 * len(with_ann) + 0.6, 2.7), sharey=False,
                                 squeeze=False)
        for ax, ds in zip(axes[0], with_ann):
            v = ann[ann.dataset == ds].af_burden_pct.clip(0, 100).values
            ax.hist(v, bins=np.linspace(0, 100, 21), color=DS_COLOR[ds], edgecolor=SURFACE, linewidth=0.6)
            ax.set_title(f"{SHORT[ds]} (n={len(v)})", fontsize=9.5)
            ax.set_xlabel("AF yükü (%)")
            ax.grid(axis="x", visible=False)
        axes[0, 0].set_ylabel("Kayıt sayısı")
        fig.suptitle("Kayıt başına AF yükü (AFIB süresi / kayıt süresi)", x=0.01, ha="left", fontsize=11,
                     fontweight="bold")
        fig.tight_layout()
        save(fig, "fig3_af_yuku.png")

    # 4) CPSC2021 classes by record and by patient
    c = inv[inv.dataset == "cpsc2021_1.0.0"]
    if len(c):
        order = ["non-AF", "paroxysmal AF", "persistent AF", "bilinmiyor"]
        rec = c.cpsc_class.value_counts()
        pat = c.groupby("cpsc_patient").cpsc_class.agg(
            lambda x: "paroxysmal AF" if "paroxysmal AF" in set(x) else
            "persistent AF" if "persistent AF" in set(x) else sorted(set(x))[0]).value_counts()
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
        for ax, s, title in ((axes[0], rec, "Kayıt sayısı"), (axes[1], pat, "Hasta sayısı*")):
            keys = [k for k in order if k in s.index]
            bars = ax.barh(keys, [s[k] for k in keys], color=DS_COLOR["cpsc2021_1.0.0"], height=0.55)
            ax.bar_label(bars, padding=3, color=INK, fontsize=9)
            ax.invert_yaxis()
            ax.set_title(title, fontsize=9.5)
            ax.grid(axis="y", visible=False)
            ax.margins(x=0.15)
        fig.suptitle("CPSC2021 sınıf dağılımı", x=0.01, ha="left", fontsize=11, fontweight="bold")
        fig.text(0.01, -0.04, "* Hasta sınıfı: kayıtlarından biri paroksismal ise paroksismal, değilse kalıcı AF varsa kalıcı.",
                 fontsize=7.5, color=MUTED)
        fig.tight_layout()
        save(fig, "fig4_cpsc_siniflar.png")

    # 5) share of time by rhythm label (records with a rhythm annotation file)
    rows = []
    for ds in present:
        d = iv[iv.dataset == ds]
        tot = d.dur_s.sum()
        if tot <= 0:
            continue
        g = d.groupby("label").dur_s.sum()
        a, f, u = g.get("AFIB", 0.0), g.get("AFL", 0.0), g.get(UNLABELED, 0.0)
        rows.append((ds, a / tot * 100, f / tot * 100, (tot - a - f - u) / tot * 100, u / tot * 100))
    if rows:
        fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(rows) + 1.5))
        left = np.zeros(len(rows))
        names = [SHORT[r[0]] for r in rows]
        for j, lab in enumerate(LABEL_COLOR):
            vals = np.array([r[j + 1] for r in rows])
            ax.barh(names, vals, left=left, color=LABEL_COLOR[lab], edgecolor=SURFACE, linewidth=1.5,
                    height=0.6, label=lab)
            for y, (v, l0) in enumerate(zip(vals, left)):
                if v >= 6:
                    ax.text(l0 + v / 2, y, f"%{v:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if lab in ("AFIB", "AFL") else INK)
            left += vals
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Ritim etiketli kayıtların toplam süresindeki pay (%)")
        ax.grid(axis="y", visible=False)
        ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
        ax.set_title("Ritim etiketlerinin süre payı", pad=24)
        save(fig, "fig5_ritim_dagilimi.png")

    # 6) example ECG strips around the first suitable AF onset of each database
    try:
        import wfdb
        ex = []
        for ds in with_af:
            cand = ep[(ep.dataset == ds) & (ep.start_s > 15) & (ep.dur_s > 15)].sort_values(["record", "start_s"])
            ok = inv[(inv.dataset == ds) & inv.has_dat].set_index("record")
            for _, r in cand.iterrows():
                if r.record in ok.index:
                    ex.append((ds, r.record, r.start_s, float(ok.loc[r.record, "fs"])))
                    break
        if ex:
            strips = []
            for ds, rec, onset, fs in ex:
                try:
                    a, b = int((onset - 10) * fs), int((onset + 10) * fs)
                    x = wfdb.rdrecord(str(extracted_dir(ds) / rec), sampfrom=a, sampto=b, channels=[0],
                                      physical=True).p_signal[:, 0]
                    strips.append((ds, rec, onset, fs, x))
                except Exception as e:
                    print(f"  (örnek şerit atlandı: {SHORT[ds]} {rec}: {type(e).__name__}: {e})")
            if not strips:
                raise RuntimeError("hiçbir örnek okunamadı")
            fig, axes = plt.subplots(len(strips), 1, figsize=(7.2, 1.5 * len(strips) + 0.8), squeeze=False)
            for ax, (ds, rec, onset, fs, x) in zip(axes[:, 0], strips):
                t = np.arange(len(x)) / fs - 10
                ax.plot(t, x, color=DS_COLOR[ds], lw=0.7)
                ax.axvline(0, color=INK, lw=1.0, ls=(0, (3, 3)))
                ax.set_title(f"{SHORT[ds]} - kayıt {rec}, AF başlangıcı t = {onset:.1f} sn", fontsize=9)
                ax.set_ylabel("mV")
                ax.grid(visible=False)
                ax.margins(x=0)
            axes[-1, 0].set_xlabel("AF başlangıç etiketine göre zaman (sn) - 1. kanal, ham sinyal")
            fig.suptitle("Örnek AF başlangıçları", x=0.01, ha="left", fontsize=11, fontweight="bold")
            fig.tight_layout()
            save(fig, "fig6_ornek_af_baslangici.png")
    except Exception as e:
        print("  (örnek şerit şekli üretilemedi:", type(e).__name__, e, ")")
    return made


# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------
def write_report(summ: dict, inv: pd.DataFrame, aux: pd.DataFrame, figs: list[str], args, seconds: float):
    def load(p):
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    env = load(RESULTS / "faz0" / "ortam.json")
    ver = load(RESULTS / "faz0" / "veri_dogrulama.json")
    L = ["# Faz 0 raporu: kurulum ve veri hazırlığı", "",
         f"Üretim: `src/faz0_eda.py`, {time.strftime('%Y-%m-%d %H:%M')}. Bu dosyadaki bütün sayılar "
         "açılan veriden hesaplanmıştır; elle yazılmış sayı yoktur. Ham tablolar `results/eda/` altındadır.", ""]

    L += ["## 1. Ortam ve GPU", ""]
    if env:
        smi = env.get("nvidia_smi", {})
        L.append(md_table(["Öğe", "Değer"], [
            ["Python", env.get("python")], ["PyTorch", env.get("torch")],
            ["PyTorch CUDA derlemesi", env.get("torch_cuda_build")],
            ["NVIDIA sürücüsü", smi.get("driver_version", "doğrulanamadı")],
            ["GPU", env.get("gpu_name", "-")], ["VRAM (GB)", env.get("vram_gb", "-")],
            ["Mimari bu derlemede destekleniyor", env.get("arch_supported_by_build", "-")],
            ["GPU matris çarpımı doğru", env.get("matmul_ok", "-")],
            ["4096x4096 matris çarpımı (ms)", env.get("matmul_4096_ms", "-")],
            ["bf16 autocast", env.get("bf16_autocast_ok", "-")],
            ["GPU kullanılabilir", env.get("gpu_usable", "-")]]))
    else:
        L.append("`results/faz0/ortam.json` bulunamadı; önce `python src/faz0_check_gpu.py` çalıştırılmalı.")

    L += ["", "## 2. Veri bütünlüğü", ""]
    if ver:
        L.append(md_table(
            ["Veri seti", "Durum", "Arşiv SHA-256", "Üye SHA-256 (eşleşen/liste)", "Uyuşmayan", "Eksik", "Açılmış boyut (GB)"],
            [[r.get("dataset"), r.get("status"),
              {True: "eşleşti", False: "EŞLEŞMEDİ", None: "beklenen değer yok"}[r.get("archive_sha256_match")],
              f"{r.get('sha256_verified_members', '-')}/{r.get('manifest_entries', '-')}",
              len(r.get("sha256_mismatched_members", [])), len(r.get("manifest_missing_in_zip", [])),
              fmt(r.get("extracted_bytes", 0) / 1024**3, 2)] for r in ver]))
        L += ["", "Not: CPSC2021 için sağlayıcı arşiv özeti kayıtlı olmadığından doğrulama üye dosyaların "
                  "`SHA256SUMS.txt` değerleriyle yapılmıştır."]
    else:
        L.append("`results/faz0/veri_dogrulama.json` bulunamadı.")

    L += ["", "## 3. Kayıt envanteri", ""]
    rows = []
    for ds in DATASETS:
        s = summ.get(ds)
        if s:
            rows.append([SHORT[ds], DATASETS[ds], s["n_records"], s["n_with_signal"], s["n_with_rhythm_ann"],
                         s["fs"], s["n_sig"], fmt(s["total_hours"]),
                         f"{fmt(s['dur_median_min'])} ({fmt(s['dur_min_min'])} - {fmt(s['dur_max_min'])})"])
    L.append(md_table(["Veri seti", "Rol", "Kayıt", "Sinyali olan", "Ritim etiketi olan", "fs (Hz)", "Kanal",
                       "Toplam saat", "Kayıt süresi dk: medyan (en az - en çok)"], rows))
    L += ["", "Derivasyon adları ve birimler:", ""]
    L.append(md_table(["Veri seti", "Kanal adları (en sık)", "Birim", "Vuruş etiketi kaynağı", "Toplam vuruş"],
                      [[SHORT[ds], summ[ds]["sig_names"], summ[ds]["units"], summ[ds]["beat_sources"],
                        fmt(summ[ds]["n_beats"])] for ds in DATASETS if ds in summ]))

    L += ["", "## 4. AF atakları ve AF yükü", "",
          "Atak = `.atr` dosyasında `(AFIB` ile başlayıp bir sonraki ritim işaretine kadar süren aralık. "
          "AF yükü = AFIB süresi / ritim etiketli kayıtların toplam süresi.", ""]
    rows = []
    for ds in DATASETS:
        s = summ.get(ds)
        if s and s["n_with_rhythm_ann"]:
            med = (f"{fmt(s['af_ep_median_s'])} ({fmt(s['af_ep_q1_s'])} - {fmt(s['af_ep_q3_s'])})"
                   if "af_ep_median_s" in s else "-")
            rows.append([SHORT[ds], s["n_records_with_af"], s["n_af_episodes"], fmt(s["af_hours"]),
                         fmt(s["af_burden_overall_pct"]), med, s.get("n_af_ep_lt30s", "-"),
                         s.get("n_af_ep_lt5min", "-"), s.get("n_af_ep_ge30min", "-"),
                         s["n_afl_episodes"], fmt(s["afl_hours"], 2)])
    L.append(md_table(["Veri seti", "AF içeren kayıt", "AF atağı", "AF saat", "AF yükü %",
                       "Atak süresi sn: medyan (Ç1 - Ç3)", "< 30 sn", "< 5 dk", ">= 30 dk", "AFL aralığı", "AFL saat"],
                      rows))
    L += ["", "Kayıt türleri (ritim etiketli kayıtlar, AF yüküne göre) ve ilk ritim işaretinden önceki etiketsiz bölüm:", ""]
    L.append(md_table(
        ["Veri seti", "AF yok", "Kısmi AF (yük < %95)", "AF yükü >= %95", "Etiketsiz baş: medyan sn", "Etiketsiz baş: en uzun sn (kayıt)"],
        [[SHORT[ds], s["n_rec_no_af"], s["n_rec_af_partial"], s["n_rec_af_ge95"], fmt(s["unlabeled_head_median_s"]),
          f"{fmt(s['unlabeled_head_max_s'])} ({s['unlabeled_head_max_record']})" if s["unlabeled_head_max_record"] else "-"]
         for ds in DATASETS if (s := summ.get(ds)) and s["n_with_rhythm_ann"]]))
    L += ["", "Atak tanımına duyarlılık: iki AFIB aralığı arasındaki, belirtilen süreden kısa AFIB dışı aralıklar "
              "AF sayılıp birleştirilirse atak sayısı (medyan süre sn; 30 sn'den kısa atak sayısı):", ""]
    L.append(md_table(
        ["Veri seti", "Birleştirme yok", "< 5 sn boşluk birleşir", "< 30 sn boşluk birleşir"],
        [[SHORT[ds]] + [f"{s['bridging'][g]['n']} ({fmt(s['bridging'][g]['median_s'])}; {s['bridging'][g]['lt30s']})"
                        for g in ("0", "5", "30")]
         for ds in DATASETS if (s := summ.get(ds)) and s["n_af_episodes"]]))
    L += ["", "Ritim etiketlerinin toplam süresi (saat) ve aralık sayısı:", ""]
    for ds in DATASETS:
        s = summ.get(ds)
        if s and s["label_hours"]:
            parts = [f"{k}: {fmt(v, 2)} sa ({s['label_intervals'][k]} aralık)" for k, v in list(s["label_hours"].items())[:12]]
            L.append(f"- **{SHORT[ds]}**: " + "; ".join(parts))
    L += ["", f"`{UNLABELED}` = ilk ritim işaretinden önceki bölüm ya da hiç ritim işareti olmayan kayıt.", ""]

    cd = summ.get("cpsc_detail")
    if cd:
        L += ["## 5. CPSC2021 ayrıntısı (kişi kimliği ve sınıflar)", "",
              "Kayıt adı `data_<hasta>_<parça>` biçimindedir; hasta kimliği addan, sınıf başlık yorumundan okunmuştur.", "",
              md_table(["Öğe", "Değer"], [
                  ["Hasta sayısı", cd["n_patients"]],
                  ["Hasta başına kayıt: medyan (en az - en çok)",
                   f"{fmt(cd['records_per_patient_median'])} ({cd['records_per_patient_min']} - {cd['records_per_patient_max']})"],
                  ["Kayıt düzeyinde sınıflar", "; ".join(f"{k}: {v}" for k, v in cd["class_by_record"].items())],
                  ["Sınıfa göre toplam saat", "; ".join(f"{k}: {fmt(v)}" for k, v in cd["hours_by_class"].items())],
                  ["Hasta düzeyinde sınıf birleşimleri", "; ".join(f"{k}: {v}" for k, v in cd["class_combo_by_patient"].items())],
                  ["Birden fazla sınıfta kaydı olan hasta", cd["n_patients_mixed_class"]],
                  ["Alt küme: kayıt sayısı", "; ".join(f"{k}: {v}" for k, v in cd["subset_records"].items())],
                  ["Alt küme: hasta sayısı", "; ".join(f"{k}: {v}" for k, v in cd["subset_patients"].items())],
                  ["İki alt kümede de bulunan hasta", cd["n_patients_in_both_subsets"]]]),
              ""]
        lt = cd["length_thresholds"]
        L += ["Kayıt uzunlukları (bağlam uzunluğu ablasyonu için):", "",
              md_table(["Eşik", "Kayıt", "Kayıtların %'si", "Toplam sürenin %'si", "Paroksismal kayıt", "Hasta"],
                       [[lab, lt[t]["n_records"], fmt(lt[t]["pct_records"]), fmt(lt[t]["pct_hours"]),
                         lt[t]["n_paroxysmal_records"], lt[t]["n_patients"]]
                        for t, lab in (("60", ">= 1 dk"), ("300", ">= 5 dk"), ("1800", ">= 30 dk"), ("3600", ">= 60 dk"))]),
              "", f"Hasta başına toplam kayıt süresi (saat): medyan {fmt(cd['patient_hours_median'])} "
                  f"({fmt(cd['patient_hours_min'])} - {fmt(cd['patient_hours_max'])}).", ""]
        pz = cd["paroxysmal"]
        L += ["Paroksismal sınıfındaki kayıtlar (ataklar: `(AFIB` ve `(AFL` birlikte, resmî puanlamadaki gibi):", "",
              md_table(["Öğe", "Değer"], [
                  ["Kayıt / hasta", f"{pz['n_records']} / {pz['n_patients']}"],
                  ["Kayıt süresi medyanı (dk)", fmt(pz["record_median_min"])],
                  ["Atak sayısı", pz["n_episodes_afib_or_afl"]],
                  ["Atak süresi sn: medyan (Ç1 - Ç3)",
                   f"{fmt(pz['episode_median_s'])} ({fmt(pz['episode_q1_s'])} - {fmt(pz['episode_q3_s'])})"],
                  ["30 sn'den kısa atak", pz["n_episodes_lt30s"]],
                  ["AFL içeren kayıt (yalnızca AFL içeren)", f"{pz['n_records_with_afl']} ({pz['n_records_afl_only']})"],
                  ["AFL içeren hasta kimlikleri", ", ".join(map(str, pz["patients_with_afl"])) or "-"]]),
              ""]

    L += ["## 6. Sinyal kalitesi (kaba göstergeler)", "",
          f"{WIN_S} sn'lik pencereler; düz = standart sapma < {fmt(FLAT_STD_MV, 2)} mV, yüksek genlik = tepe-tepe > {fmt(HIGH_PTP_MV, 0)} mV. "
          "Değerler kayıt başına yüzdelerin veri seti içindeki medyanı (en yükseği). Bunlar yalnızca keşif amaçlıdır; "
          "kalite kuralı Faz 2'de ayrıca tanımlanacak.", ""]
    rows = []
    for ds in DATASETS:
        q = summ.get(ds, {}).get("quality")
        if q:
            def cell(k):
                return f"{fmt(q[k]['median'], 2)} ({fmt(q[k]['max'], 1)})" if k in q else "-"
            rows.append([SHORT[ds], cell("q_flat_pct_ch1"), cell("q_highamp_pct_ch1"), cell("q_flat_pct_ch2"),
                         cell("q_highamp_pct_ch2"), cell("q_nan_pct"), cell("q_std_median_ch1"),
                         summ[ds].get("n_records_bad_gt20pct_ch1", "-")])
    L.append(md_table(["Veri seti", "Düz % k1", "Yüksek genlik % k1", "Düz % k2", "Yüksek genlik % k2", "NaN %",
                       "Pencere std medyanı k1 (mV)", "Pencerelerinin > %20'si sorunlu kayıt (k1)"], rows)
             if rows else "Sinyal kalitesi hesaplanmadı (`--skip-quality`).")
    worst = [(ds, w) for ds in DATASETS for w in summ.get(ds, {}).get("quality_worst", [])]
    if worst:
        L += ["", "Veri seti başına en sorunlu üç kayıt (sorunlu pencere % k1 / k2; pencere std medyanı mV k1 / k2):", ""]
        L += [f"- {SHORT[ds]} `{w['record']}`: {fmt(w['bad_pct_ch1'])} / {fmt(w['bad_pct_ch2'])}; "
              f"{fmt(w['std_median_ch1'], 2)} / {fmt(w['std_median_ch2'], 2)}" for ds, w in worst]

    L += ["", "## 7. Ham annotation metinleri (en sık 15)", ""]
    for ds in DATASETS:
        a = aux[aux.dataset == ds].head(15)
        if len(a):
            L.append(f"- **{SHORT[ds]}**: " + "; ".join(f"`{r.aux_note}` x{r['count']}" for _, r in a.iterrows()))

    L += ["", "## 8. Şekiller", ""] + [f"- `figures/eda/{f}`" for f in figs]

    errs = inv[inv.errors.astype(str).str.len() > 0]
    L += ["", "## 9. Sorunlar", ""]
    if len(errs):
        L += [f"{len(errs)} kayıtta okuma sorunu:", ""] + [f"- {SHORT[r.dataset]} `{r.record}`: {r.errors}"
                                                           for r in errs.head(40).itertuples()]
    else:
        L.append("Okuma hatası yok.")
    nodat = inv[~inv.has_dat]
    if len(nodat):
        L += ["", "Sinyal dosyası olmayan kayıtlar (süreleri son annotation konumundan kestirildi; yalnızca RR tabanlı "
                  "analizde kullanılabilir): " + ", ".join(f"{SHORT[r.dataset]} `{r.record}`" for r in nodat.itertuples())]

    evalp = DOCS / "faz_0_degerlendirme.md"
    L += ["", "## 10. Değerlendirme ve sonraki adım", ""]
    if evalp.exists():
        L += ["_Aşağıdaki metin `docs/faz_0_degerlendirme.md` dosyasından alınmıştır (elle yazılmış yorum; "
              "sayılar yukarıdaki tablolara dayanır)._", "", evalp.read_text(encoding="utf-8").strip(), ""]
    else:
        L += ["_Bu bölüm sayılar incelendikten sonra `docs/faz_0_degerlendirme.md` dosyasına yazılacak._", ""]
    L += [
          f"Çalışma süresi: {fmt(seconds / 60)} dk; işçi sayısı: {args.workers}; kalite analizi: "
          f"{'hayır' if args.skip_quality else 'evet'}; tohum: {SEED}.", ""]
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "faz_0_rapor.md").write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--skip-quality", action="store_true", help="do not read the signals")
    ap.add_argument("--only", nargs="+", choices=list(DATASETS))
    args = ap.parse_args()

    t0 = time.time()
    ensure_dirs()
    set_seed()
    jobs = []
    for ds in (args.only or DATASETS):
        root = extracted_dir(ds)
        heas = sorted(root.rglob("*.hea")) if root.exists() else []
        print(f"{SHORT[ds]:<9}: {len(heas)} kayıt bulundu" + ("" if heas else "  (önce faz0_prepare_data.py çalıştırın)"))
        for hea in heas:
            base = hea.with_suffix("")
            jobs.append((ds, str(base), base.relative_to(root).as_posix(), args.skip_quality))
    if not jobs:
        print("Açılmış veri yok. Çıkılıyor.")
        return 1

    rows, intervals, aux = [], [], {ds: Counter() for ds in DATASETS}
    print(f"\n{len(jobs)} kayıt {args.workers} işçiyle analiz ediliyor...")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(analyse_record, *j) for j in jobs]
        last = time.time()
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            r["row"]["errors"] = " || ".join(r["row"]["errors"])
            rows.append(r["row"])
            intervals.extend(r["intervals"])
            aux[r["row"]["dataset"]].update(r["aux"])
            if time.time() - last > 5 or i == len(futs):
                print(f"\r  {i}/{len(futs)} kayıt  ({(time.time() - t0) / 60:.1f} dk)", end="", flush=True)
                last = time.time()
    print()

    order = {d: i for i, d in enumerate(DATASETS)}
    inv = pd.DataFrame(rows)
    inv["_o"] = inv.dataset.map(order)
    inv = inv.sort_values(["_o", "record"]).drop(columns="_o").reset_index(drop=True)
    for col in ("has_dat", "has_atr", "has_qrs", "has_qrsc", "duration_estimated"):
        inv[col] = inv[col].fillna(False).astype(bool)
    for col in ("n_af_episodes", "n_beats", "duration_s", "af_burden_pct", "cpsc_patient", "cpsc_class",
                "cpsc_subset", "beat_source", "sig_names", "units", "fs", "n_sig"):
        if col not in inv:
            inv[col] = np.nan
    inv[["n_af_episodes", "n_beats"]] = inv[["n_af_episodes", "n_beats"]].fillna(0).astype(int)
    inv["beat_source"] = inv.beat_source.fillna("")
    iv = pd.DataFrame(intervals, columns=["dataset", "record", "label", "start_s", "end_s", "dur_s"])
    iv["_o"] = iv.dataset.map(order)
    iv = iv.sort_values(["_o", "record", "start_s"]).drop(columns="_o").reset_index(drop=True)
    auxdf = pd.DataFrame([(ds, k, v) for ds in DATASETS for k, v in aux[ds].most_common()],
                         columns=["dataset", "aux_note", "count"])

    out = RESULTS / "eda"
    out.mkdir(parents=True, exist_ok=True)
    inv.to_csv(out / "kayit_envanteri.csv", index=False, encoding="utf-8-sig")
    iv.to_csv(out / "ritim_araliklari.csv", index=False, encoding="utf-8-sig")
    auxdf.to_csv(out / "aux_note_sayilari.csv", index=False, encoding="utf-8-sig")

    summ = summarise(inv, iv)
    write_json(out / "ozet.json", summ)
    print("Şekiller üretiliyor...")
    figs = make_figures(inv, iv, FIGURES / "eda")
    write_report(summ, inv, auxdf, figs, args, time.time() - t0)

    n_err = int((inv.errors.str.len() > 0).sum())
    log_experiment("faz0", "faz0_eda.py", vars(args), time.time() - t0,
                   {"n_records": len(inv), "n_errors": n_err,
                    **{SHORT[d]: {"af_episodes": summ[d]["n_af_episodes"], "hours": round(summ[d]["total_hours"], 1)}
                       for d in DATASETS if d in summ}})

    print("\n" + "=" * 62)
    print(" KEŞİFSEL ANALİZ ÖZETİ")
    print("=" * 62)
    for ds in DATASETS:
        s = summ.get(ds)
        if s:
            print(f" {SHORT[ds]:<9} kayıt={s['n_records']:<5} fs={s['fs']:<10} saat={s['total_hours']:<8.1f} "
                  f"AF atağı={s['n_af_episodes']:<5} AF yükü=%{(s['af_burden_overall_pct'] or 0):.1f}")
    print(f" Okuma hatası olan kayıt: {n_err}")
    print(f" Süre: {(time.time() - t0) / 60:.1f} dk")
    print(" Rapor : docs\\faz_0_rapor.md")
    print(" Tablo : results\\eda\\     Şekil: figures\\eda\\")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
