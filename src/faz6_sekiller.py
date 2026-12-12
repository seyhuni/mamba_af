"""Phase 6: figures of the manuscript, drawn from the Phase 5 results (no model is run).

    python src/faz6_sekiller.py          # figures/faz6/sekil_1 ... sekil_5 (.png at 300 dpi and .pdf)

Figure 1  study design and the two proposed models (schematic)
Figure 2  context length of the state-space model against both primary endpoints
Figure 3  one long reference episode and what each model reports around it (fragmentation)
Figure 4  episode-level against duration-level F1 on the three external databases
Figure 5  estimated energy per beat against external episode F1 (spiking networks and LSTMs)
Colours: four categorical hues that pass the colour-vision checks; every series also has its own marker and a
direct label or legend entry, and all values are in the tables of the manuscript.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGURES, RESULTS, ROOT  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"rr_lstm": "#257de0", "mamba": "#f47230", "crnn": "#00b894", "snn": "#f2a600"}
MK = {"rr_lstm": "o", "mamba": "s", "crnn": "^", "snn": "D"}
LAB = {"rr_lstm": "RR-LSTM", "mamba": "State-space (Mamba)", "crnn": "CNN-GRU", "snn": "Spiking network"}
MAIN = ["rr_lstm", "mamba", "crnn", "snn"]
EXT = ["SHDB-AF", "LTAFDB", "AFDB"]


def style(plt):
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight", "figure.dpi": 110})


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=300)
    fig.savefig(out / f"{name}.pdf")
    print(f"   {name}.png / .pdf")


def fig_design(plt, out):
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)

    def box(x, y, w, h, text, fill="#ffffff", edge=INK2, size=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fill, ec=edge, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))

    ax.text(0, 46, "a  Study design", fontsize=9, fontweight="bold")
    for x, w, t in ((0, 24, "CPSC2021: 88 patients\n5-fold cross-validation\n12 settings per model"),
                    (28, 19, "Freeze threshold,\nstopping step,\npost-processing"),
                    (51, 19, "Internal test\n17 patients\nofficial score (P1)"),
                    (74, 26, "SHDB-AF, LTAFDB, AFDB\n4,546 h: episode F1 (P2)\nNSRDB: false alarms")):
        box(x, 33, w, 9, t, size=7.5)
    for x0, x1 in ((24.6, 27.4), (47.6, 50.4), (70.6, 73.4)):
        arrow(x0, 37.5, x1, 37.5)
    ax.text(0, 27, "b  State-space model (causal, streaming)", fontsize=9, fontweight="bold")
    xb = [1, 14, 31, 48, 70, 88]
    wb = [10, 14, 14, 19, 15, 11]
    for x, w, t in zip(xb, wb, ("ECG\n100 Hz", "CNN encoder\n10 Hz", "Strided conv\n2.5 Hz", "Mamba blocks\nstate carried over\nthe recording",
                                "Upsample +\nlocal features", "AF prob.\nper 0.1 s")):
        box(x, 15, w, 9, t, fill="#fdf1ea" if "Mamba" in t else "#ffffff", edge=C["mamba"] if "Mamba" in t else INK2, size=7.5)
    for x, w, xn in zip(xb[:-1], wb[:-1], xb[1:]):
        arrow(x + w + 0.6, 19.5, xn - 0.6, 19.5)
    ax.text(0, 10, "c  Spiking network (one time step per beat)", fontsize=9, fontweight="bold")
    xc = [1, 19, 39, 67, 84]
    wc = [14, 16, 24, 13, 15]
    for x, w, t in zip(xc, wc, ("RR features\nper beat", "Current into\nLIF layer 1", "Recurrent LIF layers\nforward and backward",
                                "Spike\nreadout", "AF probability\nper beat")):
        box(x, -1, w, 8, t, fill="#fef6e0" if "LIF" in t else "#ffffff", edge=C["snn"] if "LIF" in t else INK2, size=7.5)
    for x, w, xn in zip(xc[:-1], wc[:-1], xc[1:]):
        arrow(x + w + 0.6, 3, xn - 0.6, 3)
    ax.set_xlim(-1, 101)
    ax.set_ylim(-3, 48)
    save(fig, out, "sekil_1_tasarim")


def fig_context(plt, M, out):
    names = [("mamba_ctx30s", "30 s"), ("mamba_ctx5min", "5 min"), ("mamba_ctx30min", "30 min"), ("mamba", "full\nrecording")]
    names = [(k, l) for k, l in names if k in M]
    if len(names) < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, key, ylab in ((axes[0], "P2", "Episode F1, external databases (P2)"), (axes[1], "P1", "Official score, internal test (P1)")):
        x = np.arange(len(names))
        y = np.array([M[k][key] for k, _ in names])
        lo = np.array([M[k][key + "_ci"][0] for k, _ in names])
        hi = np.array([M[k][key + "_ci"][1] for k, _ in names])
        ax.plot(x, y, color=C["mamba"], lw=2, zorder=2)
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="s", color=C["mamba"], ms=7, mec="white", mew=1.5, lw=1.2, capsize=3, zorder=3)
        for xi, yi in zip(x, y):
            ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(8, -13), fontsize=8, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in names])
        ax.set_xlabel("Context available to the state-space model")
        ax.set_ylabel(ylab)
        ax.set_ylim(0, None)
        ax.set_xlim(-0.4, len(names) - 0.4)
        ax.grid(axis="x", visible=False)
    save(fig, out, "sekil_2_baglam")


def fig_examples(plt, tag, out):
    """The LTAFDB recording with the longest reference episode: reference and predicted episodes around it."""
    try:
        from faz5_analiz import load_preds
        from faz5_data import meta_of, reference
        from af_eval import cut_by_ignore
    except Exception as e:                                    # processed data not available on this machine
        print(f"   şekil 3 atlandı ({type(e).__name__}: {e})")
        return
    ds = "ltafdb_1.0.0"
    pred_dir = ROOT / "data" / "preds" / tag
    rows = [("mamba_ctx30s", "State-space, 30 s context", C["mamba"]), ("mamba", "State-space, full context", C["mamba"]),
            ("crnn", "CNN-GRU", C["crnn"]), ("rr_lstm", "RR-LSTM", C["rr_lstm"]), ("snn", "Spiking network", C["snn"])]
    preds = {k: load_preds(pred_dir, ds, k) for k, _, _ in rows}
    rows = [r for r in rows if preds[r[0]] is not None]
    meta = meta_of(ds)
    best = None
    for r in meta.itertuples():
        if not all(r.key in preds[k]["em"] for k, _, _ in rows):
            continue
        ref = reference(ds, r)
        if len(ref["ref_ep"]):
            d = (ref["ref_ep"][:, 1] - ref["ref_ep"][:, 0]).max()
            if best is None or d > best[0]:
                best = (d, r, ref)
    if best is None or not rows:
        print("   şekil 3 atlandı (tahmin dosyası yok)")
        return
    _, r, ref = best
    i = int((ref["ref_ep"][:, 1] - ref["ref_ep"][:, 0]).argmax())
    s, e = ref["ref_ep"][i]
    pad = 30 * 600                                              # 30 minutes on each side (10 Hz steps)
    a, b = max(0, s - pad), min(ref["n10"], e + pad)
    labels = ["Reference"] + [l for _, l, _ in rows]
    tracks = [(ref["ref_ep"], INK)] + [(cut_by_ignore(np.asarray(preds[k]["em"][r.key], dtype=np.int64).reshape(-1, 2), ref["ignore"]), c)
                                       for k, _, c in rows]
    # zoom: the 20-minute window inside the reference episode with the most predicted episode boundaries
    win, step = 20 * 600, 600
    edges = np.concatenate([ep.reshape(-1) for ep, _ in tracks[1:]] + [np.zeros(0, dtype=np.int64)])
    edges = np.sort(edges[(edges > s) & (edges < e)])
    starts = np.arange(s, max(s + 1, e - win), step)
    za = int(starts[int(np.argmax(np.searchsorted(edges, starts + win) - np.searchsorted(edges, starts)))]) if len(edges) else int(s)
    zb = min(za + win, int(ref["n10"]))
    h = 0.42 * len(tracks) + 0.9
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 2 * h))
    for ax, (x0, x1), unit, name in ((axes[0], (a, b), 36000, "hours"), (axes[1], (za, zb), 600, "minutes")):
        for y, (ep, col) in enumerate(tracks):
            n = 0
            for s0, e0 in ep:
                if e0 > x0 and s0 < x1:
                    ax.barh(len(tracks) - 1 - y, (min(e0, x1) - max(s0, x0)) / unit, left=(max(s0, x0) - x0) / unit, height=0.55, color=col, lw=0)
                    n += 1
            ax.text((x1 - x0) / unit * 1.01, len(tracks) - 1 - y, f"{n} episode{'s' if n != 1 else ''}", va="center", fontsize=8, color=INK2)
        ax.set_yticks(range(len(tracks)))
        ax.set_yticklabels(labels[::-1])
        ax.set_xlim(0, (x1 - x0) / unit)
        ax.grid(axis="y", visible=False)
        if ax is axes[0]:
            ax.set_ylim(-0.8, len(tracks) - 0.5)
            ax.barh(-0.62, (zb - za) / unit, left=(za - a) / unit, height=0.14, color=INK, lw=0)
            ax.text((zb - a) / unit + (x1 - x0) / unit * 0.008, -0.62, "b", va="center", fontsize=8, color=INK)
            ax.set_xlabel(f"Time ({name}) in LTAFDB recording {r.record}; filled spans are AF; black mark: window of panel b")
        else:
            ax.set_xlabel(f"Time ({name}) in the window that starts {(za - a) / 36000:.2f} h into panel a")
    axes[0].set_title("a  Whole episode", loc="left", fontsize=9, fontweight="bold")
    axes[1].set_title("b  Detail", loc="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, out, "sekil_3_ornek")


def fig_external(plt, M, out):
    models = [m for m in MAIN if m in M]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, key, title in ((axes[0], "ep_f1", "Episode-level F1 (IoU ≥ 0.5)"), (axes[1], "d_f1", "Duration-level F1")):
        for j, m in enumerate(models):
            xs, ys, los, his = [], [], [], []
            for i, d in enumerate(EXT):
                b = M[m]["by_dataset"].get(d)
                if not b or b.get(key) is None:
                    continue
                xs.append(i + (j - (len(models) - 1) / 2) * 0.17)
                ys.append(b[key])
                ci = b.get(key + "_ci") or [b[key], b[key]]
                los.append(b[key] - ci[0])
                his.append(ci[1] - b[key])
            ax.errorbar(xs, ys, yerr=[los, his], fmt=MK[m], color=C[m], ms=6.5, mec="white", mew=1.2, lw=1.1, capsize=2.5,
                        label=LAB[m])
        ax.set_xticks(range(len(EXT)))
        ax.set_xticklabels(EXT)
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        ax.set_ylim(0, 1.02)
        ax.set_xlim(-0.5, len(EXT) - 0.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("F1")
    axes[1].legend(loc="lower right", fontsize=8, handletextpad=0.3)
    save(fig, out, "sekil_4_dis_dogrulama")


def fig_energy(plt, M, eff, out):
    pts = []
    for m, e in eff.items():
        nj = (e.get("energy") or {}).get("nj_per_beat", e.get("nj_per_beat"))
        if nj and m in M and M[m].get("P2") is not None and m != "snn_ecg":
            pts.append((m, nj, M[m]["P2"], "snn" if m.startswith("snn") else "rr_lstm"))
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    short = {"snn": "primary", "snn_T2": "2 steps", "snn_T4": "4 steps", "snn_th05": "thr 0.5", "snn_th2": "thr 2", "snn_uni": "one direction",
             "snn_reg0": "no rate penalty", "snn_reg05": "penalty 0.5", "snn_distill": "distilled", "rr_lstm": "RR-LSTM, 3 × 128 units",
             "rr_lstm_h8": "8 units", "rr_lstm_h16": "16 units", "rr_lstm_h32": "32 units"}
    for fam, lab in (("snn", "Spiking networks"), ("rr_lstm", "LSTM on RR intervals")):
        sel = [p for p in pts if p[3] == fam]
        ax.scatter([p[1] for p in sel], [p[2] for p in sel], s=52, marker=MK[fam], color=C[fam], edgecolor="white", linewidth=1.2,
                   label=lab, zorder=3)
    for m, nj, p2, fam in pts:
        if m in ("snn", "snn_reg0", "snn_uni", "snn_T4", "snn_reg05", "rr_lstm", "rr_lstm_h8", "rr_lstm_h16", "rr_lstm_h32"):
            dy = -12 if m in ("snn_T4", "snn_reg05", "rr_lstm_h32") else 7
            ha = {"snn_reg05": "left", "rr_lstm": "right"}.get(m, "center")
            ax.annotate(short.get(m, m), (nj, p2), textcoords="offset points", xytext=(0, dy), ha=ha, fontsize=7.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("Estimated energy per beat (nJ, operation count; logarithmic axis)")
    ax.set_ylabel("Episode F1, external databases (P2)")
    ax.set_ylim(0.15, 0.5)
    ax.set_xlim(left=min(p[1] for p in pts) / 2.2)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, out, "sekil_5_enerji")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="faz5")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    res = json.loads((RESULTS / args.tag / "ozet.json").read_text(encoding="utf-8"))
    out = FIGURES / ("faz6" if args.tag == "faz5" else f"faz6_{args.tag}")
    print(f"Şekiller: {out}")
    fig_design(plt, out)
    fig_context(plt, res["models"], out)
    try:
        fig_examples(plt, args.tag, out)
    except Exception as e:                                      # needs data/processed and data/preds on this machine
        print(f"   şekil 3 atlandı ({type(e).__name__}: {e})")
    fig_external(plt, res["models"], out)
    fig_energy(plt, res["models"], res["efficiency"], out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
