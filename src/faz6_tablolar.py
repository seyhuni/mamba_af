"""Phase 6: tables of the manuscript and of the supplementary material, built from the stored results.

Every table is generated from results/faz3, results/faz4v2, results/faz4b and results/<tag> (ozet.json) and printed
as a Markdown table. src/faz6_dogrula.py compares these tables with the ones in manuscript/manuscript.md and
manuscript/supplementary.md.

    python src\\faz6_tablolar.py            (prints all tables)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ("SHDB-AF", "LTAFDB", "AFDB")
MAIN = ("rr_lstm", "mamba", "crnn", "transformer", "snn")
ORDER = ("rr_lstm", "mamba", "crnn", "transformer", "snn", "wenkang_union", "unet", "resnet_deep", "rr_xgb", "rr_logreg",
         "cnn_win", "hu2023")
NAME = {
    "rr_lstm": "RR-LSTM", "mamba": "State-space (Mamba), full context", "crnn": "CNN-GRU", "transformer": "Patch Transformer",
    "snn": "Spiking network (RR input)", "wenkang_union": "Union ensemble", "unet": "1-D U-Net",
    "resnet_deep": "Deep residual network", "rr_xgb": "RR features + boosted trees",
    "rr_logreg": "RR features + logistic regression", "cnn_win": "Residual CNN", "hu2023": "Beat-window Transformer",
    "mamba_ctx30s": "30-s context", "mamba_ctx5min": "5-min context", "mamba_ctx30min": "30-min context",
    "mamba_rr": "RR trace as input", "mamba_ecgrr": "ECG and RR trace as input", "mamba_bidir": "Bidirectional",
    "mamba_layers_a": "2 blocks", "mamba_layers_b": "6 blocks",
    "snn_T2": "2 time steps per beat", "snn_T4": "4 time steps per beat", "snn_th05": "Firing threshold 0.5",
    "snn_th2": "Firing threshold 2.0", "snn_uni": "Unidirectional", "snn_reg0": "No firing-rate penalty",
    "snn_reg05": "Firing-rate penalty 0.5", "snn_distill": "Distilled from the state-space model",
    "snn_ecg": "Delta-coded ECG as input",
    "rr_lstm_h8": "LSTM, 1 layer, 8 units", "rr_lstm_h16": "LSTM, 1 layer, 16 units", "rr_lstm_h32": "LSTM, 1 layer, 32 units",
}
INPUT = {
    "rr_xgb": ("27 RR features per beat", "41 beats"), "rr_logreg": ("27 RR features per beat", "41 beats"),
    "rr_lstm": ("3 RR values per beat", "whole recording, both directions"),
    "cnn_win": ("ECG", "5-s window"), "resnet_deep": ("ECG", "12-s window"),
    "crnn": ("ECG", "30-s windows, both directions"), "transformer": ("ECG", "60-s windows"),
    "unet": ("ECG", "30-s windows"), "hu2023": ("ECG", "3-s window around each beat"),
    "wenkang_union": ("outputs of three models", "-"),
    "mamba": ("ECG", "whole recording, past only (2-s delay)"),
    "snn": ("3 RR values per beat", "whole recording, both directions"),
}


def load(tag: str = "faz5") -> dict:
    def rd(t):
        return json.loads((ROOT / "results" / t / "ozet.json").read_text(encoding="utf-8"))
    return {"f3": rd("faz3"), "f4": rd("faz4v2"), "fb": rd("faz4b"), "r": rd(tag)}


def f3(x) -> str:
    if x is None:
        return "-"
    s = f"{x:.3f}"
    return "0.000" if s == "-0.000" else s


def f2(x) -> str:
    return "-" if x is None else f"{x:.2f}"


def n0(x) -> str:
    return "-" if x is None else f"{int(round(x)):,}"


def ci(v, lo_hi, f=f3) -> str:
    return f"{f(v)} ({f(lo_hi[0])} to {f(lo_hi[1])})"


def pv(p) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def md(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def dev_row(D: dict, k: str) -> dict:
    return D["f3"].get(k) or D["f4"].get(k) or D["fb"].get(k)


# ------------------------------------------------------------------ main text
def t_models(D) -> str:
    rows = []
    for k in ("rr_xgb", "rr_logreg", "cnn_win", "resnet_deep", "crnn", "transformer", "unet", "hu2023", "rr_lstm", "wenkang_union",
              "mamba", "snn"):
        d = dev_row(D, k)
        steps = d.get("stop_at")
        rows.append([NAME[k], INPUT[k][0], INPUT[k][1], n0(d.get("n_params")), f2(d.get("threshold")),
                     "-" if steps in (None, 1) else n0(steps), f3(d["oof_U"]), f3(d["detail"]["episode"]["f1"]),
                     f3(d["detail"]["duration"]["f1"])])
    return md(["Model", "Input", "Context at inference", "Parameters", "Threshold", "Steps", "Official score", "Ep. F1", "Dur. F1"], rows)


def t_primary(D) -> str:
    M = D["r"]["models"]
    rows = []
    for k in ORDER:
        m, c = M[k], M[k]["by_dataset"]["CPSC2021"]
        rows.append([NAME[k], ci(c["U"], c["U_ci"]), ci(m["P2"], m["P2_ci"])] + [f3(m["by_dataset"][d]["ep_f1"]) for d in EXT])
    return md(["Model", "P1: official score, internal test", "P2: episode F1, external", "SHDB-AF", "LTAFDB", "AFDB"], rows)


def t_tests(D) -> str:
    T = D["r"]["tests"]
    rows = []
    for t in T["H1"]:
        rows.append(["H1", f"State-space minus {'30-s context' if t['b'] == 'mamba_ctx30s' else NAME[t['b']]}", t["endpoint"],
                     ci(t["diff"], t["ci"]), pv(t["p"]), pv(t["p_holm"])])
    for t in sorted(T["H2"], key=lambda t: t["diff"]):
        rows.append(["H2", f"State-space minus {NAME[t['b']]}", "P2", ci(t["diff"], t["ci"]), pv(t["p"]), pv(t["p_holm"])])
    h = T["H3"]
    rows.append(["H3", "Spiking network minus RR-LSTM", "P2", ci(h["diff"], h["ci"]) + f"; one-sided lower bound {f3(h['lower_one_sided_95'])}",
                 "-", "-"])
    return md(["Family", "Comparison", "Endpoint", "Difference (95% CI)", "p", "Holm p"], rows)


def t_external(D) -> str:
    M = D["r"]["models"]
    rows = []
    for d in EXT:
        for k in MAIN:
            b = M[k]["by_dataset"][d]
            rows.append([d, NAME[k].replace(", full context", "").replace(" (RR input)", ""), n0(b["n_ref_ep"]), n0(b["n_pred_ep"]),
                         f3(b["ep_se"]), f3(b["ep_ppv"]), f3(b["ep_f1"]), f3(b["pt5_f1"]), f3(b["d_se"]), f3(b["d_sp"]), f3(b["d_f1"]),
                         f2(b["burden_mae"])])
    return md(["Database", "Model", "Ref. ep.", "Pred. ep.", "Ep. Se", "Ep. PPV", "Ep. F1", "On/end F1", "Dur. Se", "Dur. Sp", "Dur. F1",
               "Burden error"], rows)


def _diff(D, a: str, b: str, key: str = "P2") -> str:
    e = D["r"]["exploratory"].get(f"{a}__vs__{b}")
    return "-" if e is None else ci(e[key]["diff"], e[key]["ci"])


def t_mamba(D) -> str:
    M = D["r"]["models"]
    rows = []
    for k in ("mamba", "mamba_ctx30min", "mamba_ctx5min", "mamba_ctx30s", "mamba_bidir", "mamba_rr", "mamba_ecgrr", "mamba_layers_a",
              "mamba_layers_b"):
        m = M[k]
        rows.append(["Primary model (4 blocks, ECG, full context)" if k == "mamba" else NAME[k], str(m["n_seeds"]),
                     n0(D["f4"][k]["n_params"]), f3(m["P1"]), f3(m["P2"])] + [f3(m["by_dataset"][d]["ep_f1"]) for d in EXT]
                    + [_diff(D, k, "mamba")])
    return md(["Variant", "Seeds", "Parameters", "P1", "P2", "SHDB-AF", "LTAFDB", "AFDB", "P2 difference (95% CI)"], rows)


def t_snn(D) -> str:
    M, E = D["r"]["models"], D["r"]["efficiency"]
    rows = []
    for k in ("snn", "snn_reg0", "snn_reg05", "snn_T2", "snn_T4", "snn_th05", "snn_th2", "snn_uni", "snn_distill", "snn_ecg",
              "rr_lstm_h8", "rr_lstm_h16", "rr_lstm_h32", "rr_lstm"):
        m, e = M[k], E[k]
        en = e.get("energy") or {}
        fr = f3(en["firing_rate"]) if en else "-"
        nj = en.get("nj_per_beat", e.get("nj_per_beat"))
        nj = f"{nj:,.0f}" if nj >= 1000 else f"{nj:.1f}"
        name = {"snn": "Primary spiking network", "rr_lstm": "RR-LSTM (3 layers, 128 units)"}.get(k, NAME[k])
        ref = "-" if k == "snn" else _diff(D, k, "snn") if k != "rr_lstm" else ci(-D["r"]["tests"]["H3"]["diff"],
                                                                               [-x for x in D["r"]["tests"]["H3"]["ci"][::-1]])
        rows.append([name, str(m["n_seeds"]), fr, nj, f3(m["P1"]), f3(m["P2"]), ref])
    return md(["Model", "Seeds", "Firing rate", "Energy (nJ per beat)", "P1", "P2", "P2 difference (95% CI)"], rows)


# ------------------------------------------------------------------ supplementary
def s_internal(D) -> str:
    M = D["r"]["models"]
    rows = []
    for k in ORDER:
        c, n = M[k]["by_dataset"]["CPSC2021"], M[k]["by_dataset"]["NSRDB"]
        rows.append([NAME[k], f3(c["ep_f1"]), f3(c["ep_se"]), f3(c["ep_ppv"]), f2(c["se_lt30"]), f2(c["se_30to300"]), f2(c["se_gt300"]),
                     f3(c["d_f1"]), f2(c["af_se"]), f2(c["af_sp"]), f2(c["cls_acc"]), f2(n["ep_per_hour"]),
                     ci(n["fa_min_per_hour"], n["fa_min_per_hour_ci"], f2)])
    return md(["Model", "Ep. F1", "Ep. Se", "Ep. PPV", "Se < 30 s", "Se 30 s to 5 min", "Se > 5 min", "Dur. F1", "AF-any Se", "AF-any Sp",
               "Class acc.", "NSRDB ep. per h", "NSRDB false AF min per h (95% CI)"], rows)


def s_sens(D) -> str:
    M, S = D["r"]["models"], D["r"]["sensitivity"]
    rows = []
    for k in MAIN:
        pp = S["postprocessing"].get(k, {})
        rows.append([NAME[k], f3(M[k]["P2"]), f3(S["afl_pos"][k]["P2"]), f3(S["afl_neg"][k]["P2"]), f3(S["clinical"][k]["P2"]),
                     f3(S["afdb_common"]["P2"][k])] + [f3(pp[x]["P2"]) if x in pp else "-" for x in ("1s_1s", "5s_5s", "10s_10s")])
    return md(["Model", "Primary rule", "Flutter counted as AF", "Flutter counted as non-AF", "Clinical definition (30 s)",
               "AFDB restricted to 23 recordings", "Post-processing 1 s", "Post-processing 5 s", "Post-processing 10 s"], rows)


def s_seeds(D) -> str:
    M = D["r"]["models"]
    rows = []
    for k in ("rr_lstm", "mamba", "crnn", "transformer", "snn"):
        s = M[k]["seeds"]
        rows.append([NAME[k], ", ".join(f3(x) for x in s["P1"]), f3(M[k]["P1"]), ", ".join(f3(x) for x in s["P2"]), f3(M[k]["P2"])])
    return md(["Model", "P1 of seeds 1, 2, 3", "P1 of the mean probability", "P2 of seeds 1, 2, 3", "P2 of the mean probability"], rows)


def s_tol(D) -> str:
    T = D["r"]["sensitivity"]["endpoint_tolerance"]
    rows = []
    for k in MAIN:
        for d in ("CPSC2021",) + EXT:
            rows.append([NAME[k], "CPSC2021 internal test" if d == "CPSC2021" else d] + [f3(T[k][d][x]) for x in ("2s", "5s", "10s")])
    return md(["Model", "Data", "Tolerance 2 s", "Tolerance 5 s", "Tolerance 10 s"], rows)


def _cfg_text(c: dict) -> str:
    skip = {"infer_batch", "signal_s", "input", "infer_window_s"}
    names = {"lr": "learning rate", "wd": "weight decay", "batch": "batch", "crop_s": "crop (s)", "win_s": "window (s)", "hop_s": "hop (s)",
             "seq_beats": "sequence (beats)", "pat_balance": "patient-balanced sampling", "boundary_frac": "boundary crops",
             "aug": "augmentation strength", "label_smooth": "label smoothing", "boundary_w": "boundary weight", "delay_s": "decision delay (s)",
             "warm_s": "first-stage crop (s)", "warm_frac": "first-stage share", "rate_reg": "firing-rate penalty", "steps_mult": "step multiplier",
             "pat_weight": "patient weights", "accum": "gradient accumulation"}
    parts = []
    for k, v in c.items():
        if k in skip or k == "model":
            continue
        v = "yes" if v is True else "no" if v is False else v
        parts.append(f"{names.get(k, k.replace('_', ' '))} {v}")
    for k, v in (c.get("model") or {}).items():
        v = "yes" if v is True else "no" if v is False else v
        parts.append(f"{k.replace('_', ' ')} {v}")
    return "; ".join(parts)


def s_hparams(D) -> str:
    rows = []
    for k in ("rr_xgb", "rr_logreg", "cnn_win", "resnet_deep", "crnn", "transformer", "unet", "hu2023", "rr_lstm", "mamba", "snn"):
        d = dev_row(D, k)
        rows.append([NAME[k], _cfg_text(d.get("best_cfg") or d.get("cfg") or {})])
    return md(["Model", "Selected configuration"], rows)


TABLES = {"models": t_models, "primary": t_primary, "tests": t_tests, "external": t_external, "mamba": t_mamba, "snn": t_snn,
          "s_internal": s_internal, "s_sens": s_sens, "s_seeds": s_seeds, "s_tol": s_tol, "s_hparams": s_hparams}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="faz5")
    args = ap.parse_args()
    D = load(args.tag)
    for k, fn in TABLES.items():
        print(f"\n### {k}\n")
        print(fn(D))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
