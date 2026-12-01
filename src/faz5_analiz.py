"""Phase 5, part 2: scoring, statistics and report from the stored predictions (src/faz5_run.py).

    python src/faz5_analiz.py            # results/faz5/ozet.json, results/faz5/kayit_duzeyi.csv, docs/faz_5_rapor.md
    python src/faz5_analiz.py --smoke    # the same on the smoke-test predictions

Definitions: analysis plan sections 4, 8, 9, 10 and 14.5. Every model is scored with its frozen threshold and the
common post-processing; the main result of a model is the mean probability of its seeds. Confidence intervals:
percentile bootstrap, 10,000 resamples (patients in CPSC2021, recordings in the external databases, each database
resampled separately). Differences between models use the same resamples.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpsc2021_score as cs  # noqa: E402
import faz3_run as f3  # noqa: E402
import faz4b_run  # noqa: E402,F401  (registers the model names)
assert faz4b_run
from af_data import CPSC, NATIVE_PER_OUT, OUT_HZ, load_ref  # noqa: E402
from af_eval import (OfficialScorer, cut_by_ignore, mask_from_episodes, match_episodes, official_endpoints,  # noqa: E402
                     runs)
from common import DOCS, RESULTS, ROOT, SEED, SHORT, write_json  # noqa: E402
from faz5_data import ALL_SETS, EXTERNAL, NSRDB, meta_of, reference  # noqa: E402
from faz5_run import TAG, fname  # noqa: E402

N_BOOT = 10000
MARGIN = 0.05                       # H3: non-inferiority margin on P2
TOLS = (5, 2, 10)                   # end-point tolerance in seconds: primary, then the two sensitivity values
BINS = ("lt30", "30to300", "gt300")
COLS = (["n", "u", "ceil", "ep_tp", "ep_fn", "ep_fp"] + [f"pt{t}_{k}" for t in TOLS for k in ("tp", "fn", "fp")]
        + ["d_tp", "d_fp", "d_fn", "d_tn", "valid_s", "n_pred", "b_abs", "b_diff", "b_diff2"]
        + [f"se_{b}_{k}" for b in BINS for k in ("tp", "n")] + [f"c{t}{p}" for t in range(3) for p in range(3)])
CI = {c: i for i, c in enumerate(COLS)}
NAMES = f3.NAMES
NAMES.update({"rr_lstm_h8": "RR-LSTM, 8 birim, tek katman", "rr_lstm_h16": "RR-LSTM, 16 birim, tek katman",
              "rr_lstm_h32": "RR-LSTM, 32 birim, tek katman"})


# ------------------------------------------------------------------ scoring of one recording
def clinical(ep: np.ndarray, hz: int = OUT_HZ) -> np.ndarray:
    """Clinical episode definition: gaps shorter than 30 s are merged, only episodes of 30 s or more are kept."""
    if len(ep) == 0:
        return ep
    g = 30 * hz
    keep = np.r_[True, (ep[1:, 0] - ep[:-1, 1]) >= g]
    out = np.stack([ep[keep, 0], ep[np.r_[keep[1:], True], 1]], axis=1)
    return out[(out[:, 1] - out[:, 0]) >= g]


def post_alt(p: np.ndarray, thr: float, gap_s: float, min_s: float, hz: int = OUT_HZ) -> np.ndarray:
    """The common post-processing with other gap / minimum-length constants (exploratory sensitivity only)."""
    r = runs(p >= thr)
    if len(r) == 0:
        return r
    gap, mn = int(round(gap_s * hz)), int(round(min_s * hz))
    keep = np.r_[True, (r[1:, 0] - r[:-1, 1]) >= gap]
    ep = np.stack([r[keep, 0], r[np.r_[keep[1:], True], 1]], axis=1)
    return ep[(ep[:, 1] - ep[:, 0]) >= mn]


def match_points(ref: np.ndarray, pred: np.ndarray, tol: int) -> int:
    """One-to-one matches between two sorted point lists within +-tol steps (closest pairs first)."""
    if len(ref) == 0 or len(pred) == 0:
        return 0
    cand = []
    j0 = 0
    for i, r in enumerate(ref):
        while j0 < len(pred) and pred[j0] < r - tol:
            j0 += 1
        j = j0
        while j < len(pred) and pred[j] <= r + tol:
            cand.append((abs(int(pred[j]) - int(r)), i, j))
            j += 1
    ui, uj, n = set(), set(), 0
    for _, i, j in sorted(cand):
        if i not in ui and j not in uj:
            ui.add(i)
            uj.add(j)
            n += 1
    return n


def score(ref: dict, pred: np.ndarray, cpsc_ref: dict | None = None, clin: bool = False) -> np.ndarray:
    """Counts of one recording (COLS). pred: episodes on the output grid before the ignored spans are cut."""
    v = np.zeros(len(COLS))
    n10, lab = ref["n10"], ref["label"]
    pred = np.array(pred, dtype=np.int64).reshape(-1, 2)
    pred = pred[pred[:, 0] < n10]
    pred[:, 1] = np.minimum(pred[:, 1], n10)
    v[CI["n"]] = 1
    if cpsc_ref is not None:                                   # official score: uses the uncut prediction
        sc = OfficialScorer(cpsc_ref)
        u, _, _, cp = sc.score(official_endpoints(pred, n10, cpsc_ref["len_sig"], NATIVE_PER_OUT))
        v[CI["u"]] = u
        v[CI["ceil"]] = cs.score_record(cpsc_ref, cs.perfect_endpoints(cpsc_ref))["u"]
        v[CI[f"c{int(cpsc_ref['class_true'])}{int(cp)}"]] = 1
    rep = ref["ref_ep"]
    pep = cut_by_ignore(pred, ref["ignore"])
    if clin:
        rep, pep = clinical(rep), clinical(pep)
    tp, fn, fp, matched = match_episodes(rep, pep)
    v[CI["ep_tp"]], v[CI["ep_fn"]], v[CI["ep_fp"]] = tp, fn, fp
    v[CI["n_pred"]] = len(pep)
    for (s, e), mt in zip(rep, matched):
        d = (e - s) / OUT_HZ
        b = "lt30" if d < 30 else "30to300" if d <= 300 else "gt300"
        v[CI[f"se_{b}_tp"]] += int(mt)
        v[CI[f"se_{b}_n"]] += 1
    for t in TOLS:
        m = match_points(rep[:, 0], pep[:, 0], t * OUT_HZ) + match_points(rep[:, 1], pep[:, 1], t * OUT_HZ)
        v[CI[f"pt{t}_tp"]], v[CI[f"pt{t}_fn"]], v[CI[f"pt{t}_fp"]] = m, 2 * len(rep) - m, 2 * len(pep) - m
    valid = lab >= 0
    rm, pm = mask_from_episodes(rep, n10)[valid], mask_from_episodes(pep, n10)[valid]
    v[CI["d_tp"]], v[CI["d_fp"]] = (rm & pm).sum(), (~rm & pm).sum()
    v[CI["d_fn"]], v[CI["d_tn"]] = (rm & ~pm).sum(), (~rm & ~pm).sum()
    nv = int(valid.sum())
    v[CI["valid_s"]] = nv / OUT_HZ
    if nv:
        d = 100.0 * (pm.sum() - rm.sum()) / nv                 # AF burden difference in percentage points
        v[CI["b_abs"]], v[CI["b_diff"]], v[CI["b_diff2"]] = abs(d), d, d * d
    else:
        v[CI["n"]] = 0                                         # nothing to score in this recording
    return v


# ------------------------------------------------------------------ metrics from summed counts
def _div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def metrics(S: np.ndarray) -> dict:
    """S: [..., n_cols] summed counts -> metric name -> array [...]."""
    g = lambda c: S[..., CI[c]]
    f1 = lambda tp, fp, fn: _div(2 * tp, 2 * tp + fp + fn)
    m = {"U": _div(g("u"), g("n")), "U_ceiling": _div(g("ceil"), g("n")), "U_ratio": _div(g("u"), g("ceil")),
         "ep_f1": f1(g("ep_tp"), g("ep_fp"), g("ep_fn")), "ep_se": _div(g("ep_tp"), g("ep_tp") + g("ep_fn")),
         "ep_ppv": _div(g("ep_tp"), g("ep_tp") + g("ep_fp")),
         "d_f1": f1(g("d_tp"), g("d_fp"), g("d_fn")), "d_se": _div(g("d_tp"), g("d_tp") + g("d_fn")),
         "d_sp": _div(g("d_tn"), g("d_tn") + g("d_fp")), "d_ppv": _div(g("d_tp"), g("d_tp") + g("d_fp")),
         "burden_mae": _div(g("b_abs"), g("n")), "burden_bias": _div(g("b_diff"), g("n")),
         "ep_per_hour": _div(g("n_pred") * 3600.0, g("valid_s")), "fa_min_per_hour": _div(g("d_fp") / OUT_HZ * 60.0, g("valid_s")),
         "hours": g("valid_s") / 3600.0, "n_ref_ep": g("ep_tp") + g("ep_fn"), "n_pred_ep": g("n_pred"), "n_rec": g("n")}
    var = _div(g("b_diff2"), g("n")) - m["burden_bias"] ** 2
    m["burden_sd"] = np.sqrt(np.maximum(var, 0))
    for t in TOLS:
        m[f"pt{t}_f1"] = f1(g(f"pt{t}_tp"), g(f"pt{t}_fp"), g(f"pt{t}_fn"))
    for b in BINS:
        m[f"se_{b}"] = _div(g(f"se_{b}_tp"), g(f"se_{b}_n"))
        m[f"n_{b}"] = g(f"se_{b}_n")
    C = np.stack([np.stack([g(f"c{t}{p}") for p in range(3)], -1) for t in range(3)], -2)     # [..., true, pred]
    tot = C.sum((-1, -2))
    m["cls_acc"] = _div(C[..., 0, 0] + C[..., 1, 1] + C[..., 2, 2], tot)
    f = [f1(C[..., c, c], C[..., :, c].sum(-1) - C[..., c, c], C[..., c, :].sum(-1) - C[..., c, c]) for c in range(3)]
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            m["cls_macro_f1"] = np.nanmean(np.stack(f, -1), -1)
    m["af_se"] = _div(C[..., 1:, 1:].sum((-1, -2)), C[..., 1:, :].sum((-1, -2)))
    m["af_sp"] = _div(C[..., 0, 0], C[..., 0, :].sum(-1))
    return m


class Table:
    """Per-recording counts of every model in one database, with shared bootstrap resamples."""

    def __init__(self, ds: str, keys: list[str], units: np.ndarray, rng):
        self.ds, self.keys, self.pos = ds, keys, {k: i for i, k in enumerate(keys)}
        _, self.unit = np.unique(units, return_inverse=True)                # resampling unit of every recording
        nu = int(self.unit.max()) + 1 if len(keys) else 0
        self.idx = rng.integers(0, nu, size=(N_BOOT, nu)) if nu else np.zeros((N_BOOT, 0), int)
        self.nu = nu
        self.counts: dict[str, np.ndarray] = {}
        self._boot: dict[str, np.ndarray] = {}

    def add(self, name: str, c: np.ndarray):
        self.counts[name] = c

    def point(self, name: str, mask=None) -> np.ndarray:
        c = self.counts[name]
        return (c if mask is None else c[mask]).sum(0)

    def boot(self, name: str, mask=None) -> np.ndarray:
        key = name if mask is None else None
        if key is not None and key in self._boot:
            return self._boot[key]
        c = self.counts[name] if mask is None else self.counts[name] * mask[:, None]
        per = np.zeros((self.nu, len(COLS)))
        np.add.at(per, self.unit, c)
        out = np.zeros((N_BOOT, len(COLS)))
        for a in range(0, N_BOOT, 1000):                                    # in blocks to bound memory
            out[a:a + 1000] = per[self.idx[a:a + 1000]].sum(1)
        if key is not None:
            self._boot[key] = out
        return out


def ci(x):
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [None, None]


def p_two(d):
    d = d[np.isfinite(d)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if len(d) else None


def holm(ps: list[float | None]) -> list[float | None]:
    idx = [i for i, p in enumerate(ps) if p is not None]
    order = sorted(idx, key=lambda i: ps[i])
    out, run = [None] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - r) * ps[i]))
        out[i] = run
    return out


# ------------------------------------------------------------------ loading predictions
def load_preds(pred_dir: Path, ds: str, model: str) -> dict | None:
    """All groups of one model in one database: {'em': {key: episodes}, 'seeds': [{key: episodes}], 'info': [...]}"""
    files = sorted((pred_dir / fname(ds)).glob(f"{fname(model)}__g*.npz"))
    if not files:
        return None
    out = {"em": {}, "seeds": {}, "info": [], "files": files}
    for f in files:
        z = np.load(f, allow_pickle=False)
        for k in z.files:
            tag, key = k.split("__", 1)
            if tag == "em":
                out["em"][key] = z[k]
            elif tag.startswith("e"):
                out["seeds"].setdefault(int(tag[1:]), {})[key] = z[k]
        out["info"].append(json.loads(f.with_suffix(".json").read_text(encoding="utf-8")))
    return out


def traces(files, keys=None) -> dict:
    out = {}
    for f in files:
        z = np.load(f, allow_pickle=False)
        for k in z.files:
            if k.startswith("p__") and (keys is None or k[3:] in keys):
                out[k[3:]] = z[k].astype(np.float32) / 255.0
    return out


# ------------------------------------------------------------------ main analysis
def analyse(smoke: bool, log=print) -> dict:
    tag = TAG + ("_smoke" if smoke else "")
    out_dir, pred_dir = RESULTS / tag, ROOT / "data" / "preds" / tag
    specs = json.loads((out_dir / "modeller.json").read_text(encoding="utf-8"))
    by = {s["name"]: s for s in specs}
    models = [s["name"] for s in specs]
    rng = np.random.default_rng(SEED)
    T, refs, metas, preds = {}, {}, {}, {}
    variants = {"primary": {}, "afl_pos": {}, "afl_neg": {}, "clinical": {}}
    t0 = time.time()
    for ds in ALL_SETS:
        meta = meta_of(ds)
        if (pred_dir / fname(ds) / "kayitlar.json").exists():
            done = {k for g in json.loads((pred_dir / fname(ds) / "kayitlar.json").read_text(encoding="utf-8"))["groups"] for k in g}
            meta = meta[meta.key.isin(done)].reset_index(drop=True)
        if len(meta) == 0:
            continue
        metas[ds] = meta
        keys = list(meta.key)
        units = meta.cpsc_patient.astype(int).to_numpy() if ds == CPSC else np.arange(len(meta))
        refs[ds] = {v: {r.key: reference(ds, r, v) for r in meta.itertuples()} for v in ("primary", "afl_pos", "afl_neg")
                    if v == "primary" or ds in EXTERNAL}
        cref = {k: load_ref(k) for k in keys} if ds == CPSC else {}
        for v in variants:
            variants[v][ds] = Table(ds, keys, units, np.random.default_rng(SEED + ALL_SETS.index(ds)))
        T[ds] = variants["primary"][ds]
        preds[ds] = {}
        for m in models:
            pr = load_preds(pred_dir, ds, m)
            if pr is None:
                continue
            preds[ds][m] = pr
            for v, tabs in variants.items():
                if v != "primary" and ds not in EXTERNAL:
                    continue
                rf = refs[ds]["primary" if v == "clinical" else v]
                c = np.zeros((len(keys), len(COLS)))
                for i, k in enumerate(keys):
                    if k in pr["em"]:
                        c[i] = score(rf[k], pr["em"][k], cref.get(k), clin=(v == "clinical"))
                tabs[ds].add(m, c)
            for si, eps in pr["seeds"].items():                 # every seed on its own (primary labels)
                c = np.zeros((len(keys), len(COLS)))
                for i, k in enumerate(keys):
                    if k in eps:
                        c[i] = score(refs[ds]["primary"][k], eps[k], cref.get(k))
                T[ds].add(f"{m}#s{si}", c)
        # Wen & Kang style union of the frozen binary outputs of its three members
        mem = ["rr_lstm", "crnn", "unet"]
        if all(m in preds[ds] for m in mem):
            for v, tabs in variants.items():
                if v != "primary" and ds not in EXTERNAL:
                    continue
                rf = refs[ds]["primary" if v == "clinical" else v]
                c = np.zeros((len(keys), len(COLS)))
                for i, k in enumerate(keys):
                    if all(k in preds[ds][m]["em"] for m in mem):
                        n10 = rf[k]["n10"]
                        mask = np.zeros(n10, dtype=bool)
                        for m in mem:
                            mask |= mask_from_episodes(np.minimum(preds[ds][m]["em"][k], n10), n10)
                        c[i] = score(rf[k], post_alt(mask.astype(np.float32), 0.5, 3.0, 3.0), cref.get(k), clin=(v == "clinical"))
                tabs[ds].add("wenkang_union", c)
        log(f"   {SHORT[ds]}: {len(keys)} kayıt, {len(preds[ds])} model puanlandı ({time.time() - t0:.0f} sn)")
    ext = [d for d in EXTERNAL if d in T]
    all_models = [m for m in models + ["wenkang_union"] if any(m in T[d].counts for d in T)]

    def P1(m, boot=False, tabs=T):
        if CPSC not in tabs or m not in tabs[CPSC].counts:
            return None
        return metrics(tabs[CPSC].boot(m) if boot else tabs[CPSC].point(m))["U"]

    def P2(m, boot=False, tabs=T, masks=None):
        vals = []
        for d in ext:
            if d not in tabs or m not in tabs[d].counts:
                return None
            mk = None if masks is None else masks[d]
            vals.append(metrics(tabs[d].boot(m, mk) if boot else tabs[d].point(m, mk))["ep_f1"])
        return np.mean(vals, axis=0) if len(vals) == len(EXTERNAL) or smoke and vals else None

    res = {"n_boot": N_BOOT, "models": {}, "datasets": {SHORT[d]: {"n_records": len(metas[d]), "hours": float(metas[d].duration_s.sum() / 3600)}
                                                         for d in metas}}
    for m in all_models:
        e = {"name": NAMES.get(m, m), "group": by.get(m, {}).get("group", "baseline"), "threshold": by.get(m, {}).get("thr"),
             "n_seeds": len(by.get(m, {}).get("weights", [])) or None, "by_dataset": {}}
        p1, p2 = P1(m), P2(m)
        if p1 is not None:
            e["P1"], e["P1_ci"] = float(p1), ci(P1(m, True))
        if p2 is not None:
            e["P2"], e["P2_ci"] = float(p2), ci(P2(m, True))
        for d in T:
            if m not in T[d].counts:
                continue
            pt, bt = metrics(T[d].point(m)), metrics(T[d].boot(m))
            e["by_dataset"][SHORT[d]] = {k: (None if not np.isfinite(pt[k]) else float(pt[k])) for k in pt} | {
                k + "_ci": ci(bt[k]) for k in ("U", "ep_f1", "ep_se", "ep_ppv", "pt5_f1", "d_f1", "d_se", "d_sp", "burden_mae",
                                               "ep_per_hour", "fa_min_per_hour", "cls_acc", "cls_macro_f1")}
        seeds = sorted({k.split("#s")[1] for d in T for k in T[d].counts if k.startswith(m + "#s")})
        if len(seeds) > 1:
            e["seeds"] = {"P1": [None if P1(f"{m}#s{s}") is None else float(P1(f"{m}#s{s}")) for s in seeds],
                          "P2": [None if P2(f"{m}#s{s}") is None else float(P2(f"{m}#s{s}")) for s in seeds]}
        res["models"][m] = e

    def diff(a, b, fn, **kw):
        x, y = fn(a, **kw), fn(b, **kw)
        if x is None or y is None:
            return None
        d = fn(a, True, **kw) - fn(b, True, **kw)
        return {"a": a, "b": b, "diff": float(x - y), "ci": ci(d), "p": p_two(d), "lower_one_sided_95": float(np.nanpercentile(d, 5))}

    # ---------------------------------------------------------- pre-registered tests (plan section 10)
    cmp_base, best_cont = "rr_lstm", "rr_lstm"                  # fixed from the out-of-fold scores before Phase 5
    h1 = [("P1", diff("mamba", "mamba_ctx30s", P1)), ("P2", diff("mamba", "mamba_ctx30s", P2)),
          ("P1", diff("mamba", cmp_base, P1)), ("P2", diff("mamba", cmp_base, P2))]
    for (ep, t), ph in zip(h1, holm([None if t is None else t["p"] for _, t in h1])):
        if t is not None:
            t.update(endpoint=ep, p_holm=ph)
    baselines = [m for m in all_models if res["models"][m]["group"] == "baseline"]
    h2 = [diff("mamba", b, P2) for b in baselines]
    for t, ph in zip(h2, holm([None if t is None else t["p"] for t in h2])):
        if t is not None:
            t.update(endpoint="P2", p_holm=ph)
    h3 = diff("snn", best_cont, P2)
    if h3 is not None:
        h3.update(endpoint="P2", margin=-MARGIN, non_inferior=bool(h3["lower_one_sided_95"] > -MARGIN))
    res["tests"] = {"H1": [t for _, t in h1 if t is not None], "H2": [t for t in h2 if t is not None], "H3": h3}

    # ---------------------------------------------------------- exploratory comparisons
    exp = {}
    for a, b in [(m, "mamba") for m in all_models if res["models"][m]["group"] == "mamba_abl"] + \
                [(m, "snn") for m in all_models if res["models"][m]["group"] == "snn_abl"] + \
                [(m, "rr_lstm") for m in all_models if res["models"][m]["group"] in ("snn", "snn_abl", "small", "mamba", "mamba_abl")] + \
                [(m, "snn") for m in all_models if res["models"][m]["group"] == "small"]:
        exp[f"{a}__vs__{b}"] = {"P1": diff(a, b, P1), "P2": diff(a, b, P2)}
    res["exploratory"] = exp

    # ---------------------------------------------------------- sensitivity analyses
    sens = {}
    for v in ("afl_pos", "afl_neg", "clinical"):
        sens[v] = {m: (None if P2(m, tabs=variants[v]) is None else
                       {"P2": float(P2(m, tabs=variants[v])), "P2_ci": ci(P2(m, True, tabs=variants[v])),
                        "by_dataset": {SHORT[d]: float(metrics(variants[v][d].point(m))["ep_f1"]) for d in ext}})
                   for m in all_models}
        sens[v]["H3"] = diff("snn", best_cont, P2, tabs=variants[v])
    afdb = "afdb_1.0.0"
    if afdb in T and afdb in preds:                              # P2 on the AFDB recordings that every model can read
        has = np.array([all(k in preds[afdb][m]["em"] for m in preds[afdb]) for k in T[afdb].keys])
        masks = {d: (has if d == afdb else np.ones(len(T[d].keys), bool)) for d in ext}
        sens["afdb_common"] = {"n_records": int(has.sum()),
                               "P2": {m: (None if P2(m, masks=masks) is None else float(P2(m, masks=masks))) for m in all_models},
                               "H3": diff("snn", best_cont, P2, masks=masks)}
    sens["endpoint_tolerance"] = {m: {SHORT[d]: {f"{t}s": float(metrics(T[d].point(m))[f"pt{t}_f1"]) for t in TOLS}
                                      for d in T if m in T[d].counts and d != NSRDB} for m in all_models}
    # other post-processing constants (exploratory; the frozen rule is 3 s / 3 s)
    post = {}
    for m in [x for x in ("rr_lstm", "crnn", "mamba", "snn") if x in all_models]:
        post[m] = {}
        for gap, mn in ((1, 1), (3, 3), (5, 5), (10, 10)):
            tabs = {}
            for d in [CPSC] + ext:
                if d not in T or m not in preds[d]:
                    continue
                tr = traces(preds[d][m]["files"])
                cref = {k: load_ref(k) for k in T[d].keys} if d == CPSC else {}
                c = np.zeros((len(T[d].keys), len(COLS)))
                for i, k in enumerate(T[d].keys):
                    if k in tr:
                        c[i] = score(refs[d]["primary"][k], post_alt(tr[k], by[m]["thr"], gap, mn), cref.get(k))
                tabs[d] = Table(d, T[d].keys, np.arange(len(T[d].keys)), rng)
                tabs[d].add(m, c)
            p1, p2 = P1(m, tabs=tabs), P2(m, tabs=tabs)
            post[m][f"{gap}s_{mn}s"] = {"P1": None if p1 is None else float(p1), "P2": None if p2 is None else float(p2)}
    sens["postprocessing"] = post
    res["sensitivity"] = sens

    # ---------------------------------------------------------- efficiency and estimated energy on the test data
    import af_snn as S
    conf = json.loads((ROOT / "configs" / "faz4b.json").read_text(encoding="utf-8"))["energy"]
    eff = {}
    small = json.loads((out_dir / "kucuk_lstm.json").read_text(encoding="utf-8")) if (out_dir / "kucuk_lstm.json").exists() else {}
    beats_per_hour = None
    for m in models:
        hs = ss = 0.0
        mem, st = 0, None
        for d in preds:
            for info in preds[d].get(m, {"info": []})["info"]:
                hs, ss = hs + info["hours"] * info["n_seeds"], ss + info["seconds"]
                mem = max(mem, info.get("peak_mem_mb") or 0)
                st = S.add_stats(st, info.get("snn"))
        e = {"hours_per_second": hs / ss if ss > 0 else None, "peak_mem_mb": mem or None}
        if st is not None:
            e["energy"] = S.energy(st, conf["e_mac_pj"], conf["e_ac_pj"], conf["e_mul_pj"])
            if by[m]["cfg"].get("input") == "rr":
                beats_per_hour = e["energy"]["beats"] / max(e["energy"]["hours"], 1e-9)
        mc = by[m]["cfg"].get("model", {}) if by[m]["family"] == "rr_lstm" else None
        if mc is not None:
            e["mac_per_beat"] = S.lstm_macs_per_beat(int(mc.get("hidden", 64)), int(mc.get("layers", 2)))
            e["nj_per_beat"] = e["mac_per_beat"] * conf["e_mac_pj"] / 1000.0
        if m in small:
            e["oof_U"], e["oof_ep_f1"] = small[m]["oof_U"], small[m]["detail"]["episode"]["f1"]
        eff[m] = e
    res["efficiency"] = eff
    res["beats_per_hour"] = beats_per_hour

    # per-recording table of the main result (primary labels)
    rows = []
    for d in T:
        for m in all_models:
            if m in T[d].counts:
                df = pd.DataFrame(T[d].counts[m], columns=COLS)
                df.insert(0, "key", T[d].keys)
                df.insert(0, "model", m)
                df.insert(0, "dataset", SHORT[d])
                rows.append(df[["dataset", "model", "key", "n", "u", "ceil", "ep_tp", "ep_fn", "ep_fp", "pt5_tp", "pt5_fn", "pt5_fp",
                                "d_tp", "d_fp", "d_fn", "d_tn", "valid_s", "n_pred", "b_diff"]])
    if rows:
        pd.concat(rows).to_csv(out_dir / "kayit_duzeyi.csv", index=False, float_format="%.4f")
    write_json(out_dir / "ozet.json", res)
    return res


# ------------------------------------------------------------------ report
def write_report(res: dict, smoke: bool):
    fmt = f3.fmt
    tag = TAG + ("_smoke" if smoke else "")
    M = res["models"]
    order = sorted(M, key=lambda m: -(M[m].get("P2") if M[m].get("P2") is not None else -1))
    rng_ = lambda c, nd=3: "-" if not c or c[0] is None else f"{fmt(c[0], nd)} ; {fmt(c[1], nd)}"
    pv = lambda p: "-" if p is None else ("< 0,001" if p < 0.001 else fmt(p))
    dsn = [d for d in ("CPSC2021", "SHDB-AF", "LTAFDB", "AFDB", "NSRDB") if d in res["datasets"]]
    ext = [d for d in dsn if d in ("SHDB-AF", "LTAFDB", "AFDB")]
    g = lambda m, d, k: M[m]["by_dataset"].get(d, {}).get(k)
    L = ["# Faz 5 raporu: iç test, dış doğrulama, istatistik ve verimlilik", "",
         f"Üretim: `src/faz5_analiz.py`, {time.strftime('%Y-%m-%d %H:%M')}. Tahminler: `src/faz5_run.py` (`data/preds/{tag}/`). "
         "Bu fazda hiçbir ayar yapılmadı: her model, kat dışı skorlarından dondurulmuş eşiği ve ortak son işlemi kullanır. "
         "Ana sonuç, tohumların olasılık ortalamasıdır. Güven aralıkları: yüzdelik bootstrap, "
         f"{fmt(res['n_boot'])} yineleme (CPSC2021'de hasta, dış veri tabanlarında kayıt düzeyi). Birinci kanal değerlendirilmiştir."
         + (" **Duman testi: sonuçlar geçerli değildir.**" if smoke else ""), "",
         "| Veri tabanı | Kayıt | Saat |", "|---|---|---|"]
    L += [f"| {d} | {res['datasets'][d]['n_records']} | {fmt(res['datasets'][d]['hours'], 1)} |" for d in dsn]
    L += ["", "## 1. Birincil uç noktalar", "",
          "P1: iç test setinde (CPSC2021, bölüm 0) resmî skor U. P2: SHDB-AF, LTAFDB ve AFDB'de atak düzeyi F1'in aritmetik ortalaması "
          "(IoU >= 0,5).", "",
          "| Model | Tohum | Eşik | P1: U (iç test) | %95 GA | U / tavan | P2: atak F1 (dış) | %95 GA | " + " | ".join(f"F1 {d}" for d in ext) + " |",
          "|---|---|---|---|---|---|---|---|" + "---|" * len(ext)]
    for m in order:
        e = M[m]
        L.append(f"| {e['name']} | {e.get('n_seeds') or '-'} | {fmt(e.get('threshold'), 2)} | {fmt(e.get('P1'), 4)} | {rng_(e.get('P1_ci'))} | "
                 f"{fmt(g(m, 'CPSC2021', 'U_ratio'))} | {fmt(e.get('P2'), 4)} | {rng_(e.get('P2_ci'))} | "
                 + " | ".join(fmt(g(m, d, "ep_f1")) for d in ext) + " |")
    if "CPSC2021" in dsn and order:
        L += ["", f"İç test setinde kusursuz tahminin skoru: {fmt(g(order[0], 'CPSC2021', 'U_ceiling'), 4)}. AFDB'de sinyali olmayan iki "
                  "kayıt yalnızca RR girdili modellerde puanlanır (plan bölüm 2)."]
    # ---------------------------------------------------------- hypothesis tests
    t = res["tests"]
    L += ["", "## 2. Önceden tanımlı testler (plan bölüm 10)", "",
          "### 2.1 H1: Mamba (tam bağlam) - Mamba (30 sn bağlam); Mamba (tam bağlam) - en iyi temel model (Holm, 4 test)", "",
          "| Karşılaştırma | Uç nokta | Fark | %95 GA | p | p (Holm) |", "|---|---|---|---|---|---|"]
    for x in t["H1"]:
        L.append(f"| {NAMES.get(x['a'], x['a'])} - {NAMES.get(x['b'], x['b'])} | {x['endpoint']} | {fmt(x['diff'])} | {rng_(x['ci'])} | {pv(x['p'])} | {pv(x['p_holm'])} |")
    L += ["", f"### 2.2 H2: Mamba (tam bağlam) - her temel model, P2 (Holm, {len(t['H2'])} test)", "",
          "| Temel model | Fark (Mamba - temel) | %95 GA | p | p (Holm) |", "|---|---|---|---|---|"]
    for x in t["H2"]:
        L.append(f"| {NAMES.get(x['b'], x['b'])} | {fmt(x['diff'])} | {rng_(x['ci'])} | {pv(x['p'])} | {pv(x['p_holm'])} |")
    L += ["", "### 2.3 H3: spiking ağ - en iyi sürekli model (RR-LSTM), P2; tek yönlü, sınır -0,05", ""]
    if t["H3"]:
        x = t["H3"]
        L += [f"Fark: {fmt(x['diff'])} (iki yönlü %95 GA {rng_(x['ci'])}); tek yönlü %95 alt sınır: {fmt(x['lower_one_sided_95'])}. "
              f"Sınır -0,05: **{'eşdeğerlik altı olmama gösterildi' if x['non_inferior'] else 'eşdeğerlik altı olmama gösterilemedi'}**."]
    else:
        L += ["Hesaplanamadı (tahmin dosyası eksik)."]
    # ---------------------------------------------------------- per database detail
    L += ["", "## 3. Veri tabanı bazında atak ve süre düzeyi sonuçlar", ""]
    for d in [x for x in dsn if x != "NSRDB"]:
        L += [f"### {d}", "",
              "| Model | Atak F1 | %95 GA | Duyarlılık | PÖD | Referans atak | Tahmin atak | Uç nokta F1 (±5 sn) | Süre F1 | Süre duyarlılığı | Süre özgüllüğü | AF yükü OMH (yp) | Yanlılık ± SS (yp) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in order:
            if d not in M[m]["by_dataset"]:
                continue
            L.append(f"| {M[m]['name']} | {fmt(g(m, d, 'ep_f1'))} | {rng_(g(m, d, 'ep_f1_ci'))} | {fmt(g(m, d, 'ep_se'))} | {fmt(g(m, d, 'ep_ppv'))} | "
                     f"{fmt(g(m, d, 'n_ref_ep'), 0)} | {fmt(g(m, d, 'n_pred_ep'), 0)} | {fmt(g(m, d, 'pt5_f1'))} | {fmt(g(m, d, 'd_f1'))} | "
                     f"{fmt(g(m, d, 'd_se'))} | {fmt(g(m, d, 'd_sp'))} | {fmt(g(m, d, 'burden_mae'), 2)} | "
                     f"{fmt(g(m, d, 'burden_bias'), 2)} ± {fmt(g(m, d, 'burden_sd'), 2)} |")
        L.append("")
    L += ["OMH: ortalama mutlak hata; yp: yüzde puanı. Yanlılık ± SS: kayıt başına (tahmin - referans) AF yükü farkının ortalaması ve "
          "standart sapması (Bland-Altman; uyum sınırları yanlılık ± 1,96 SS).", ""]
    if "CPSC2021" in dsn:
        L += ["## 4. İç test: kayıt sınıfı ve atak süresine göre duyarlılık", "",
              "| Model | Kayıt sınıfı doğruluğu | Makro F1 | AF var/yok duyarlılık | AF var/yok özgüllük | < 30 sn | 30 sn - 5 dk | > 5 dk |",
              "|---|---|---|---|---|---|---|---|"]
        for m in order:
            if "CPSC2021" in M[m]["by_dataset"]:
                L.append(f"| {M[m]['name']} | {fmt(g(m, 'CPSC2021', 'cls_acc'))} | {fmt(g(m, 'CPSC2021', 'cls_macro_f1'))} | "
                         f"{fmt(g(m, 'CPSC2021', 'af_se'))} | {fmt(g(m, 'CPSC2021', 'af_sp'))} | "
                         + " | ".join(f"{fmt(g(m, 'CPSC2021', 'se_' + b))} (n={fmt(g(m, 'CPSC2021', 'n_' + b), 0)})" for b in BINS) + " |")
        L.append("")
    if "NSRDB" in dsn:
        L += ["## 5. NSRDB: yanlış alarm", "",
              "| Model | Saat başına tahmin edilen atak | %95 GA | Saat başına yanlış AF dakikası | %95 GA | Süre özgüllüğü |", "|---|---|---|---|---|---|"]
        for m in sorted([m for m in M if "NSRDB" in M[m]["by_dataset"]], key=lambda m: g(m, "NSRDB", "fa_min_per_hour") or 0):
            L.append(f"| {M[m]['name']} | {fmt(g(m, 'NSRDB', 'ep_per_hour'), 3)} | {rng_(g(m, 'NSRDB', 'ep_per_hour_ci'))} | "
                     f"{fmt(g(m, 'NSRDB', 'fa_min_per_hour'), 3)} | {rng_(g(m, 'NSRDB', 'fa_min_per_hour_ci'))} | {fmt(g(m, 'NSRDB', 'd_sp'), 4)} |")
        L.append("")
    # ---------------------------------------------------------- ablations and exploratory comparisons
    L += ["## 6. Ablasyonlar ve keşifsel karşılaştırmalar (p düzeltilmemiş)", "",
          "| Karşılaştırma (A - B) | P1 farkı | %95 GA | p | P2 farkı | %95 GA | p |", "|---|---|---|---|---|---|---|"]
    for k, x in res["exploratory"].items():
        a, b = k.split("__vs__")
        c = lambda y: "- | - | -" if y is None else f"{fmt(y['diff'])} | {rng_(y['ci'])} | {pv(y['p'])}"
        L.append(f"| {NAMES.get(a, a)} - {NAMES.get(b, b)} | {c(x['P1'])} | {c(x['P2'])} |")
    # ---------------------------------------------------------- sensitivity
    s = res["sensitivity"]
    L += ["", "## 7. Duyarlılık analizleri", "", "### 7.1 Etiket kuralları (P2)", "",
          "| Model | Birincil (AFL yok sayılır) | AFL = AF | AFL = AF dışı | Klinik tanım (30 sn) |", "|---|---|---|---|---|"]
    for m in order:
        if M[m].get("P2") is None:
            continue
        L.append(f"| {M[m]['name']} | {fmt(M[m]['P2'])} | " + " | ".join(fmt((s[v].get(m) or {}).get("P2")) for v in ("afl_pos", "afl_neg", "clinical")) + " |")
    L += ["", "Klinik tanım: 30 sn'den kısa boşluklar birleştirilir, yalnızca 30 sn ve üzeri ataklar puanlanır (referans ve tahmine aynı işlem).", "",
          "H3 farkı (spiking ağ - RR-LSTM, P2) duyarlılık koşullarında:", "",
          "| Koşul | Fark | %95 GA | Tek yönlü %95 alt sınır |", "|---|---|---|---|"]
    for v, lab in (("afl_pos", "AFL = AF"), ("afl_neg", "AFL = AF dışı"), ("clinical", "Klinik tanım"), ("afdb_common", "AFDB: ortak kayıtlar")):
        x = (s.get(v) or {}).get("H3")
        if x:
            L.append(f"| {lab} | {fmt(x['diff'])} | {rng_(x['ci'])} | {fmt(x['lower_one_sided_95'])} |")
    L += ["", "### 7.2 Uç nokta toleransı (uç nokta F1; ±2 / ±5 / ±10 sn)", "", "| Model | " + " | ".join(d for d in dsn if d != "NSRDB") + " |",
          "|---|" + "---|" * len([d for d in dsn if d != "NSRDB"])]
    for m in order:
        et = s["endpoint_tolerance"].get(m, {})
        L.append(f"| {M[m]['name']} | " + " | ".join(
            " / ".join(fmt(et.get(d, {}).get(f"{t}s")) for t in (2, 5, 10)) for d in dsn if d != "NSRDB") + " |")
    L += ["", "### 7.3 Son işlem sabitleri (keşifsel; dondurulmuş kural 3 sn / 3 sn)", "",
          "| Model | Boşluk / en kısa atak | P1 | P2 |", "|---|---|---|---|"]
    for m, d in s["postprocessing"].items():
        for k, x in d.items():
            L.append(f"| {NAMES.get(m, m)} | {k.replace('s_', ' sn / ').replace('s', ' sn')} | {fmt(x['P1'], 4)} | {fmt(x['P2'], 4)} |")
    # ---------------------------------------------------------- efficiency
    ef = res["efficiency"]
    L += ["", "## 8. Verimlilik ve tahmini enerji", "",
          "Hız: bu fazdaki çıkarımın ölçülen süresinden (model yükleme dahil), tohum başına. Enerji: işlem sayısına dayalı tahmin "
          "(plan 14.4, madde 7); spiking ağlarda sayım bu fazın test verisi üzerinde yapıldı; RR-LSTM modellerinde çözümsel.", "",
          "| Model | P1 | P2 | Hız (saat EKG / sn) | Tepe GPU belleği (MB) | Ateşleme oranı | nJ / vuruş | nJ / vuruş (sızıntı dahil) |", "|---|---|---|---|---|---|---|---|"]
    for m in order:
        e = ef.get(m)
        if not e:
            continue
        en = e.get("energy") or {}
        nj = en.get("nj_per_beat", e.get("nj_per_beat"))
        L.append(f"| {M[m]['name']} | {fmt(M[m].get('P1'), 4)} | {fmt(M[m].get('P2'), 4)} | {fmt(e.get('hours_per_second'), 1)} | {fmt(e.get('peak_mem_mb'))} | "
                 f"{fmt(en.get('firing_rate'))} | {fmt(nj, 2)} | {fmt(en.get('nj_per_beat_with_leak'), 2)} |")
    L += ["", "Parametre sayıları Faz 3, 4A ve 4B raporlarındadır. Saniyelik EKG başına MAC sayımı ve doğruluk-enerji grafiği Faz 6'daki "
              "şekillerle birlikte üretilecektir; bu tablo o grafiğin verisidir.", "",
          "## 9. Tohumlar arası yayılım", "", "| Model | P1 (tohumlar) | P2 (tohumlar) | P1 (olasılık ortalaması) | P2 (olasılık ortalaması) |", "|---|---|---|---|---|"]
    for m in order:
        sd = M[m].get("seeds")
        if sd:
            L.append(f"| {M[m]['name']} | " + " / ".join(fmt(x, 4) for x in sd["P1"]) + " | " + " / ".join(fmt(x, 4) for x in sd["P2"])
                     + f" | {fmt(M[m].get('P1'), 4)} | {fmt(M[m].get('P2'), 4)} |")
    evalp = DOCS / "faz_5_degerlendirme.md"
    L += ["", "## 10. Değerlendirme", ""]
    L += [evalp.read_text(encoding="utf-8").strip()] if evalp.exists() and not smoke else ["_Sonuçlar incelendikten sonra `docs/faz_5_degerlendirme.md` dosyasına yazılacak._"]
    L.append("")
    (DOCS / ("faz_5_rapor.md" if not smoke else "faz_5_rapor_duman.md")).write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="rebuild the report from results/<tag>/ozet.json")
    args = ap.parse_args()
    tag = TAG + ("_smoke" if args.smoke else "")
    t0 = time.time()
    if args.report_only:
        res = json.loads((RESULTS / tag / "ozet.json").read_text(encoding="utf-8"))
    else:
        print("Puanlama ve bootstrap...")
        res = analyse(args.smoke)
    write_report(res, args.smoke)
    if args.smoke:                       # a few short recordings only: no numbers are shown before the full analysis
        print(f" ANALİZ DUMAN TESTİ GEÇTİ ({len(res['models'])} model, {len(res['datasets'])} veri tabanı; {(time.time() - t0) / 60:.1f} dk)")
        return 0
    M = res["models"]
    print("\n" + "=" * 70 + "\n FAZ 5 ÖZETİ\n" + "=" * 70)
    for m in sorted(M, key=lambda m: -(M[m].get("P2") if M[m].get("P2") is not None else -1)):
        p1, p2 = M[m].get("P1"), M[m].get("P2")
        print(f" {m:<16} P1 (iç test U) = {'-' if p1 is None else format(p1, '.4f')}   P2 (dış atak F1) = {'-' if p2 is None else format(p2, '.4f')}")
    h3 = res["tests"]["H3"]
    if h3:
        print(f" H3: fark {h3['diff']:.3f}, tek yönlü alt sınır {h3['lower_one_sided_95']:.3f} -> "
              + ("eşdeğerlik altı olmama gösterildi" if h3["non_inferior"] else "gösterilemedi"))
    print(f" Süre: {(time.time() - t0) / 60:.1f} dk   Rapor: docs\\faz_5_rapor{'_duman' if args.smoke else ''}.md   Özet: results\\{tag}\\ozet.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
