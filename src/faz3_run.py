"""Faz 3: baseline models on CPSC2021 (development folds only; the internal test set is never loaded).

Stages (docs/analiz_plani.md, section 5):
  search  each model family: every configuration of its grid, validated on folds 1 and 2
  cv      the selected configuration on all five folds; threshold and training length from the
          pooled out-of-fold official score
  final   three seeds trained on all 88 development patients; weights saved for Faz 5
  report  docs/faz_3_rapor.md

Every finished run is stored, so an interrupted job continues where it stopped.

Usage (from the project root):
    python src/faz3_run.py --smoke        # a few minutes: every family end to end on a small subset + time estimate
    python src/faz3_run.py                # everything
    python src/faz3_run.py --families crnn transformer
    python src/faz3_run.py --stage report
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpsc2021_score as cs  # noqa: E402
from af_eval import THRESHOLDS, mask_from_episodes, postprocess, runs, official_endpoints, OfficialScorer  # noqa: E402
from common import DOCS, RESULTS, ROOT, SEED, ensure_dirs, log_experiment, write_json  # noqa: E402

CONFIG = ROOT / "configs" / "faz3.json"
DEV_PARTS = (1, 2, 3, 4, 5)
NAMES = {"rr_xgb": "RR öznitelikleri + XGBoost", "rr_logreg": "RR öznitelikleri + lojistik regresyon",
         "rr_lstm": "RR dizisi + çift yönlü LSTM (Wen ve Kang'dan)", "cnn_win": "1B artık CNN, 10 sn pencere",
         "resnet_deep": "Derin artık ağ, 12 sn pencere (yarışma birincisinden esinlenen)",
         "crnn": "CNN + çift yönlü GRU", "transformer": "Yamalı Transformer",
         "unet": "1B U-Net (Wen ve Kang'dan)", "hu2023": "Artık bloklar + Transformer, vuruş penceresi (Hu ve ark.'dan)",
         "wenkang_union": "Wen ve Kang birleşimi (RR-LSTM, CNN-GRU, U-Net birleşim kuralı)"}


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Store:
    """Run results on disk: metrics as JSON (tracked), probability traces as .npz (data/, not tracked)."""

    def __init__(self, smoke: bool, tag: str = "faz3"):
        tag = f"{tag}_smoke" if smoke else tag
        self.runs = RESULTS / tag / "runs"
        self.preds = ROOT / "data" / "preds" / tag
        self.weights = ROOT / "checkpoints" / tag
        self.out = RESULTS / tag
        for d in (self.runs, self.preds, self.weights):
            d.mkdir(parents=True, exist_ok=True)

    def done(self, run_id: str) -> bool:
        return (self.runs / f"{run_id}.json").exists()

    def load(self, run_id: str) -> dict:
        return json.loads((self.runs / f"{run_id}.json").read_text(encoding="utf-8"))

    def save(self, run_id: str, res: dict):
        for step, probs in res.pop("probs", {}).items():
            ev = res["eval_U"][step]
            np.savez_compressed(self.preds / f"{run_id}__step{step}.npz", keys=np.array(ev["keys"]), U=ev["U"], Ur=ev["Ur"],
                                **{f"p__{k}": v.astype(np.float16) for k, v in probs.items()})
        res.pop("eval_U", None)
        res.pop("model", None)
        write_json(self.runs / f"{run_id}.json", res)

    def pred(self, run_id: str, step) -> dict:
        z = np.load(self.preds / f"{run_id}__step{step}.npz", allow_pickle=False)
        return {"keys": [str(k) for k in z["keys"]], "U": z["U"], "Ur": z["Ur"],
                "probs": {k[3:]: z[k] for k in z.files if k.startswith("p__")}}


# ------------------------------------------------------------------ single runs
def run_neural(family, cfg, data, val_part, seed, steps, store, run_id, eval_fracs, weights=None, stop_at=None, log=print):
    from af_train import train_run
    train_parts = [p for p in DEV_PARTS if p != val_part]
    res = train_run(family, cfg, data, train_parts, val_part, seed, steps, eval_fracs, weights, stop_at, log)
    res["cfg"] = cfg
    res["run_id"] = run_id
    store.save(run_id, res)
    return store.load(run_id)


def tab_features(data):
    from af_rr import rr_feature_matrix
    if not hasattr(data, "_rr_feat"):
        data._rr_feat = [rr_feature_matrix(b) for b in data.beats_s]
        data._rr_lab = np.split(data.beat_lab.cpu().numpy(), np.cumsum([r.nb for r in data.recs])[:-1])
    return data._rr_feat, data._rr_lab


def run_tabular(family, cfg, data, val_part, seed, store, run_id, weights=None, log=print):
    from af_data import beat_probs_to_grid
    from af_rr import fit_tabular, predict_tabular
    from af_train import evaluate
    t0 = time.time()
    feats, labs = tab_features(data)
    tr = data.rec_ids([p for p in DEV_PARTS if p != val_part])
    X = np.concatenate([feats[i] for i in tr])
    y = np.concatenate([labs[i] for i in tr]).astype(np.int32)
    sw = None
    if cfg.get("pat_weight"):                        # every patient gets the same total weight (mean weight 1)
        nb = np.array([len(labs[i]) for i in tr], dtype=np.float64)
        pat = data.rec_pat[tr]
        tot = np.zeros(int(pat.max()) + 1)
        np.add.at(tot, pat, nb)
        sw = np.repeat(1.0 / tot[pat], nb.astype(int))
        sw = (sw / sw.mean()).astype(np.float32)
    m = fit_tabular(family, cfg, X, y, seed, data.device.type == "cuda", sw)
    res = {"family": family, "kind": "tab", "n_params": None, "steps": 1, "seed": seed, "val_part": val_part,
           "cfg": cfg, "run_id": run_id, "n_train_beats": int(len(y)), "checkpoints": {}, "probs": {}, "eval_U": {}}
    if val_part is not None:
        te = time.time()
        probs = {}
        for i in data.rec_ids([val_part]):
            r = data.recs[i]
            probs[r.key] = beat_probs_to_grid(data.beats_s[i], predict_tabular(m, feats[i]), r.n10)
        ev = evaluate(data, probs)
        mu = ev["U"].mean(0)
        j = int(mu.argmax())
        res["checkpoints"]["1"] = {"U_by_thr": mu.tolist(), "best_thr": float(THRESHOLDS[j]), "best_U": float(mu[j]),
                                   "eval_seconds": round(time.time() - te, 1)}
        res["probs"]["1"], res["eval_U"]["1"] = probs, ev
        log(f"      doğrulama U {mu[j]:.4f} (eşik {THRESHOLDS[j]:.2f})")
    if weights is not None:
        weights.parent.mkdir(parents=True, exist_ok=True)
        with open(weights, "wb") as f:
            pickle.dump({"family": family, "cfg": cfg, "seed": seed, "model": m}, f)
    res["total_seconds"] = res["train_seconds"] = round(time.time() - t0, 1)
    store.save(run_id, res)
    return store.load(run_id)


def run_steps(fam_cfg, cfg, steps_scale) -> int:
    return max(10, int(round(fam_cfg["steps"] * steps_scale * float(cfg.get("steps_mult", 1.0)))))


def run_one(family, fam_cfg, cfg, data, val_part, seed, store, run_id, eval_fracs, steps_scale, weights=None,
            stop_at=None, log=print):
    from af_models import KIND
    if store.done(run_id) and (weights is None or weights.exists()):
        old = store.load(run_id)
        # a final model is reused only if it was trained with the configuration and stopping step selected now
        stale = weights is not None and (old.get("cfg") != cfg or (
            KIND[family] != "tab" and stop_at is not None and old.get("stopped_at") != min(stop_at, old.get("steps", stop_at))))
        if not stale:
            return old
        log(f"   [{run_id}] seçilen yapılandırma değişti, yeniden eğitiliyor")
    else:
        log(f"   [{run_id}]")
    if KIND[family] == "tab":
        return run_tabular(family, cfg, data, val_part, seed, store, run_id, weights, log)
    steps = run_steps(fam_cfg, cfg, steps_scale)
    return run_neural(family, cfg, data, val_part, seed, steps, store, run_id, eval_fracs, weights, stop_at, log)


# ------------------------------------------------------------------ pooling over folds
def pooled(store: Store, run_ids: list[str]) -> dict:
    """Stack the per-record official scores of several validation runs: U[record, checkpoint, threshold]."""
    steps = sorted(store.load(run_ids[0])["checkpoints"], key=int)
    keys, U, fold = [], [], []
    for rid in run_ids:
        r = store.load(rid)
        st = sorted(r["checkpoints"], key=int)
        per = [store.pred(rid, s) for s in st]
        keys += per[0]["keys"]
        U.append(np.stack([p["U"] for p in per], axis=1))
        fold += [r["val_part"]] * len(per[0]["keys"])
    U = np.concatenate(U)
    mean = U.mean(0)
    c, j = np.unravel_index(int(mean.argmax()), mean.shape)
    return {"keys": keys, "U": U, "fold": np.array(fold), "ckpt": int(c), "thr_idx": int(j), "best_U": float(mean[c, j]),
            "step_frac_idx": int(c), "steps": steps}


def label_traces(data, keys) -> dict:
    """The reference labels as 0/1 traces on the output grid (what a perfect model would hand over)."""
    from af_data import HOP
    by_key = {r.key: r for r in data.recs}
    out = {}
    for k in keys:
        r = by_key[k]
        m = (data.lab[r.off: r.off + r.n] == 1).float()
        pad = (-r.n) % HOP
        if pad:
            m = torch_pad(m, pad)
        out[k] = (m.view(-1, HOP).mean(1) >= 0.5).float().cpu().numpy()
    return out


def torch_pad(m, pad):
    import torch.nn.functional as F
    return F.pad(m, (0, pad))


def rule_ceiling(data, keys) -> float:
    """Official score of the reference labels after the fixed post-processing: the best any model can reach
    with the frozen rules (3 s gap filling, 3 s minimum length, 10 Hz grid)."""
    from af_data import NATIVE_PER_OUT
    tr = label_traces(data, keys)
    u = []
    for k in keys:
        ref = data.ref(k)
        ep = postprocess(tr[k], 0.5)
        u.append(OfficialScorer(ref).score(official_endpoints(ep, len(tr[k]), ref["len_sig"], NATIVE_PER_OUT))[0])
    return float(np.mean(u))


def oof_probs(store: Store, run_ids: list[str], ckpt: int) -> dict:
    out = {}
    for rid in run_ids:
        r = store.load(rid)
        st = sorted(r["checkpoints"], key=int)
        out.update(store.pred(rid, st[ckpt])["probs"])
    return out


# ------------------------------------------------------------------ stages
OOF_U: dict = {}          # family -> (record keys, per-record official score at the selected step and threshold)


def stage_family(family, conf, data, store, args, log=print) -> dict:
    from af_train import detail_metrics
    fam = conf["families"][family]
    grid = list(enumerate(fam["grid"]))[: args.max_configs]
    if args.smoke:                                   # the first and the last configuration: default and second-round options
        grid = [grid[0]] + ([grid[-1]] if len(grid) > 1 else [])
    eval_fracs = conf["eval_fracs"]
    search_parts = [1] if args.smoke else conf["search_val_parts"]
    summary = {"family": family, "name": NAMES[family], "grid_size": len(grid)}

    # --- search
    search = []
    for ci, over in grid:
        cfg = merge(fam.get("base", {}), over)
        ids = []
        for vp in search_parts:
            rid = f"{family}__c{ci}__val{vp}"
            run_one(family, fam, cfg, data, vp, SEED + 1000 * ci + vp, store, rid, eval_fracs, args.steps_scale, log=log)
            ids.append(rid)
        pl = pooled(store, ids)
        search.append({"config_index": ci, "cfg": cfg, "pooled_U": pl["best_U"], "run_ids": ids})
        log(f"   {family} yapılandırma {ci}: kat dışı U = {pl['best_U']:.4f}")
    best = max(search, key=lambda s: s["pooled_U"])
    summary["search"] = [{k: v for k, v in s.items() if k != "run_ids"} for s in search]
    summary["best_config_index"] = best["config_index"]
    summary["best_cfg"] = best["cfg"]
    if args.stage == "search" or args.smoke:
        last = store.load(best["run_ids"][0])
        summary["it_per_s"] = last.get("it_per_s")
        summary["eval_seconds"] = max((c.get("eval_seconds", 0) for c in last["checkpoints"].values()), default=0)
        summary["train_seconds"] = last.get("train_seconds")
        summary["n_params"] = last.get("n_params")
        summary["oof_U"] = best["pooled_U"]
        return summary

    # --- cross-validation with the selected configuration
    ci, cfg = best["config_index"], best["cfg"]
    ids = []
    for vp in DEV_PARTS:
        rid = f"{family}__c{ci}__val{vp}"
        run_one(family, fam, cfg, data, vp, SEED + 1000 * ci + vp, store, rid, eval_fracs, args.steps_scale, log=log)
        ids.append(rid)
    pl = pooled(store, ids)
    c, j = pl["ckpt"], pl["thr_idx"]
    thr = float(THRESHOLDS[j])
    r0 = store.load(ids[0])
    stop_at = int(pl["steps"][c])
    per_fold = {int(f): float(pl["U"][pl["fold"] == f, c, j].mean()) for f in DEV_PARTS}
    probs = oof_probs(store, ids, c)
    OOF_U[family] = (list(pl["keys"]), np.asarray(pl["U"][:, c, j], dtype=np.float64))
    det = detail_metrics(data, probs, thr)
    ceil = float(np.mean([cs.score_record(data.ref(k), cs.perfect_endpoints(data.ref(k)))["u"] for k in pl["keys"]]))
    summary.update(cv_run_ids=ids, threshold=thr, steps_total=r0["steps"], stop_at=stop_at, n_params=r0.get("n_params"),
                   oof_U=pl["best_U"], oof_U_ceiling=ceil, oof_U_ratio=pl["best_U"] / ceil,
                   oof_U_rule_ceiling=rule_ceiling(data, pl["keys"]), oof_U_by_fold=per_fold,
                   oof_U_fold_sd=float(np.std(list(per_fold.values()))), n_oof_records=len(pl["keys"]), detail=det,
                   it_per_s=r0.get("it_per_s"), peak_mem_mb=r0.get("peak_mem_mb"),
                   train_seconds_per_run=r0.get("train_seconds"))
    log(f"   {family}: 5 kat kat dışı U = {pl['best_U']:.4f} (tavan {ceil:.4f}), eşik {thr:.2f}, adım {stop_at}")
    if args.stage == "cv":
        return summary

    # --- final models on all development patients
    finals = []
    for s in conf["final_seeds"]:
        rid = f"{family}__final__seed{s}"
        ext = "pkl" if r0["kind"] == "tab" else "pt"
        w = store.weights / f"{family}__seed{s}.{ext}"
        run_one(family, fam, cfg, data, None, SEED + 7919 * s, store, rid, eval_fracs, args.steps_scale, weights=w,
                stop_at=stop_at, log=log)
        finals.append(str(w.relative_to(ROOT)).replace("\\", "/"))
    summary["final_weights"] = finals
    return summary


def stage_union(conf, data, store, summaries, log=print) -> dict | None:
    """Wen & Kang style ensemble: union of the binary outputs of the RR-LSTM, the CNN-GRU and the U-Net."""
    from af_data import NATIVE_PER_OUT
    from af_train import detail_metrics
    members = ["rr_lstm", "crnn", "unet"]
    if not all(m in summaries and "cv_run_ids" in summaries[m] for m in members):
        return None
    probs = {}
    for m in members:
        s = summaries[m]
        c = sorted(store.load(s["cv_run_ids"][0])["checkpoints"], key=int).index(str(s["stop_at"]))
        probs[m] = (oof_probs(store, s["cv_run_ids"], c), s["threshold"])
    keys = list(probs[members[0]][0])
    union, U = {}, []
    for k in keys:
        n = len(probs[members[0]][0][k])
        mask = np.zeros(n, dtype=bool)
        for m in members:
            p, thr = probs[m]
            mask |= mask_from_episodes(postprocess(p[k].astype(np.float32), thr), n)
        union[k] = mask.astype(np.float32)                  # a 0/1 trace; post-processing at 0.5 applies the common rule
        ref = data.ref(k)
        ep = postprocess(union[k], 0.5)
        U.append(OfficialScorer(ref).score(official_endpoints(ep, n, ref["len_sig"], NATIVE_PER_OUT))[0])
    ceil = float(np.mean([cs.score_record(data.ref(k), cs.perfect_endpoints(data.ref(k)))["u"] for k in keys]))
    part_of = {r.key: r.part for r in data.recs}
    U = np.array(U)
    per_fold = {int(f): float(U[[part_of[k] == f for k in keys]].mean()) for f in DEV_PARTS}
    OOF_U["wenkang_union"] = (list(keys), U.astype(np.float64))
    out = {"family": "wenkang_union", "name": NAMES["wenkang_union"], "members": members, "threshold": None,
           "oof_U": float(U.mean()), "oof_U_ceiling": ceil, "oof_U_ratio": float(U.mean()) / ceil,
           "oof_U_rule_ceiling": rule_ceiling(data, keys),
           "oof_U_by_fold": per_fold, "oof_U_fold_sd": float(np.std(list(per_fold.values()))),
           "n_oof_records": len(keys), "detail": detail_metrics(data, union, 0.5)}
    log(f"   wenkang_union: kat dışı U = {out['oof_U']:.4f}")
    return out


# ------------------------------------------------------------------ exploratory analysis of the out-of-fold scores
def explore(data, out_dir: Path, n_boot: int = 10000) -> dict | None:
    """Per-record table of the out-of-fold official scores and three descriptive analyses on it: scores by record
    class, the weight of the single most influential patient, and patient-level bootstrap intervals.
    Exploratory: none of this is one of the pre-registered tests of the analysis plan."""
    import pandas as pd
    fams = [f for f in OOF_U if len(OOF_U[f][0])]
    if not fams:
        return None
    keys = OOF_U[fams[0]][0]
    fams = [f for f in fams if set(OOF_U[f][0]) == set(keys)]
    by_key = {r.key: r for r in data.recs}
    df = pd.DataFrame({"key": keys})
    df["patient"] = [by_key[k].patient for k in keys]
    df["part"] = [by_key[k].part for k in keys]
    df["cls"] = [by_key[k].cls for k in keys]
    df["n_episodes"] = [len(data.ref(k)["af_starts"]) for k in keys]
    df["ceiling"] = [cs.score_record(data.ref(k), cs.perfect_endpoints(data.ref(k)))["u"] for k in keys]
    for f in fams:
        m = dict(zip(*OOF_U[f]))
        df[f] = [float(m[k]) for k in keys]
    df.to_csv(out_dir / "oof_U_kayit.csv", index=False, float_format="%.4f")

    fams.sort(key=lambda f: -df[f].mean())
    cls_names = {0: "nonaf", 1: "persistent", 2: "paroxysmal"}
    res = {"families": fams, "n_records": int(len(df)), "n_patients": int(df.patient.nunique()), "n_boot": n_boot,
           "ceiling_by_class": {cls_names[c]: float(g.ceiling.mean()) for c, g in df.groupby("cls")},
           "n_by_class": {cls_names[c]: int(len(g)) for c, g in df.groupby("cls")}, "by_class": {}, "gap_share": {}}
    for f in fams:
        gap = df.ceiling - df[f]
        res["by_class"][f] = {cls_names[c]: float(g[f].mean()) for c, g in df.groupby("cls")}
        res["gap_share"][f] = {cls_names[c]: float(gap[g.index].sum() / max(gap.sum(), 1e-12)) for c, g in df.groupby("cls")}
    share = df.groupby("patient").ceiling.sum() / df.ceiling.sum()
    top = int(share.idxmax())
    rest = df[df.patient != top]
    res["top_patient"] = {"patient": top, "ceiling_share": float(share.max()), "n_records": int((df.patient == top).sum()),
                          "n_episodes": int(df.n_episodes[(df.patient == top) & (df.cls == 2)].sum()),
                          "second_share": float(share.sort_values().iloc[-2]) if len(share) > 1 else None,
                          "ceiling_all": float(df.ceiling.mean()), "ceiling_excl": float(rest.ceiling.mean()),
                          "ceiling_only": float(df.ceiling[df.patient == top].mean()),
                          "U_excl": {f: float(rest[f].mean()) for f in fams},
                          "U_only": {f: float(df[f][df.patient == top].mean()) for f in fams}}
    # patient-level bootstrap: resample patients, recompute the record mean
    g = df.groupby("patient")
    sums, cnt = g[fams].sum().to_numpy(), g.size().to_numpy().astype(np.float64)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(cnt), size=(n_boot, len(cnt)))
    means = sums[idx].sum(1) / cnt[idx].sum(1)[:, None]                       # [n_boot, n_families]
    res["bootstrap"] = {}
    for q, f in enumerate(fams):
        d = means[:, 0] - means[:, q]
        b = {"U": float(df[f].mean()), "ci": [float(np.percentile(means[:, q], 2.5)), float(np.percentile(means[:, q], 97.5))]}
        if q:
            b.update(diff_vs_best=float(df[fams[0]].mean() - df[f].mean()),
                     diff_ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                     p=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))
        res["bootstrap"][f] = b
    write_json(out_dir / "kesif.json", res)
    return res


def explore_lines(ex: dict, sec: int = 7, csv: str = "results/faz3/oof_U_kayit.csv") -> list[str]:
    nm = lambda f: NAMES.get(f, f)
    cb, tp = ex["ceiling_by_class"], ex["top_patient"]
    L = ["", f"## {sec}. Keşifsel çözümlemeler (kat dışı skorlar)", "",
         "Bu bölüm analiz planındaki doğrulayıcı testlerden değildir; geliştirme katlarının kat dışı skorları üzerinde "
         f"betimleyici incelemedir. Kayıt düzeyi skorlar: `{csv}` ({fmt(ex['n_records'])} kayıt, "
         f"{ex['n_patients']} hasta).", "",
         f"### {sec}.1 Hasta düzeyi bootstrap ({fmt(ex['n_boot'])} yineleme; p değerleri düzeltilmemiş)", "",
         "| Model | Kat dışı U | %95 güven aralığı | En iyi modelle fark | Farkın %95 GA | p |", "|---|---|---|---|---|---|"]
    for f in ex["families"]:
        b = ex["bootstrap"][f]
        if "p" in b:
            p = "< 0,001" if b["p"] < 0.001 else fmt(b["p"])
            L.append(f"| {nm(f)} | {fmt(b['U'])} | {fmt(b['ci'][0])} - {fmt(b['ci'][1])} | {fmt(b['diff_vs_best'])} | "
                     f"{fmt(b['diff_ci'][0])} ; {fmt(b['diff_ci'][1])} | {p} |")
        else:
            L.append(f"| {nm(f)} | {fmt(b['U'])} | {fmt(b['ci'][0])} - {fmt(b['ci'][1])} | - | - | - |")
    L += ["", f"### {sec}.2 Kayıt sınıfına göre ortalama U", "",
          f"Tavanlar: AF dışı {fmt(cb.get('nonaf'), 2)}; kalıcı {fmt(cb.get('persistent'), 2)}; paroksismal "
          f"{fmt(cb.get('paroxysmal'), 2)}. Son sütun: tavana uzaklığın sınıflara dağılımı.", "",
          "| Model | AF dışı | Kalıcı | Paroksismal | Açığın payı: AF dışı / kalıcı / paroksismal |", "|---|---|---|---|---|"]
    for f in ex["families"]:
        c, g = ex["by_class"][f], ex["gap_share"][f]
        L.append(f"| {nm(f)} | {fmt(c.get('nonaf'))} | {fmt(c.get('persistent'))} | {fmt(c.get('paroxysmal'))} | "
                 + " / ".join(f"%{100 * g.get(k, 0):.0f}" for k in ("nonaf", "persistent", "paroxysmal")) + " |")
    L += ["", f"### {sec}.3 En ağırlıklı hastanın etkisi", "",
          f"Kusursuz tahmin puanlarının en büyük payını taşıyan hasta: {tp['patient']} (pay %{100 * tp['ceiling_share']:.1f}".replace(".", ",")
          + (f"; ikinci hasta %{100 * tp['second_share']:.1f}".replace(".", ",") if tp.get("second_share") is not None else "")
          + f"; {tp['n_records']} kayıt, paroksismal kayıtlarında {tp['n_episodes']} atak).", "",
          f"| Model | U (bütün kayıtlar) | U (bu hasta hariç; tavan {fmt(tp['ceiling_excl'])}) | Bu hastanın kayıtlarında U (tavan {fmt(tp['ceiling_only'], 2)}) |",
          "|---|---|---|---|"]
    for f in ex["families"]:
        L.append(f"| {nm(f)} | {fmt(ex['bootstrap'][f]['U'])} | {fmt(tp['U_excl'][f])} | {fmt(tp['U_only'][f], 2)} |")
    return L


# ------------------------------------------------------------------ report
def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}".replace(",", ".")
    return f"{x:.{nd}f}".replace(".", ",")


def write_report(summaries: dict, conf: dict, args, env: dict):
    done = [s for s in summaries.values() if "oof_U_ratio" in s]
    done.sort(key=lambda s: -s["oof_U"])
    L = ["# Faz 3 raporu: temel modeller", "",
         f"Üretim: `src/faz3_run.py`, {time.strftime('%Y-%m-%d %H:%M')}. Bütün sayılar CPSC2021 geliştirme katlarının "
         "(88 hasta) **kat dışı** tahminlerinden hesaplanmıştır. İç test seti ve dış veri tabanları bu fazda açılmamıştır.", "",
         f"Donanım: {env.get('gpu', '-')}; PyTorch {env.get('torch', '-')}; bf16 karma hassasiyet. "
         f"Arama ızgarası: aile başına {max((x.get('grid_size', 0) for x in summaries.values()), default=0)} yapılandırma "
         f"(planın izin verdiği üst sınır 12). "
         f"Adım ölçeği: {args.steps_scale}.", "",
         "## 1. Kat dışı sonuçlar (seçilen yapılandırma, 5 kat)", "",
         "| Model | Parametre | Eşik | Adım | Resmî skor U | Katlar arası std | U / tavan | Atak F1 | Atak duyarlılığı | Atak PÖD | Süre F1 | Kayıt sınıfı doğruluğu |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in done:
        d = s["detail"]
        L.append(f"| {s['name']} | {fmt(s.get('n_params'))} | {fmt(s['threshold'], 2)} | {fmt(s.get('stop_at'))} | "
                 f"{fmt(s['oof_U'], 4)} | {fmt(s['oof_U_fold_sd'], 3)} | {fmt(s['oof_U_ratio'])} | {fmt(d['episode']['f1'])} | "
                 f"{fmt(d['episode']['se'])} | {fmt(d['episode']['ppv'])} | {fmt(d['duration']['f1'])} | {fmt(d['record_class']['accuracy'])} |")
    if done:
        L += ["", f"Tavan: aynı kayıtlarda kusursuz tahminin resmî skoru ({fmt(done[0]['oof_U_ceiling'], 4)}). "
                  f"Dondurulmuş son işlem kurallarıyla (3 sn boşluk doldurma, 3 sn en kısa atak, 0,1 sn ızgara) referans "
                  f"etiketlerin kendisi {fmt(done[0].get('oof_U_rule_ceiling'), 4)} alır; hiçbir model bunu geçemez. "
                  "Atak eşleşmesi: IoU >= 0,5. PÖD: pozitif öngörü değeri.", "",
              "## 2. Kat bazında resmî skor", "",
              "| Model | Kat 1 | Kat 2 | Kat 3 | Kat 4 | Kat 5 |", "|---|---|---|---|---|---|"]
        for s in done:
            L.append(f"| {s['name']} | " + " | ".join(fmt(s["oof_U_by_fold"].get(k, s["oof_U_by_fold"].get(str(k))), 4)
                                                      for k in DEV_PARTS) + " |")
        L += ["", "## 3. Atak süresine göre atak duyarlılığı", "",
              "| Model | < 30 sn | 30 sn - 5 dk | > 5 dk |", "|---|---|---|---|"]
        for s in done:
            e, n = s["detail"]["episode_se_by_length"], s["detail"]["episode_n_by_length"]
            L.append(f"| {s['name']} | " + " | ".join(f"{fmt(e[k])} (n={n[k]})" for k in ("lt30", "30to300", "gt300")) + " |")
    L += ["", "## 4. Arama sonuçları (kat 1 ve 2 doğrulama, kat dışı U)", ""]
    if any(x.get("grid_size", 0) > 4 for x in summaries.values()):
        L += ["Arama iki turda yapıldı. Birinci tur: yapılandırma 0-3 (mimari boyutları). İkinci tur: yapılandırma 4-11; "
              "birinci turun kat dışı sonuçları görüldükten sonra tasarlandı ve birinci turda seçilen mimariyi sabit "
              "tutup örnekleme (AF geçişlerinin payı, hasta dengeli örnekleme), düzenlileştirme (dropout, ağırlık azaltma, "
              "etiket yumuşatma, veri artırma) ve eğitim süresini değiştirir. Izgaranın tamamı `configs/faz3.json` "
              "dosyasındadır; birinci turun raporu `docs/faz_3_rapor_tur1.md` olarak saklanmıştır. Seçim her iki turda da "
              "yalnızca kat 1 ve 2'nin kat dışı resmî skoruna göre yapılır.", ""]
    for s in summaries.values():
        if "search" in s:
            L.append(f"- **{s['name']}**: " + "; ".join(
                f"yapılandırma {x['config_index']}: {fmt(x['pooled_U'], 4)}" + (" (seçildi)" if x["config_index"] == s["best_config_index"] else "")
                for x in s["search"]))
            L.append(f"  - seçilen: `{json.dumps(s['best_cfg'], ensure_ascii=False)}`")
    L += ["", "## 5. Hız ve bellek", "", "| Model | Adım/sn | Koşu başına eğitim süresi (sn) | Tepe GPU belleği (MB) |", "|---|---|---|---|"]
    for s in summaries.values():
        if s.get("it_per_s") or s.get("train_seconds_per_run"):
            L.append(f"| {s['name']} | {fmt(s.get('it_per_s'), 1)} | {fmt(s.get('train_seconds_per_run'), 0)} | {fmt(s.get('peak_mem_mb'))} |")
    fin = [s for s in summaries.values() if s.get("final_weights")]
    if fin:
        L += ["", "## 6. Son modeller", "", "88 geliştirme hastasının tamamıyla, üç tohumla eğitildi; ağırlıklar `checkpoints/faz3/` altında "
              "(git'e girmez). Eşikler ve adım sayıları `results/faz3/ozet.json` içinde."]
    exp = RESULTS / ("faz3_smoke" if args.smoke else "faz3") / "kesif.json"
    if exp.exists():
        L += explore_lines(json.loads(exp.read_text(encoding="utf-8")))
    evalp = DOCS / "faz_3_degerlendirme.md"
    L += ["", "## 8. Değerlendirme", ""]
    L += [evalp.read_text(encoding="utf-8").strip()] if evalp.exists() else ["_Sonuçlar incelendikten sonra `docs/faz_3_degerlendirme.md` dosyasına yazılacak._"]
    L.append("")
    (DOCS / "faz_3_rapor.md").write_text("\n".join(L), encoding="utf-8")


# ------------------------------------------------------------------ main


class Tee:
    """Mirror the console to a file, so that a run that stops silently can still be diagnosed."""

    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, text):
        self.stream.write(text)
        try:
            self.fh.write(text)
            self.fh.flush()
        except Exception:
            pass
        return len(text)

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return False


def start_console_log(path):
    import faulthandler
    fh = open(path, "a", encoding="utf-8", buffering=1)
    fh.write(f"\n##### {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(sys.argv)}\n")
    sys.stdout, sys.stderr = Tee(sys.stdout, fh), Tee(sys.stderr, fh)
    faulthandler.enable(file=fh)                     # hard crashes (access violation etc.) leave a trace
    return fh


def start_monitor(path: Path, every: int = 15, guard: bool = True, stop_file: Path | None = None):
    """Background log of GPU temperature, fan, power, memory and of free system memory, flushed to disk at every
    line, so that the last minutes before an unexpected shutdown can be read afterwards.

    guard: the same thread is a watchdog. When the GPU memory in use stays at 95.5 % of the card or more for two
    samples in a row (the state that preceded every freeze of this workstation: the driver spills into system
    memory), or when the file stop_file appears (default: DUR.txt in the project folder; it can be written from
    outside, for example by Claude), the process is ended at once with exit code 1, which the supervisor does not
    restart. Finished runs and the last progress file stay on disk."""
    import os
    import subprocess
    import threading
    stop_file = stop_file or (ROOT / "DUR.txt")
    if stop_file.exists():                               # a left-over request must not block a deliberate start
        try:
            stop_file.rename(stop_file.with_name(f"DUR_eski_{time.strftime('%Y%m%d_%H%M%S')}.txt"))
        except OSError:
            pass

    def smi(fields: str) -> str:
        return subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0].replace(" ", "")

    def ram() -> str:
        try:
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            g = 2.0**30
            return f"{m.ullAvailPhys / g:.1f},{m.ullTotalPhys / g:.1f},{m.ullAvailPageFile / g:.1f},{m.ullTotalPageFile / g:.1f}"
        except Exception:
            return ",,,"

    def stop(reason: str):
        msg = f"\n!!! {time.strftime('%Y-%m-%d %H:%M:%S')}  KORUMA: {reason} Süreç durduruldu; biten koşular ve son ara kayıt duruyor."
        try:
            print(msg, flush=True)
            with open(path.parent / "DURDURULDU.txt", "a", encoding="utf-8") as fh:
                fh.write(msg.strip() + "\n")
        except Exception:
            pass
        os._exit(1)

    def loop():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.exists()
            try:
                total = float(smi("memory.total"))
            except Exception:
                total = 0.0
            hot = 0
            with open(path, "a", encoding="utf-8") as fh:
                if new:
                    fh.write("zaman,gpu_sicaklik_C,fan_yuzde,guc_W,gpu_bellek_MB,gpu_kullanim_yuzde,ram_bos_GB,ram_toplam_GB,"
                             "sanal_bos_GB,sanal_toplam_GB\n")
                while True:
                    try:
                        g = smi("temperature.gpu,fan.speed,power.draw,memory.used,utilization.gpu")
                    except Exception:
                        g = ",,,,"
                    fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{g},{ram()}\n")
                    fh.flush()
                    try:
                        os.fsync(fh.fileno())
                    except OSError:
                        pass
                    if guard:
                        try:
                            used = float(g.split(",")[3])
                            hot = hot + 1 if total > 0 and used >= 0.955 * total else 0
                        except (ValueError, IndexError):
                            hot = 0
                        if hot >= 2:
                            stop(f"ekran kartı belleği iki ölçümdür sınırda ({used:.0f} / {total:.0f} MB).")
                        if stop_file.exists():
                            stop(f"durdurma dosyası bulundu ({stop_file.name}).")
                    time.sleep(every)
        except Exception:                                        # monitoring must never disturb the run
            return

    threading.Thread(target=loop, daemon=True).start()


def n_finished_runs() -> int:
    return sum(len(list((RESULTS / tag / "runs").glob("*.json"))) for tag in ("faz3", "faz3_smoke"))


def supervise(cmd: list[str], log_path: Path, max_restarts: int = 10, count=n_finished_runs) -> int:
    """Run the pipeline in a child process and start it again if the process dies (for example a native crash in
    the GPU libraries). Finished runs are kept on disk, so a restart continues where the child stopped; a run that
    was interrupted is trained again from its beginning with the same seed. Stops when the child ends normally
    (exit code 0 or 1), on Ctrl+C, after max_restarts, or when three crashes in a row finish no new run."""
    import os
    import subprocess
    env = dict(os.environ, FAZ3_CHILD="1")
    stalls = 0
    for attempt in range(max_restarts + 1):
        before = count()
        try:
            rc = subprocess.call(cmd, env=env)
        except KeyboardInterrupt:
            return 130
        if rc in (0, 1):
            return rc
        if rc in (130, 3221225786, -1073741510, -2):          # Ctrl+C in the child
            return 130
        stalls = stalls + 1 if count() == before else 0
        msg = (f"\n!!! {time.strftime('%Y-%m-%d %H:%M:%S')}  Süreç beklenmedik biçimde durdu (çıkış kodu {rc}). "
               f"Biten koşular korunuyor.")
        stop = stalls >= 3 or attempt == max_restarts
        msg += (" Aynı yerde art arda üç kez durdu ya da yeniden başlatma sınırı doldu; duruyor." if stop
                else f" Kaldığı yerden yeniden başlatılıyor ({attempt + 1}/{max_restarts}).")
        print(msg)
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(msg + "\n")
        except OSError:
            pass
        if stop:
            return rc
        time.sleep(5)
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="short end-to-end test on a small subset, with a time estimate")
    ap.add_argument("--families", nargs="+", help="only these model families")
    ap.add_argument("--stage", choices=["search", "cv", "final", "report", "all"], default="all")
    ap.add_argument("--max-configs", type=int, default=12, help="configurations per family in the search (plan limit: 12)")
    ap.add_argument("--steps-scale", type=float, default=1.0, help="multiply every family's training steps")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU (testing only)")
    ap.add_argument("--no-restart", action="store_true", help="do not restart automatically after a crash")
    args = ap.parse_args()
    import os
    if not args.no_restart and not os.environ.get("FAZ3_CHILD"):
        tag = "faz3_smoke" if args.smoke else "faz3"
        return supervise([sys.executable, str(Path(__file__).resolve())] + sys.argv[1:], RESULTS / tag / "konsol.log")
    if args.max_configs > 12:
        print("Plan, aile başına en çok 12 yapılandırmaya izin veriyor.")
        return 1

    import torch
    from af_data import DevData
    ensure_dirs()
    conf = json.loads(CONFIG.read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if device == "cpu" and not (args.cpu or args.smoke):
        print("CUDA kullanılamıyor. GPU olmadan tam çalıştırma çok uzun sürer; --cpu ile zorlayabilirsiniz.")
        return 1
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    env = {"torch": torch.__version__, "device": device,
           "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "CPU"}
    families = args.families or list(conf["families"])
    unknown = [f for f in families if f not in conf["families"]]
    if unknown:
        print("Bilinmeyen model ailesi:", unknown)
        return 1
    store = Store(args.smoke)
    start_console_log(store.out / "konsol.log")
    if args.smoke:
        args.steps_scale = min(args.steps_scale, conf.get("smoke_steps_scale", 0.01))

    t0 = time.time()
    print(f"Cihaz: {env['gpu']}   PyTorch {env['torch']}")
    print("Geliştirme verisi yükleniyor (iç test seti yüklenmez)...")
    data = DevData(DEV_PARTS, device, max_records_per_part=4 if args.smoke else None)
    hours = sum(r.duration_s for r in data.recs) / 3600
    print(f"  {len(data.recs)} kayıt, {len({r.patient for r in data.recs})} hasta, {hours:.1f} saat, "
          f"{data.nb_total} vuruş; yükleme {time.time() - t0:.0f} sn")
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"  GPU belleği: {free / 1024**3:.1f} GB boş / {total / 1024**3:.1f} GB")

    summ_path = store.out / "ozet.json"
    summaries = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.exists() else {}
    if args.stage != "report":
        for fam in families:
            tf = time.time()
            print(f"\n=== {fam}: {NAMES[fam]} ===")
            try:
                summaries[fam] = stage_family(fam, conf, data, store, args)
            except Exception as e:
                import traceback
                traceback.print_exc()
                summaries[fam] = {"family": fam, "name": NAMES[fam], "error": f"{type(e).__name__}: {e}"}
                print(f"   HATA: {fam} atlandı ({type(e).__name__}: {e})")
            summaries[fam]["wall_minutes"] = round((time.time() - tf) / 60, 1)
            write_json(summ_path, summaries)
            s = summaries[fam]
            if "error" not in s:
                log_experiment("faz3_smoke" if args.smoke else "faz3", "faz3_run.py",
                               {"family": fam, "cfg": s.get("best_cfg"), "stage": args.stage,
                                "max_configs": args.max_configs, "steps_scale": args.steps_scale},
                               time.time() - tf,
                               {"oof_U": s.get("oof_U"), "oof_U_ratio": s.get("oof_U_ratio"), "threshold": s.get("threshold"),
                                "episode_f1": (s.get("detail") or {}).get("episode", {}).get("f1")})
        if not args.smoke and args.stage in ("all", "final", "cv"):
            u = stage_union(conf, data, store, summaries)
            if u:
                summaries["wenkang_union"] = u
                write_json(summ_path, summaries)

    errors = [f for f, s in summaries.items() if "error" in s]
    if not args.smoke and args.stage in ("all", "final", "cv") and OOF_U:
        try:
            explore(data, store.out)
        except Exception as e:                           # descriptive extras must never cost the main results
            import traceback
            traceback.print_exc()
            print(f"   UYARI: keşifsel çözümleme yazılamadı ({type(e).__name__}: {e})")
    if args.smoke:
        print("\n" + "=" * 70)
        print(" DUMAN TESTİ")
        print("=" * 70)
        full_val_h = 80.0                               # one validation fold of the real data, approximately
        smoke_val_h = sum(r.duration_s for r in data.recs if r.part == 1) / 3600
        total_s = 0.0
        for fam in families:
            s = summaries.get(fam, {})
            if "error" in s:
                print(f" {fam:<12} HATA: {s['error']}")
                continue
            f = conf["families"][fam]
            n_runs = args.max_configs * len(conf["search_val_parts"]) + 3 + len(conf["final_seeds"])
            n_runs = min(n_runs, len(f["grid"]) * len(conf["search_val_parts"]) + 3 + len(conf["final_seeds"]))
            if s.get("it_per_s"):
                per_run = f["steps"] / s["it_per_s"] + 3 * s.get("eval_seconds", 0) * full_val_h / max(smoke_val_h, 1e-6)
            else:                                        # tabular: scale with the amount of data
                per_run = (s.get("train_seconds") or 0) * 320 / max(hours, 1e-6)
            total_s += n_runs * per_run
            print(f" {fam:<12} tamam   {str(s.get('it_per_s') or '-'):>7} adım/sn   parametre {str(s.get('n_params') or '-'):>9}   "
                  f"tahmini tam süre {n_runs * per_run / 60:6.0f} dk ({n_runs} koşu)")
        print("-" * 70)
        print(f" Tahmini toplam süre (tam çalıştırma): {total_s / 3600:.1f} saat  (kaba tahmin; küçük alt kümeden ölçüldü)")
        print(" SONUÇ:", "DUMAN TESTİ GEÇTİ" if not errors else f"HATA VAR: {', '.join(errors)}")
        return 0 if not errors else 1

    write_report(summaries, conf, args, env)
    print("\n" + "=" * 70)
    print(" FAZ 3 ÖZETİ (kat dışı resmî skor)")
    print("=" * 70)
    for s in sorted((s for s in summaries.values() if "oof_U" in s), key=lambda s: -s["oof_U"]):
        ratio = f"{s['oof_U_ratio']:.3f}" if "oof_U_ratio" in s else "-"
        f1 = f"{s['detail']['episode']['f1']:.3f}" if "detail" in s else "-"
        print(f" {s['family']:<14} U = {s['oof_U']:.4f}   U/tavan = {ratio}   atak F1 = {f1}")
    if errors:
        print(" Hata veren aileler:", ", ".join(errors))
    print(f" Toplam süre: {(time.time() - t0) / 3600:.2f} saat")
    print(" Rapor: docs\\faz_3_rapor.md    Özet: results\\faz3\\ozet.json")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
