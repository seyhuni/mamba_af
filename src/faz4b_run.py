"""Phase 4B: the spiking neural network and its ablations on the CPSC2021 development folds.

    python src/faz4b_run.py --smoke     # self-test + short end-to-end run on a small subset, with a time estimate
    python src/faz4b_run.py             # search -> 5-fold CV -> final models -> ablations -> report

Flow (frozen analysis plan, sections 7, 10, 11 and 14.4):
  1. primary model (RR intervals, one LIF time step per beat): at most 12 configurations on validation folds 1 and 2;
     the best one is run on all five folds; threshold and stopping step from the pooled out-of-fold official score;
     final models on all 88 development patients with three seeds;
  2. ablations: the selected configuration with exactly one change (time steps per beat, firing threshold,
     direction, firing-rate penalty, distillation from the Phase 4A Mamba model, delta-coded ECG input); five folds and one final model
     each; no further tuning;
  3. sparsity and estimated energy from operation counts on the validation folds; report: docs/faz_4b_rapor.md.
Runs that share a configuration (folds, seeds) are trained together as independent stacked networks.
The first full run is a gate: if its training loss stays above 0.5 the pipeline stops before the rest is run.
The internal test set and the external databases are not opened. Finished runs are skipped on a restart; the
process restarts itself after a crash; the GPU-memory watchdog of Phase 4A is active.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faz3_run as f3  # noqa: E402
import faz4_run as f4  # noqa: E402
from common import DOCS, RESULTS, ROOT, SEED, ensure_dirs, log_experiment, write_json  # noqa: E402

CONFIG = ROOT / "configs" / "faz4b.json"
TAG = "faz4b"
REPORT = "faz_4b"
DEV_PARTS = f4.DEV_PARTS
BASELINES = ("rr_lstm", "crnn", "transformer")
NAMES = {"snn": "Spiking ağ, RR girdisi, vuruş başına 1 adım (birincil)",
         "snn_T2": "Spiking ağ, vuruş başına 2 adım", "snn_T4": "Spiking ağ, vuruş başına 4 adım",
         "snn_th05": "Spiking ağ, eşik 0,5", "snn_th2": "Spiking ağ, eşik 2,0",
         "snn_uni": "Spiking ağ, tek yönlü", "snn_reg0": "Spiking ağ, ateşleme cezası yok",
         "snn_reg05": "Spiking ağ, ateşleme cezası 0,5", "snn_distill": "Spiking ağ, Mamba'dan damıtma",
         "snn_ecg": "Spiking ağ, delta kodlu EKG girdisi (10 Hz)", "mamba": "Mamba, ham EKG (Faz 4A birincil)"}
f3.NAMES.update(NAMES)


def run_steps(conf, cfg, scale) -> int:
    return max(8, int(round(conf["steps"] * scale * float(cfg.get("steps_mult", 1.0)))))


def is_done(store, job, cfg, steps, stop_at) -> bool:
    rid, w = job["run_id"], job.get("save_weights")
    if not (store.done(rid) and (w is None or w.exists())):
        return False
    old = store.load(rid)
    return not (old.get("cfg") != cfg or old.get("steps") != steps or (
        stop_at is not None and old.get("stopped_at") != min(stop_at, steps)))


def run_group(family, cfg, data, jobs, steps, store, eval_fracs, stop_at=None, log=print) -> list[dict]:
    """Runs of one configuration (jobs: run_id, val_part, seed, optional save_weights). Finished runs are reused;
    the others are trained together as independent stacked networks, as many at a time as the memory budget allows."""
    todo = []
    for j in jobs:
        if is_done(store, j, cfg, steps, stop_at):
            continue
        if store.done(j["run_id"]):
            log(f"   [{j['run_id']}] yapılandırma değişti, yeniden eğitiliyor")
        todo.append(j)
    if todo:
        from faz4b_train import group_limit, train_group
        lim = group_limit(cfg, data.device)
        for a in range(0, len(todo), lim):
            part = todo[a:a + lim]
            log("   [" + ", ".join(j["run_id"] for j in part) + "]" + (f"  ({len(part)} ağ birlikte eğitiliyor)" if len(part) > 1 else "")
                + (f"  (bellek bütçesi: en çok {lim} ağ)" if lim < len(todo) else ""))
            for j in part:
                j["ckpt_weights"] = store.weights / "cv" / j["run_id"] if j["val_part"] is not None else None
            out = train_group(family, cfg, data, part, steps, eval_fracs, stop_at, store.preds, log)
            for j, r in zip(part, out):
                r["cfg"], r["run_id"] = cfg, j["run_id"]
                store.save(j["run_id"], r)
    return [store.load(j["run_id"]) for j in jobs]


def summarise(family, name, cfg, ids, data, store, conf) -> dict:
    """Phase 4A summary fields plus sparsity and estimated energy at the selected stopping step (five folds added)."""
    import af_snn as S
    s = f4.summarise(family, name, cfg, ids, data, store)
    st = None
    for rid in ids:
        st = S.add_stats(st, store.load(rid)["checkpoints"][str(s["stop_at"])].get("snn"))
    if st is not None:
        e = conf["energy"]
        s["ops"] = st
        s["energy"] = S.energy(st, e["e_mac_pj"], e["e_ac_pj"], e["e_mul_pj"])
    s["group_size"] = [store.load(i).get("group_size") for i in ids]
    return s


def gate(r: dict) -> bool:
    return not r.get("not_learned")


def stage_main(conf, data, store, args, parts, log=print) -> dict | None:
    import af_snn as S
    grid = list(enumerate(conf["grid"]))[: args.max_configs]
    if args.smoke:
        grid = [grid[0]] + ([grid[-1]] if len(grid) > 1 else [])
    search_parts = [p for p in conf["search_val_parts"] if p in parts][: (1 if args.smoke else None)]

    def cv_jobs(ci, vps):
        return [{"run_id": f"snn__c{ci}__val{vp}", "val_part": vp, "seed": SEED + 1000 * ci + vp} for vp in vps]

    search = []
    first = True
    for ci, over in grid:
        cfg = f3.merge(conf["base"], over)
        rs = run_group("snn", cfg, data, cv_jobs(ci, search_parts), run_steps(conf, cfg, args.steps_scale), store,
                       conf["eval_fracs"], log=log)
        ids = [r["run_id"] for r in rs]
        if first:
            first = False
            r = rs[0]
            log(f"   ilk koşu: son dilimde eğitim kaybı {r.get('train_loss_last'):.4f}, {r.get('it_per_s')} adım/sn, süre "
                f"{r.get('total_seconds', 0) / 60:.1f} dk ({r.get('group_size', 1)} ağ birlikte)" + ("" if args.smoke else
                f"; kaba toplam süre tahmini {estimate_hours(conf, args, r.get('total_seconds', 0)):.1f} saat"))
            if not args.smoke and not gate(r):
                log("   KAPI: ilk koşu öğrenmedi (son dilimde eğitim kaybı 0,5'in üzerinde). Çalıştırma durduruldu; "
                    "bu çıktıyı sohbete gönderin.")
                return None
        pl = f3.pooled(store, ids)
        st = None
        for rid in ids:                                           # sparsity of this configuration at its own best step
            st = S.add_stats(st, store.load(rid)["checkpoints"][str(pl["steps"][pl["ckpt"]])].get("snn"))
        en = S.energy(st, conf["energy"]["e_mac_pj"], conf["energy"]["e_ac_pj"], conf["energy"]["e_mul_pj"]) if st else {}
        search.append({"config_index": ci, "override": over, "cfg": cfg, "pooled_U": pl["best_U"],
                       "n_params": store.load(ids[0]).get("n_params"), "firing_rate": en.get("firing_rate"),
                       "nj_per_beat": en.get("nj_per_beat"),
                       "not_learned": [i for i in ids if store.load(i).get("not_learned")]})
        log(f"   snn yapılandırma {ci}: kat dışı U = {pl['best_U']:.4f}   {json.dumps(over, ensure_ascii=False)}")
    best = max(search, key=lambda x: x["pooled_U"])
    ci, cfg = best["config_index"], best["cfg"]
    steps = run_steps(conf, cfg, args.steps_scale)
    ids = [r["run_id"] for r in run_group("snn", cfg, data, cv_jobs(ci, parts), steps, store, conf["eval_fracs"], log=log)]
    s = summarise("snn", NAMES["snn"], cfg, ids, data, store, conf)
    s.update(grid_size=len(grid), search=search, best_config_index=ci)
    log(f"   snn: {len(parts)} kat kat dışı U = {s['oof_U']:.4f} (tavan {s['oof_U_ceiling']:.4f}), "
        f"eşik {s['threshold']:.2f}, adım {s['stop_at']}")
    s["final_weights"] = final_models("snn", cfg, conf["final_seeds"], steps, s["stop_at"], data, store, conf, log)
    return s


def final_models(name, cfg, seeds, steps, stop_at, data, store, conf, log) -> list[str]:
    jobs = [{"run_id": f"{name}__final__seed{sd}", "val_part": None, "seed": SEED + 7919 * sd,
             "save_weights": store.weights / f"{name}__seed{sd}.pt"} for sd in seeds]
    run_group(name, cfg, data, jobs, steps, store, conf["eval_fracs"], stop_at=stop_at, log=log)
    return [str(j["save_weights"].relative_to(ROOT)).replace("\\", "/") for j in jobs]


def variant_cfg(v: dict, best_cfg: dict, conf: dict) -> dict:
    cfg = f3.merge(best_cfg, v.get("over", {}))
    for k in v.get("drop_keys", []):
        cfg.pop(k, None)
    if cfg.get("distill"):
        cfg["distill"] = f3.merge(conf["teacher"], cfg["distill"])
    return cfg


def stage_variant(v, main, conf, data, store, args, parts, log=print) -> dict:
    """One ablation: the selected configuration with one change; five folds and one final model."""
    name = v["name"]
    cfg = variant_cfg(v, main["cfg"], conf)
    steps = run_steps(conf, cfg, args.steps_scale)
    jobs = [{"run_id": f"{name}__val{vp}", "val_part": vp, "seed": SEED + 500 + vp} for vp in parts]
    ids = [r["run_id"] for r in run_group(name, cfg, data, jobs, steps, store, conf["eval_fracs"], log=log)]
    s = summarise(name, NAMES.get(name, name), cfg, ids, data, store, conf)
    s["changed"] = v.get("over", {})
    if cfg.get("distill"):
        from faz4b_train import teacher_info
        ti = teacher_info(cfg["distill"])
        s["teacher"] = {k: ti[k] for k in ("tag", "ci", "stop_at", "oof_U")}
    log(f"   {name}: kat dışı U = {s['oof_U']:.4f}, eşik {s['threshold']:.2f}, adım {s['stop_at']}")
    s["final_weights"] = final_models(name, cfg, conf["variant_final_seeds"], steps, s["stop_at"], data, store, conf, log)
    return s


def variant_cost(v: dict) -> float:
    """Rough cost of one run of an ablation in units of a primary run (for the time estimate only)."""
    o = v.get("over", {})
    if o.get("input") == "ecg_delta":
        return 5.0
    return float(o.get("model", {}).get("sim_steps", 1)) * (0.6 if o.get("model", {}).get("bidir") is False else 1.0)


def n_groups(conf, args) -> float:
    """Number of training passes in units of a primary-model pass (runs of one configuration share a pass)."""
    return min(args.max_configs, len(conf["grid"])) + 2 + sum(2 * variant_cost(v) for v in conf["variants"])


def estimate_hours(conf, args, group_seconds: float) -> float:
    return n_groups(conf, args) * group_seconds / 3600.0


# ------------------------------------------------------------------ self-test
def selftest(device) -> bool:
    """Padded batches against single recordings, operation counts against a direct count, and gradient flow."""
    import torch
    import af_snn as S
    torch.manual_seed(0)
    f = torch.randn(4, 60, 3, device=device) * 0.2
    m = S.SpikingRR(hidden=16, layers=2, sim_steps=2).to(device).eval()
    lens = torch.tensor([60, 31, 5, 1], device=device)
    with torch.no_grad():
        full = m(f, lens)
        e1 = max(float((full[i, :n] - m(f[i:i + 1, :n])[0]).abs().max()) for i, n in enumerate(lens.tolist()))
        m.count = True
        m(f, lens)
        st = m.pop_stats()
        m.count = False
    H, n = 16, float(lens.sum())
    ac = st["spikes"][0] * 2 * H + st["spikes"][1] * (H + 1)
    ok2 = abs(st["ac"] - ac) < 1e-6 and abs(st["mac"] - n * 2 * 2 * 3 * H) < 1e-6 and st["beats"] == n
    m.train()
    loss = m(f).pow(2).mean()
    loss.backward()
    g = [float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None]
    ok3 = len(g) == len(list(m.parameters())) and all(np.isfinite(g)) and min(g) > 0
    x = torch.randn(2, 1, 3000, device=device)
    me = S.SpikingECG(hidden=16).to(device).eval()
    with torch.no_grad():
        ok4 = tuple(me(x).shape) == (2, 300)
        ev = S.delta_events(torch.tensor([[[0.0, 0.6, 0.6, -0.1, 0.0]]], device=device), 0.25)
    ok4 = ok4 and ev[0, 0].tolist() == [0.0, 2.0, 0.0, 0.0, 0.0] and ev[0, 1].tolist() == [0.0, 0.0, 0.0, 2.0, 0.0]
    ok = e1 < 1e-5 and ok2 and ok3 and ok4
    print(f"  öz sınama: dolgulu yığın farkı {e1:.1e}, işlem sayımı {'doğru' if ok2 else 'YANLIŞ'}, gradyan "
          f"{'akıyor' if ok3 else 'AKMIYOR'}, delta kodlama {'doğru' if ok4 else 'YANLIŞ'}  ->  {'GEÇTİ' if ok else 'KALDI'}")
    return ok


# ------------------------------------------------------------------ comparison models and paired bootstrap
def load_others() -> dict:
    """Out-of-fold summaries and per-record scores of the Phase 3 baselines and of the Phase 4A primary model."""
    import pandas as pd
    out = {}
    for tag, fams in (("faz3", BASELINES), ("faz4v2", ("mamba",))):
        p, c = RESULTS / tag / "ozet.json", RESULTS / tag / "oof_U_kayit.csv"
        if not (p.exists() and c.exists()):
            continue
        summ = json.loads(p.read_text(encoding="utf-8"))
        df = pd.read_csv(c)
        for b in fams:
            if b in summ and b in df.columns:
                out[b] = dict(summ[b], source=tag)
                f3.OOF_U[b] = (list(df.key), df[b].to_numpy(dtype=np.float64))
    return out


def paired_boot(out_dir: Path, pairs: list[tuple[str, str]], n_boot: int = 10000) -> dict:
    """Patient-level bootstrap of the difference in mean per-record official score, a minus b (exploratory)."""
    import pandas as pd
    df = pd.read_csv(out_dir / "oof_U_kayit.csv")
    g = df.groupby("patient")
    cnt = g.size().to_numpy().astype(np.float64)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(cnt), size=(n_boot, len(cnt)))
    den = cnt[idx].sum(1)
    res = {}
    for a, b in pairs:
        if a not in df.columns or b not in df.columns:
            continue
        d = g[a].sum().to_numpy() - g[b].sum().to_numpy()
        boot = d[idx].sum(1) / den
        res[f"{a}__vs__{b}"] = {"a": a, "b": b, "diff": float(df[a].mean() - df[b].mean()),
                                "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                "p": float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))}
    write_json(out_dir / "cift_bootstrap.json", res)
    return res


# ------------------------------------------------------------------ report
def write_report(summ: dict, others: dict, conf: dict, args, env: dict, ex: dict | None, pb: dict | None):
    import af_snn as S
    fmt = f3.fmt
    main = summ.get("snn")
    rows = [s for s in summ.values() if "oof_U_ratio" in s]
    rows.sort(key=lambda s: -s["oof_U"])
    oth = [dict(b, name=f3.NAMES.get(k, k) + (" (Faz 4A)" if b.get("source") != "faz3" else " (Faz 3)")) for k, b in others.items()]
    e = conf["energy"]
    pb = pb or {}

    def pline(a, b):
        x = pb.get(f"{a}__vs__{b}")
        if not x:
            return "- | -"
        p = "< 0,001" if x["p"] < 0.001 else fmt(x["p"])
        return f"{fmt(x['ci'][0])} ; {fmt(x['ci'][1])} | {p}"

    L = ["# Faz 4B raporu: spiking sinir ağı ve ablasyonları", "",
         f"Üretim: `src/faz4b_run.py`, {time.strftime('%Y-%m-%d %H:%M')}. Bütün sayılar CPSC2021 geliştirme katlarının (88 hasta) "
         "**kat dışı** tahminlerinden hesaplanmıştır. İç test seti ve dış veri tabanları bu fazda açılmamıştır.", "",
         f"Donanım: {env.get('gpu', '-')}; PyTorch {env.get('torch', '-')}; float32. Adım ölçeği: {args.steps_scale}.", "",
         "Model: sızıntılı tümleştir-ve-ateşle (LIF) nöron katmanları, yumuşak sıfırlama, vekil gradyanla eğitim "
         "(`src/af_snn.py`). Birincil modelde girdi vuruş başına üç RR özniteliğidir ve ilk katmana akım olarak verilir; "
         "sonraki katmanlar ve okuma katmanı yalnızca ateşlemelerle sürülür; her vuruş bir zaman adımıdır. Son işlem, eşik "
         "seçimi, katlar ve skor Faz 3 ile aynıdır. Ablasyonlar, seçilen yapılandırmada tek bir şeyi değiştirir ve ayrıca "
         "ayarlanmaz (plan 14.4).", ""]
    if main:
        L += ["## 1. Kat dışı sonuçlar", "",
              "| Model | Parametre | Eşik | Adım | Resmî skor U | Katlar arası std | U / tavan | Atak F1 | Atak duyarlılığı | Atak PÖD | Süre F1 | Kayıt sınıfı doğruluğu |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in rows + oth:
            d = s["detail"]
            L.append(f"| {s['name']} | {fmt(s.get('n_params'))} | {fmt(s['threshold'], 2)} | {fmt(s.get('stop_at'))} | "
                     f"{fmt(s['oof_U'], 4)} | {fmt(s['oof_U_fold_sd'], 3)} | {fmt(s['oof_U_ratio'])} | {fmt(d['episode']['f1'])} | "
                     f"{fmt(d['episode']['se'])} | {fmt(d['episode']['ppv'])} | {fmt(d['duration']['f1'])} | {fmt(d['record_class']['accuracy'])} |")
        L += ["", f"Tavan: kusursuz tahminin resmî skoru ({fmt(main['oof_U_ceiling'], 4)}); dondurulmuş son işlem kurallarıyla "
                  f"ulaşılabilecek en yüksek değer {fmt(main.get('oof_U_rule_ceiling'), 4)}. Atak eşleşmesi: IoU >= 0,5. "
                  "PÖD: pozitif öngörü değeri. Faz 3 ve Faz 4A satırları o fazların raporlarından alınmıştır.", "",
              "## 2. Kat bazında resmî skor", "", "| Model | Kat 1 | Kat 2 | Kat 3 | Kat 4 | Kat 5 |", "|---|---|---|---|---|---|"]
        for s in rows:
            L.append(f"| {s['name']} | " + " | ".join(fmt(s["oof_U_by_fold"].get(k, s["oof_U_by_fold"].get(str(k))), 4)
                                                      for k in DEV_PARTS) + " |")
        L += ["", "## 3. Atak süresine göre atak duyarlılığı", "", "| Model | < 30 sn | 30 sn - 5 dk | > 5 dk |", "|---|---|---|---|"]
        for s in rows + oth:
            d, n = s["detail"]["episode_se_by_length"], s["detail"]["episode_n_by_length"]
            L.append(f"| {s['name']} | " + " | ".join(f"{fmt(d[k])} (n={n[k]})" for k in ("lt30", "30to300", "gt300")) + " |")
        L += ["", f"## 4. Birincil modelin araması (kat 1 ve 2 doğrulama; {main['grid_size']} yapılandırma, plan sınırı 12)", "",
              "Izgara, hiçbir spiking ağ sonucu görülmeden önce yazıldı (`configs/faz4b.json`). Temel yapılandırma: "
              f"`{json.dumps(conf['base'], ensure_ascii=False)}`", "", "| No | Temel yapılandırmadan fark | Parametre | Kat dışı U (kat 1-2) | Ateşleme oranı | nJ / vuruş | Öğrenmeyen koşu |",
              "|---|---|---|---|---|---|---|"]
        for x in main["search"]:
            mark = " **(seçildi)**" if x["config_index"] == main["best_config_index"] else ""
            L.append(f"| {x['config_index']} | `{json.dumps(x['override'], ensure_ascii=False)}` | {fmt(x.get('n_params'))} | "
                     f"{fmt(x['pooled_U'], 4)}{mark} | {fmt(x.get('firing_rate'))} | {fmt(x.get('nj_per_beat'), 2)} | "
                     f"{len(x.get('not_learned') or [])} |")
        L += ["", "Ateşleme oranı ve enerji, her yapılandırmanın kendi en iyi adımında kat 1 ve 2'nin doğrulama kayıtlarından "
                  "hesaplanmıştır (doğruluk-enerji eğrisi için; seçim yalnızca U ile yapılır)."]
        cmp_ = conf.get("comparator", "rr_lstm")
        L += ["", f"## 5. Karşılaştırmalar ve ablasyonlar (hasta düzeyi bootstrap, {fmt(10000)} yineleme; keşifsel, p düzeltilmemiş)", "",
              f"### 5.1 En iyi sürekli modelle karşılaştırma ({f3.NAMES.get(cmp_, cmp_)})", "",
              "| Model | Resmî skor U | Sürekli modelle fark | Farkın %95 GA | p | Atak F1 | Sürekli modelle fark |", "|---|---|---|---|---|---|---|"]
        c = others.get(cmp_)
        for s in rows:
            L.append(f"| {s['name']} | {fmt(s['oof_U'], 4)} | " + (fmt(s["oof_U"] - c["oof_U"]) if c else "-") + f" | {pline(s['family'], cmp_)} | "
                     f"{fmt(s['detail']['episode']['f1'])} | " + (fmt(s["detail"]["episode"]["f1"] - c["detail"]["episode"]["f1"]) if c else "-") + " |")
        L += ["", "H3'ün doğrulayıcı sınaması (eşdeğerlik sınırı 0,05) Faz 5'te iç test ve dış veri üzerinde yapılır; bu tablo "
                  "geliştirme katlarındaki betimleyici karşılaştırmadır.", "",
              "### 5.2 Ablasyonlar (seçilen yapılandırmada tek değişiklik)", "",
              "| Model | Değişen | Resmî skor U | Birincil spiking ağla fark | Farkın %95 GA | p | Atak F1 | Fark |", "|---|---|---|---|---|---|---|---|"]
        for s in rows:
            if s["family"] == "snn":
                continue
            L.append(f"| {s['name']} | `{json.dumps(s.get('changed', {}), ensure_ascii=False)}` | {fmt(s['oof_U'], 4)} | "
                     f"{fmt(s['oof_U'] - main['oof_U'])} | {pline(s['family'], 'snn')} | {fmt(s['detail']['episode']['f1'])} | "
                     f"{fmt(s['detail']['episode']['f1'] - main['detail']['episode']['f1'])} |")
        t = next((s["teacher"] for s in rows if s.get("teacher")), None)
        if t:
            L += ["", f"Damıtma öğretmeni: Faz 4A birincil Mamba modeli (`{t['tag']}`, yapılandırma {t['ci']}, adım {t['stop_at']}; "
                      f"kat dışı U {fmt(t.get('oof_U'), 4)}). Her doğrulama katı için o kat olmadan eğitilmiş Mamba modeli kullanıldı. "
                      "Öğretmen, en iyi sürekli modelden zayıftır (plan 14.1'de sonuçlar görülmeden seçilmişti)."]
        # ---------------------------------------------------------- sparsity and energy
        L += ["", "## 6. Seyreklik, sinaptik işlemler ve tahmini enerji", "",
              f"Sayım, seçilen adımda beş katın doğrulama kayıtları üzerinde yapıldı. Sabitler: çarp-topla (MAC) "
              f"{fmt(e['e_mac_pj'], 1)} pJ, toplama (AC) {fmt(e['e_ac_pj'], 1)} pJ, çarpma {fmt(e['e_mul_pj'], 1)} pJ (32 bit kayan "
              f"nokta, 45 nm). Kaynak: {e['source']}. Sayılar şeklin ikincil aktarımlarından alınmıştır; şekil üzerinden gözle "
              "doğrulanması Faz 6'ya bırakılmıştır.", "",
              "Hesap: analog girdi alan ilk katman her adımda sinaps başına bir MAC; her ateşleme (ya da girdi olayı) gittiği "
              "sinaps başına bir AC. \"Sızıntı dahil\" sütunu, her nöron güncellemesine bir çarpma ekler (sızıntı çarpanı). "
              "Bellek erişimi, vuruş saptama ve ön işleme hiçbir modelde sayılmamıştır; RR girdili modellerin ikisi de aynı "
              "vuruş saptayıcıya dayanır. Bu, donanımda ölçülmüş enerji değil, işlem sayısına dayalı bir tahmindir.", "",
              "| Model | Ateşleme oranı (katmanlar) | MAC / vuruş | AC / vuruş | nJ / vuruş | nJ / vuruş (sızıntı dahil) | µJ / saat | Sürekli modele oran |",
              "|---|---|---|---|---|---|---|---|"]
        lstm = None
        mc = ((c or {}).get("cfg") or (c or {}).get("best_cfg") or {}).get("model")
        if mc:
            mac = S.lstm_macs_per_beat(int(mc.get("hidden", 64)), int(mc.get("layers", 2)))
            en = main.get("energy") or {}
            bph = en.get("beats", 0) / max(en.get("hours", 0), 1e-9) if en else None
            lstm = {"mac": mac, "nj": mac * e["e_mac_pj"] / 1000.0, "bph": bph}
        for s in rows:
            en = s.get("energy")
            if not en:
                continue
            ratio = f"1 / {fmt(lstm['nj'] / en['nj_per_beat'], 0)}" if lstm and en["nj_per_beat"] > 0 else "-"
            L.append(f"| {s['name']} | {fmt(en['firing_rate'])} (" + ", ".join(fmt(x) for x in en["firing_rate_by_layer"]) + ") | "
                     f"{fmt(en['mac_per_beat'], 0)} | {fmt(en['ac_per_beat'], 0)} | {fmt(en['nj_per_beat'], 2)} | "
                     f"{fmt(en['nj_per_beat_with_leak'], 2)} | {fmt(en['uj_per_hour'], 1)} | {ratio} |")
        if lstm:
            L.append(f"| {f3.NAMES.get(cmp_, cmp_)} (Faz 3; çözümsel sayım) | - | {fmt(lstm['mac'], 0)} | 0 | {fmt(lstm['nj'], 2)} | - | "
                     + (fmt(lstm["nj"] * lstm["bph"] / 1000.0, 1) if lstm["bph"] else "-") + " | 1 |")
        ev = [s for s in rows if (s.get("energy") or {}).get("input_events_per_second")]
        L += ["", "Ateşleme oranı: nöron güncellemesi başına ateşleme. Sürekli modelin MAC sayısı ağırlık boyutlarından "
                  "hesaplanmıştır (kapı çarpımları ve etkinleştirme işlevleri sayılmadı; bu, sürekli modelin lehinedir). "
                  "Delta kodlu EKG modelinde nöronlar saniyede 10 kez güncellenir; vuruş başına değerler, aynı kayıtların "
                  "ortalama vuruş hızıyla çevrilmiştir."
                  + (f" Delta kodlamanın ürettiği girdi olayı: saniyede {fmt(ev[0]['energy']['input_events_per_second'], 1)}." if ev else ""),
              "", "## 7. Eğitim sağlığı, hız ve bellek", "",
              "Eğitim kaybı: son değerlendirme diliminin ortalaması, beş katın en düşük ve en yüksek değeri (şans düzeyi 0,693). "
              "Son dilimde eğitim kaybı 0,5'in üzerinde olan koşular \"öğrenmedi\" sayılır.", "",
              "Aynı yapılandırmanın katları tek geçişte, birbirinden bağımsız ağlar olarak eğitilir (plan 14.4, madde 9); "
              "hız, süre ve bellek o geçişe aittir.", "",
              "| Model | Yığın | Birlikte eğitilen ağ | Eğitim kaybı (katlar) | Öğrenmeyen koşu | Adım/sn | Geçiş başına eğitim süresi (sn) | Tepe GPU belleği (MB) |",
              "|---|---|---|---|---|---|---|---|"]
        for s in rows:
            tl = [x for x in (s.get("train_loss_last") or []) if x is not None]
            gs = sorted({x for x in (s.get("group_size") or []) if x})
            L.append(f"| {s['name']} | {s.get('batch')} | {', '.join(str(x) for x in gs) or '-'} | " + (f"{fmt(min(tl))} - {fmt(max(tl))}" if tl else "-")
                     + f" | {len(s.get('not_learned') or [])} | {fmt(s.get('it_per_s'), 1)} | {fmt(s.get('train_seconds_per_run'), 0)} | "
                     f"{fmt(s.get('peak_mem_mb'))} |")
    if ex:
        L += f3.explore_lines(ex, sec=8, csv=f"results/{TAG}/oof_U_kayit.csv")
    evalp = DOCS / f"{REPORT}_degerlendirme.md"
    L += ["", "## 9. Değerlendirme", ""]
    L += [evalp.read_text(encoding="utf-8").strip()] if evalp.exists() else [f"_Sonuçlar incelendikten sonra `docs/{REPORT}_degerlendirme.md` dosyasına yazılacak._"]
    L.append("")
    (DOCS / f"{REPORT}_rapor.md").write_text("\n".join(L), encoding="utf-8")


# ------------------------------------------------------------------ main
def n_runs() -> int:
    return sum(len(list((RESULTS / t / "runs").glob("*.json"))) for t in (TAG, TAG + "_smoke"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIG), help="configuration file (default: configs/faz4b.json)")
    ap.add_argument("--smoke", action="store_true", help="self-test and a short end-to-end run on a small subset")
    ap.add_argument("--stage", choices=["main", "all", "report"], default="all", help="main: primary model only")
    ap.add_argument("--variants", nargs="+", help="only these ablations")
    ap.add_argument("--max-configs", type=int, default=12)
    ap.add_argument("--steps-scale", type=float, default=1.0)
    ap.add_argument("--cpu", action="store_true", help="run on the CPU (testing only)")
    ap.add_argument("--no-restart", action="store_true")
    args = ap.parse_args()
    if args.max_configs > 12:
        print("Plan, aile başına en çok 12 yapılandırmaya izin veriyor.")
        return 1
    global TAG, REPORT
    cpath = Path(args.config)
    conf = json.loads((cpath if cpath.is_absolute() else ROOT / cpath).read_text(encoding="utf-8"))
    TAG, REPORT = conf.get("tag", TAG), conf.get("report", REPORT)
    f4.TAG = TAG
    tag = TAG + ("_smoke" if args.smoke else "")
    if not args.no_restart and not os.environ.get("FAZ3_CHILD"):
        return f3.supervise([sys.executable, str(Path(__file__).resolve())] + sys.argv[1:], RESULTS / tag / "konsol.log",
                            count=n_runs)

    import torch
    from af_data import DevData
    ensure_dirs()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if device == "cpu" and not args.cpu:
        print("CUDA kullanılamıyor. GPU olmadan çalıştırma çok uzun sürer; --cpu yalnızca sınama içindir.")
        return 1
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")
    env = {"torch": torch.__version__, "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "CPU"}
    store = f3.Store(args.smoke, TAG)
    f3.start_console_log(store.out / "konsol.log")
    f3.start_monitor(store.out / "izleme.csv")
    if args.smoke:
        args.steps_scale = min(args.steps_scale, conf.get("smoke_steps_scale", 0.01))

    t0 = time.time()
    print(f"Cihaz: {env['gpu']}   PyTorch {env['torch']}")
    if args.smoke and not selftest(torch.device(device)):
        return 1
    print("Geliştirme verisi yükleniyor (iç test seti yüklenmez)...")
    data = DevData(DEV_PARTS, device, max_records_per_part=4 if args.smoke else None)
    print(f"  {len(data.recs)} kayıt, {len({r.patient for r in data.recs})} hasta, "
          f"{sum(r.duration_s for r in data.recs) / 3600:.1f} saat; yükleme {time.time() - t0:.0f} sn")
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"  GPU belleği: {free / 1024**3:.1f} GB boş / {total / 1024**3:.1f} GB")

    summ_path = store.out / "ozet.json"
    summ = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.exists() else {}
    others = {} if args.smoke else load_others()
    errors = []
    if args.stage != "report":
        print(f"\n=== snn: {NAMES['snn']} ===")
        tf = time.time()
        s = stage_main(conf, data, store, args, DEV_PARTS)
        if s is None:
            return 1
        summ["snn"] = s
        summ["snn"]["wall_minutes"] = round((time.time() - tf) / 60, 1)
        write_json(summ_path, summ)
        log_experiment(tag, "faz4b_run.py", {"family": "snn", "cfg": s["cfg"], "steps_scale": args.steps_scale},
                       time.time() - tf, {"oof_U": s["oof_U"], "threshold": s["threshold"],
                                          "episode_f1": s["detail"]["episode"]["f1"],
                                          "nj_per_beat": (s.get("energy") or {}).get("nj_per_beat")})
        if args.stage == "all":
            for v in conf["variants"]:
                if args.variants and v["name"] not in args.variants:
                    continue
                print(f"\n=== {v['name']}: {NAMES.get(v['name'], v['name'])} ===")
                tf = time.time()
                try:
                    s = stage_variant(v, summ["snn"], conf, data, store, args, DEV_PARTS)
                except Exception as ex_:
                    import traceback
                    traceback.print_exc()
                    print(f"   HATA: {v['name']} atlandı ({type(ex_).__name__}: {ex_})")
                    errors.append(v["name"])
                    summ.pop(v["name"], None)
                    continue
                s["wall_minutes"] = round((time.time() - tf) / 60, 1)
                summ[v["name"]] = s
                write_json(summ_path, summ)
                log_experiment(tag, "faz4b_run.py", {"family": v["name"], "cfg": s["cfg"], "steps_scale": args.steps_scale},
                               time.time() - tf, {"oof_U": s["oof_U"], "threshold": s["threshold"],
                                                  "episode_f1": s["detail"]["episode"]["f1"],
                                                  "nj_per_beat": (s.get("energy") or {}).get("nj_per_beat")})
    ex = pb = None
    try:
        if args.stage != "report" and f3.OOF_U:
            ex = f3.explore(data, store.out)
            cmp_ = conf.get("comparator", "rr_lstm")
            fams = [k for k in summ if "oof_U" in summ[k]]
            pb = paired_boot(store.out, [(k, cmp_) for k in fams] + [(k, "snn") for k in fams if k != "snn"])
        else:
            if (store.out / "kesif.json").exists():
                ex = json.loads((store.out / "kesif.json").read_text(encoding="utf-8"))
            if (store.out / "cift_bootstrap.json").exists():
                pb = json.loads((store.out / "cift_bootstrap.json").read_text(encoding="utf-8"))
    except Exception as ex_:
        print(f"   UYARI: keşifsel çözümleme yazılamadı ({type(ex_).__name__}: {ex_})")

    if args.smoke:
        m = summ["snn"]
        r0 = store.load(m["cv_run_ids"][0])
        per = conf["steps"] / max(r0.get("it_per_s") or 1e-9, 1e-9)
        units = n_groups(conf, args)
        print("\n" + "=" * 70 + "\n DUMAN TESTİ (Faz 4B)\n" + "=" * 70)
        print(f" birincil model: {r0.get('it_per_s')} adım/sn, tepe bellek {r0.get('peak_mem_mb', '-')} MB, parametre {r0.get('n_params')}")
        for k, s in summ.items():
            en = s.get("energy")
            if en:
                print(f" {k:<12} ateşleme oranı {en['firing_rate']:.3f}   AC/vuruş {en['ac_per_beat']:.0f}   nJ/vuruş {en['nj_per_beat']:.2f}")
        print(f" tahmini tam süre: ~{units:.0f} eğitim geçişi x ~{per / 60:.1f} dk = {units * per / 3600:.1f} saat "
              f"(aynı yapılandırmanın katları tek geçişte eğitilir; doğrulama çıkarımları hariç; kaba tahmin)")
        print(" SONUÇ:", "DUMAN TESTİ GEÇTİ" if not errors else f"HATA VAR: {', '.join(errors)}")
        return 0 if not errors else 1

    write_report(summ, others, conf, args, env, ex, pb)
    print("\n" + "=" * 70 + "\n FAZ 4B ÖZETİ (kat dışı resmî skor)\n" + "=" * 70)
    for s in sorted((s for s in summ.values() if "oof_U" in s), key=lambda s: -s["oof_U"]):
        en = s.get("energy") or {}
        print(f" {s['family']:<14} U = {s['oof_U']:.4f}   atak F1 = {s['detail']['episode']['f1']:.3f}   "
              f"ateşleme {en.get('firing_rate', float('nan')):.3f}   nJ/vuruş {en.get('nj_per_beat', float('nan')):.2f}")
    for k, b in others.items():
        print(f" {k:<14} U = {b['oof_U']:.4f}   atak F1 = {b['detail']['episode']['f1']:.3f}   ({'Faz 3' if b.get('source') == 'faz3' else 'Faz 4A'})")
    if errors:
        print(" Hata veren ablasyonlar:", ", ".join(errors))
    print(f" Toplam süre: {(time.time() - t0) / 3600:.2f} saat")
    print(f" Rapor: docs\\{REPORT}_rapor.md    Özet: results\\{TAG}\\ozet.json")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
