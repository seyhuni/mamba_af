"""Phase 4A: the proposed Mamba model and its ablations on the CPSC2021 development folds.

    python src/faz4_run.py --smoke      # self-test + short end-to-end run on a small subset, with a time estimate
    python src/faz4_run.py              # search -> 5-fold CV -> final models -> ablations -> report

Flow (frozen analysis plan, sections 7, 10, 11):
  1. primary model (raw ECG, unidirectional, state carried over the whole recording): at most 12 configurations on
     validation folds 1 and 2; the best one is run on all five folds; threshold and stopping step from the pooled
     out-of-fold official score; final models on all 88 development patients with three seeds;
  2. ablations: the selected configuration with exactly one change (context length, input, direction, depth);
     five folds and one final model each; no further tuning;
  3. report: docs/faz_4a_rapor.md.
The internal test set and the external databases are not opened. Finished runs are skipped on a restart; a run that
was interrupted continues from its last progress file; the process restarts itself after a crash.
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
import cpsc2021_score as cs  # noqa: E402
import faz3_run as f3  # noqa: E402
from af_eval import THRESHOLDS  # noqa: E402
from common import DOCS, RESULTS, ROOT, SEED, ensure_dirs, log_experiment, write_json  # noqa: E402

CONFIG = ROOT / "configs" / "faz4.json"
TAG = "faz4"                  # results/<TAG>, checkpoints/<TAG>; set from the configuration file
REPORT = "faz_4a"             # docs/<REPORT>_rapor.md and docs/<REPORT>_degerlendirme.md
DEV_PARTS = (1, 2, 3, 4, 5)
BASELINES = ("rr_lstm", "crnn", "unet", "transformer")           # shown next to the Mamba models in the report
NAMES = {"mamba": "Mamba, ham EKG, tam bağlam (birincil)",
         "mamba_ctx30s": "Mamba, 30 sn bağlam", "mamba_ctx5min": "Mamba, 5 dk bağlam",
         "mamba_ctx30min": "Mamba, 30 dk bağlam (birincil modelin ağırlıkları, durum sıfırlanır)",
         "mamba_rr": "Mamba, RR girdisi", "mamba_ecgrr": "Mamba, EKG + RR girdisi", "mamba_bidir": "Mamba, çift yönlü"}
f3.NAMES.update(NAMES)


def variant_name(v: dict, cfg: dict | None = None) -> str:
    if "layers_alt" in v and cfg is not None:
        return f"Mamba, {cfg['model']['layers']} blok"
    return NAMES.get(v["name"], v["name"])


def run_steps(conf, cfg, scale) -> int:
    return max(8, int(round(conf["steps"] * scale * float(cfg.get("steps_mult", 1.0)))))


def run_one(family, cfg, data, val_part, seed, steps, store, run_id, eval_fracs, weights=None, stop_at=None, log=print):
    from faz4_train import train_run
    if store.done(run_id) and (weights is None or weights.exists()):
        old = store.load(run_id)
        stale = old.get("cfg") != cfg or old.get("steps") != steps or (
            stop_at is not None and old.get("stopped_at") != min(stop_at, steps))
        if not stale:
            return old
        log(f"   [{run_id}] yapılandırma değişti, yeniden eğitiliyor")
    else:
        log(f"   [{run_id}]")
    prog = store.weights / "tmp" / f"{run_id}.pt"
    ckw = store.weights / "cv" / run_id if val_part is not None else None
    train_parts = [p for p in DEV_PARTS if p != val_part]
    res = train_run(family, cfg, data, train_parts, val_part, seed, steps, eval_fracs, weights, stop_at, prog, ckw, log)
    res["cfg"], res["run_id"] = cfg, run_id
    store.save(run_id, res)
    prog.unlink(missing_ok=True)
    return store.load(run_id)


def summarise(family, name, cfg, ids, data, store) -> dict:
    """Pooled out-of-fold results of the five validation runs `ids` (same fields as the Phase 3 summaries)."""
    from af_train import detail_metrics
    pl = f3.pooled(store, ids)
    c, j = pl["ckpt"], pl["thr_idx"]
    thr = float(THRESHOLDS[j])
    r0 = store.load(ids[0])
    per_fold = {int(f): float(pl["U"][pl["fold"] == f, c, j].mean()) for f in DEV_PARTS if (pl["fold"] == f).any()}
    det = detail_metrics(data, f3.oof_probs(store, ids, c), thr)
    ceil = float(np.mean([cs.score_record(data.ref(k), cs.perfect_endpoints(data.ref(k)))["u"] for k in pl["keys"]]))
    f3.OOF_U[family] = (list(pl["keys"]), np.asarray(pl["U"][:, c, j], dtype=np.float64))
    return dict(family=family, name=name, cfg=cfg, cv_run_ids=ids, threshold=thr, steps_total=r0["steps"],
                stop_at=int(pl["steps"][c]), n_params=r0.get("n_params"), oof_U=pl["best_U"], oof_U_ceiling=ceil,
                oof_U_ratio=pl["best_U"] / ceil, oof_U_rule_ceiling=f3.rule_ceiling(data, pl["keys"]),
                oof_U_by_fold=per_fold, oof_U_fold_sd=float(np.std(list(per_fold.values()))),
                n_oof_records=len(pl["keys"]), detail=det, it_per_s=r0.get("it_per_s"), peak_mem_mb=r0.get("peak_mem_mb"),
                train_seconds_per_run=r0.get("train_seconds"), batch=r0.get("batch"), accum=r0.get("accum"),
                train_loss_last=[store.load(i).get("train_loss_last") for i in ids],
                not_learned=[i for i in ids if store.load(i).get("not_learned")])


def stage_main(conf, data, store, args, parts, log=print) -> dict:
    grid = list(enumerate(conf["grid"]))[: args.max_configs]
    if args.smoke:
        grid = [grid[0]] + ([grid[-1]] if len(grid) > 1 else [])
    search_parts = [p for p in conf["search_val_parts"] if p in parts][: (1 if args.smoke else None)]
    search = []
    for ci, over in grid:
        cfg = f3.merge(conf["base"], over)
        ids = []
        for vp in search_parts:
            rid = f"mamba__c{ci}__val{vp}"
            run_one("mamba", cfg, data, vp, SEED + 1000 * ci + vp, run_steps(conf, cfg, args.steps_scale), store, rid,
                    conf["eval_fracs"], log=log)
            ids.append(rid)
        pl = f3.pooled(store, ids)
        search.append({"config_index": ci, "override": over, "cfg": cfg, "pooled_U": pl["best_U"]})
        log(f"   mamba yapılandırma {ci}: kat dışı U = {pl['best_U']:.4f}   {json.dumps(over, ensure_ascii=False)}")
    best = max(search, key=lambda s: s["pooled_U"])
    ci, cfg = best["config_index"], best["cfg"]
    ids = []
    for vp in parts:
        rid = f"mamba__c{ci}__val{vp}"
        run_one("mamba", cfg, data, vp, SEED + 1000 * ci + vp, run_steps(conf, cfg, args.steps_scale), store, rid,
                conf["eval_fracs"], log=log)
        ids.append(rid)
    s = summarise("mamba", NAMES["mamba"], cfg, ids, data, store)
    s.update(grid_size=len(grid), search=search, best_config_index=ci)
    log(f"   mamba: {len(parts)} kat kat dışı U = {s['oof_U']:.4f} (tavan {s['oof_U_ceiling']:.4f}), "
        f"eşik {s['threshold']:.2f}, adım {s['stop_at']}")
    finals = []
    for sd in conf["final_seeds"]:
        w = store.weights / f"mamba__seed{sd}.pt"
        run_one("mamba", cfg, data, None, SEED + 7919 * sd, run_steps(conf, cfg, args.steps_scale), store,
                f"mamba__final__seed{sd}", conf["eval_fracs"], weights=w, stop_at=s["stop_at"], log=log)
        finals.append(str(w.relative_to(ROOT)).replace("\\", "/"))
    s["final_weights"] = finals
    return s


def variant_cfg(v: dict, best_cfg: dict) -> dict | None:
    over = dict(v.get("over", {}))
    if "layers_alt" in v:
        alts = [n for n in (2, 4, 6) if n != best_cfg["model"]["layers"]]
        if v["layers_alt"] >= len(alts):
            return None
        over = f3.merge(over, {"model": {"layers": alts[v["layers_alt"]]}})
    cfg = f3.merge(best_cfg, over)
    if cfg["crop_s"] != best_cfg["crop_s"]:
        cfg.pop("batch", None)                                    # batch follows from signal_s / crop_s
    return cfg


def stage_variant(v, main, conf, data, store, args, parts, log=print) -> dict | None:
    """One ablation: the selected configuration with one change; five folds and one final model."""
    import torch
    from faz4_train import build, infer_window
    from af_train import evaluate
    name = v["name"]
    cfg = variant_cfg(v, main["cfg"])
    if cfg is None:
        return None
    ids = []
    if v.get("eval_only"):                                       # same weights as the primary model, other inference
        for src in main["cv_run_ids"]:
            rid = src.replace("mamba__", f"{name}__", 1)
            r = store.load(src)
            if not (store.done(rid) and store.load(rid).get("source_cfg") == r["cfg"] and store.load(rid).get("cfg") == cfg):
                log(f"   [{rid}] (ağırlıklar: {src})")
                res = {"family": name, "kind": "mamba", "n_params": r.get("n_params"), "steps": r["steps"], "seed": r["seed"],
                       "val_part": r["val_part"], "checkpoints": {}, "probs": {}, "eval_U": {}, "cfg": cfg,
                       "source_cfg": r["cfg"], "source_run": src, "run_id": rid}
                model = build(cfg).to(data.device)
                for step in sorted(r["checkpoints"], key=int):
                    w = torch.load(store.weights / "cv" / f"{src}__step{step}.pt", map_location=data.device, weights_only=False)
                    model.load_state_dict(w["state_dict"])
                    te = time.time()
                    probs = infer_window(model, data, data.rec_ids([r["val_part"]]), cfg, float(cfg["infer_window_s"]))
                    ev = evaluate(data, probs)
                    mu = ev["U"].mean(0)
                    j = int(mu.argmax())
                    res["checkpoints"][step] = {"train_loss": r["checkpoints"][step].get("train_loss"), "U_by_thr": mu.tolist(),
                                                "best_thr": float(THRESHOLDS[j]), "best_U": float(mu[j]),
                                                "eval_seconds": round(time.time() - te, 1)}
                    res["probs"][step], res["eval_U"][step] = probs, ev
                store.save(rid, res)
            ids.append(rid)
    else:
        for vp in parts:
            rid = f"{name}__val{vp}"
            run_one(name, cfg, data, vp, SEED + 500 + vp, run_steps(conf, cfg, args.steps_scale), store, rid,
                    conf["eval_fracs"], log=log)
            ids.append(rid)
    s = summarise(name, variant_name(v, cfg), cfg, ids, data, store)
    s["changed"] = v.get("over", {}) if "layers_alt" not in v else {"model": {"layers": cfg["model"]["layers"]}}
    s["eval_only"] = bool(v.get("eval_only"))
    f3.NAMES[name] = s["name"]
    log(f"   {name}: kat dışı U = {s['oof_U']:.4f}, eşik {s['threshold']:.2f}, adım {s['stop_at']}")
    if not v.get("eval_only"):
        finals = []
        for sd in conf["variant_final_seeds"]:
            w = store.weights / f"{name}__seed{sd}.pt"
            run_one(name, cfg, data, None, SEED + 7919 * sd, run_steps(conf, cfg, args.steps_scale), store,
                    f"{name}__final__seed{sd}", conf["eval_fracs"], weights=w, stop_at=s["stop_at"], log=log)
            finals.append(str(w.relative_to(ROOT)).replace("\\", "/"))
        s["final_weights"] = finals
    return s


# ------------------------------------------------------------------ self-test
def selftest(device) -> bool:
    """The chunked scan against the step-by-step loop, and streaming against a single pass, on this machine."""
    import torch
    import af_mamba as am
    torch.manual_seed(0)
    B, L, D, N = 2, 777, 16, 8
    x, dt = torch.randn(B, L, D, device=device), torch.rand(B, L, D, device=device) * 0.3
    A = -torch.rand(D, N, device=device) * 4
    Bm, Cm, h0 = torch.randn(B, L, N, device=device), torch.randn(B, L, N, device=device), torch.randn(B, D, N, device=device)
    y1, h1 = am.selective_scan(x, dt, A, Bm, Cm, h0)
    y2, h2 = am.selective_scan_naive(x, dt, A, Bm, Cm, h0)
    e1 = float((y1 - y2).abs().max() / y2.abs().max())
    m = am.MambaNet(width=32, layers=3, d_state=4, inputs="ecg+rr").to(device).eval()
    xx, rr = torch.randn(2, 1, 12000, device=device), torch.randn(2, 1200, 3, device=device)
    with torch.no_grad():
        tok = m.encode(xx, rr)
        full = m.run_blocks(tok)[0]
        outs, st = [], None
        for a in range(0, 1200, 400):
            o, st = m.run_blocks(tok[:, a:a + 400], st)
            outs.append(o)
        e2 = float((torch.cat(outs, 1) - full).abs().max())
        x2 = xx.clone()
        x2[:, :, 8000:] = 0
        e3 = float((m(x2, rr)[:, :700] - full[:, :700]).abs().max())
    ok = e1 < 1e-3 and e2 < 1e-3 and e3 < 1e-4
    print(f"  öz sınama: tarama farkı {e1:.1e}, akışlı çıkarım farkı {e2:.1e}, nedensellik farkı {e3:.1e}  ->  "
          f"{'GEÇTİ' if ok else 'KALDI'}")
    return ok


# ------------------------------------------------------------------ report
def load_baselines() -> dict:
    """Phase 3 summaries and per-record out-of-fold scores of the strongest baselines (for side-by-side tables)."""
    import pandas as pd
    out = {}
    p, c = RESULTS / "faz3" / "ozet.json", RESULTS / "faz3" / "oof_U_kayit.csv"
    if not (p.exists() and c.exists()):
        return out
    summ = json.loads(p.read_text(encoding="utf-8"))
    df = pd.read_csv(c)
    for b in BASELINES:
        if b in summ and b in df.columns:
            out[b] = summ[b]
            f3.OOF_U[b] = (list(df.key), df[b].to_numpy(dtype=np.float64))
    return out


def write_report(summ: dict, base: dict, conf: dict, args, env: dict, ex: dict | None):
    fmt = f3.fmt
    main = summ.get("mamba")
    rows = [s for s in summ.values() if "oof_U_ratio" in s]
    rows.sort(key=lambda s: -s["oof_U"])
    L = [f"# Faz 4A raporu: önerilen Mamba modeli ve ablasyonları{conf.get('title_suffix', '')}", "",
         f"Üretim: `src/faz4_run.py`, {time.strftime('%Y-%m-%d %H:%M')}. Bütün sayılar CPSC2021 geliştirme katlarının (88 hasta) "
         "**kat dışı** tahminlerinden hesaplanmıştır. İç test seti ve dış veri tabanları bu fazda açılmamıştır.", "",
         f"Donanım: {env.get('gpu', '-')}; PyTorch {env.get('torch', '-')}; bf16 karma hassasiyet (durum-uzay taraması float32). "
         f"Adım ölçeği: {args.steps_scale}." + (" **Sınama çalıştırması: kırpıntı boyu küçültüldü; sonuçlar geçerli değildir.**" if args.test_crop_s else ""), "",
         "Model: yerel CNN kodlayıcı (10 Hz öznitelik) + seçici durum-uzay (Mamba) blokları + adım başına AF olasılığı. "
         "Saf PyTorch uygulaması (`src/af_mamba.py`); tarama yaklaşıksız değil, kesin hesaplanır. Birincil model tek yönlüdür ve "
         "çıkarımda durumunu kayıt boyunca taşır. Ablasyonlar, seçilen yapılandırmada tek bir şeyi değiştirir ve ayrıca ayarlanmaz.", ""]
    if conf.get("report_note"):
        L += [conf["report_note"], ""]
    if main:
        L += ["## 1. Kat dışı sonuçlar", "",
              "| Model | Parametre | Eşik | Adım | Resmî skor U | Katlar arası std | U / tavan | Atak F1 | Atak duyarlılığı | Atak PÖD | Süre F1 | Kayıt sınıfı doğruluğu |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in rows + [dict(b, name=f3.NAMES.get(k, k) + " (Faz 3 temel modeli)") for k, b in base.items()]:
            d = s["detail"]
            L.append(f"| {s['name']} | {fmt(s.get('n_params'))} | {fmt(s['threshold'], 2)} | {fmt(s.get('stop_at'))} | "
                     f"{fmt(s['oof_U'], 4)} | {fmt(s['oof_U_fold_sd'], 3)} | {fmt(s['oof_U_ratio'])} | {fmt(d['episode']['f1'])} | "
                     f"{fmt(d['episode']['se'])} | {fmt(d['episode']['ppv'])} | {fmt(d['duration']['f1'])} | {fmt(d['record_class']['accuracy'])} |")
        L += ["", f"Tavan: kusursuz tahminin resmî skoru ({fmt(main['oof_U_ceiling'], 4)}); dondurulmuş son işlem kurallarıyla "
                  f"ulaşılabilecek en yüksek değer {fmt(main.get('oof_U_rule_ceiling'), 4)}. Atak eşleşmesi: IoU >= 0,5. "
                  "PÖD: pozitif öngörü değeri. Temel modellerin satırları Faz 3 raporundan alınmıştır.", "",
              "## 2. Kat bazında resmî skor", "", "| Model | Kat 1 | Kat 2 | Kat 3 | Kat 4 | Kat 5 |", "|---|---|---|---|---|---|"]
        for s in rows:
            L.append(f"| {s['name']} | " + " | ".join(fmt(s["oof_U_by_fold"].get(k, s["oof_U_by_fold"].get(str(k))), 4)
                                                      for k in DEV_PARTS) + " |")
        L += ["", "## 3. Atak süresine göre atak duyarlılığı", "", "| Model | < 30 sn | 30 sn - 5 dk | > 5 dk |", "|---|---|---|---|"]
        for s in rows + [dict(b, name=f3.NAMES.get(k, k) + " (Faz 3)") for k, b in base.items()]:
            e, n = s["detail"]["episode_se_by_length"], s["detail"]["episode_n_by_length"]
            L.append(f"| {s['name']} | " + " | ".join(f"{fmt(e[k])} (n={n[k]})" for k in ("lt30", "30to300", "gt300")) + " |")
        L += ["", f"## 4. Birincil modelin araması (kat 1 ve 2 doğrulama; {main['grid_size']} yapılandırma, plan sınırı 12)", "",
              "Izgara, hiçbir Mamba sonucu görülmeden önce yazıldı (`configs/faz4.json`). Temel yapılandırma: "
              f"`{json.dumps(conf['base'], ensure_ascii=False)}`", "", "| No | Temel yapılandırmadan fark | Kat dışı U (kat 1-2) |", "|---|---|---|"]
        for x in main["search"]:
            mark = " **(seçildi)**" if x["config_index"] == main["best_config_index"] else ""
            L.append(f"| {x['config_index']} | `{json.dumps(x['override'], ensure_ascii=False)}` | {fmt(x['pooled_U'], 4)}{mark} |")
        L += ["", "## 5. Ablasyonlar (seçilen yapılandırmada tek değişiklik)", "",
              "| Model | Değişen | Resmî skor U | Birincil modelle fark | Atak F1 | Birincil modelle fark |", "|---|---|---|---|---|---|"]
        for s in rows:
            if s["family"] == "mamba":
                continue
            L.append(f"| {s['name']} | `{json.dumps(s.get('changed', {}), ensure_ascii=False)}` | {fmt(s['oof_U'], 4)} | "
                     f"{fmt(s['oof_U'] - main['oof_U'])} | {fmt(s['detail']['episode']['f1'])} | "
                     f"{fmt(s['detail']['episode']['f1'] - main['detail']['episode']['f1'])} |")
        L += ["", "Farkların güven aralıkları bölüm 7.1'dedir (orada farklar en iyi modele göre verilir). CPSC2021 kayıtlarının çoğu "
                  "30 dakikadan kısa olduğu için \"30 dk bağlam\" ile \"tam bağlam\" bu veride neredeyse aynıdır; bağlam ablasyonunun "
                  "asıl okunacağı yer Faz 5'teki dış veri tabanlarıdır.", "",
              "## 6. Eğitim sağlığı, hız ve bellek", "",
              "Eğitim kaybı: son değerlendirme diliminin ortalaması, beş katın en düşük ve en yüksek değeri (şans düzeyi 0,693). "
              "Son dilimde eğitim kaybı 0,5'in üzerinde olan koşular \"öğrenmedi\" sayılır (plan 14.2).", "",
              "| Model | Yığın / parça | Eğitim kaybı (katlar) | Öğrenmeyen koşu | Adım/sn | Koşu başına eğitim süresi (sn) | Tepe GPU belleği (MB) |",
              "|---|---|---|---|---|---|---|"]
        for s in rows:
            tl = [x for x in (s.get("train_loss_last") or []) if x is not None]
            if s.get("it_per_s") or tl:
                L.append(f"| {s['name']} | {s.get('batch')} / {s.get('accum')} | "
                         + (f"{fmt(min(tl))} - {fmt(max(tl))}" if tl else "-") + f" | {len(s.get('not_learned') or [])} | "
                         f"{fmt(s.get('it_per_s'), 1)} | {fmt(s.get('train_seconds_per_run'), 0)} | {fmt(s.get('peak_mem_mb'))} |")
    if ex:
        L += f3.explore_lines(ex, sec=7, csv=f"results/{TAG}/oof_U_kayit.csv")
    evalp = DOCS / f"{REPORT}_degerlendirme.md"
    L += ["", "## 8. Değerlendirme", ""]
    L += [evalp.read_text(encoding="utf-8").strip()] if evalp.exists() else [f"_Sonuçlar incelendikten sonra `docs/{REPORT}_degerlendirme.md` dosyasına yazılacak._"]
    L.append("")
    (DOCS / f"{REPORT}_rapor.md").write_text("\n".join(L), encoding="utf-8")


# ------------------------------------------------------------------ main
def n_runs() -> int:
    return sum(len(list((RESULTS / t / "runs").glob("*.json"))) + len(list((ROOT / "checkpoints" / t / "tmp").glob("*.pt")))
               for t in (TAG, TAG + "_smoke"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIG), help="configuration file (default: configs/faz4.json)")
    ap.add_argument("--smoke", action="store_true", help="self-test and a short end-to-end run on a small subset")
    ap.add_argument("--pilot", action="store_true", help="one full-length run (configuration 0, validation fold 1) with "
                                                         "its training loss, speed and a time estimate; then stop")
    ap.add_argument("--stage", choices=["main", "all", "report"], default="all", help="main: primary model only")
    ap.add_argument("--variants", nargs="+", help="only these ablations")
    ap.add_argument("--max-configs", type=int, default=12)
    ap.add_argument("--steps-scale", type=float, default=1.0)
    ap.add_argument("--cpu", action="store_true", help="run on the CPU (testing only)")
    ap.add_argument("--test-crop-s", type=float, default=0, help="testing only: shrink the training crop (results invalid)")
    ap.add_argument("--no-restart", action="store_true")
    args = ap.parse_args()
    if args.max_configs > 12:
        print("Plan, aile başına en çok 12 yapılandırmaya izin veriyor.")
        return 1
    global TAG, REPORT
    cpath = Path(args.config)
    conf = json.loads((cpath if cpath.is_absolute() else ROOT / cpath).read_text(encoding="utf-8"))
    TAG, REPORT = conf.get("tag", TAG), conf.get("report", REPORT)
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
    torch.backends.cudnn.benchmark = False              # inference pieces have many different lengths
    torch.set_float32_matmul_precision("high")
    env = {"torch": torch.__version__, "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "CPU"}
    store = f3.Store(args.smoke, TAG)
    f3.start_console_log(store.out / "konsol.log")
    f3.start_monitor(store.out / "izleme.csv")
    if args.smoke:
        args.steps_scale = min(args.steps_scale, conf.get("smoke_steps_scale", 0.01))
    if args.test_crop_s:
        conf["base"]["crop_s"] = args.test_crop_s
        conf["base"]["signal_s"] = 4 * args.test_crop_s
        for v in conf["variants"]:
            for k in ("crop_s", "infer_window_s"):
                if k in v.get("over", {}):
                    v["over"][k] = min(v["over"][k], args.test_crop_s / (1 if v.get("eval_only") else 2))

    t0 = time.time()
    print(f"Cihaz: {env['gpu']}   PyTorch {env['torch']}")
    if args.smoke and not selftest(torch.device(device)):
        return 1
    print("Geliştirme verisi yükleniyor (iç test seti yüklenmez)...")
    data = DevData(DEV_PARTS, device, max_records_per_part=4 if args.smoke else None)
    data.build_rr10()
    print(f"  {len(data.recs)} kayıt, {len({r.patient for r in data.recs})} hasta, "
          f"{sum(r.duration_s for r in data.recs) / 3600:.1f} saat; yükleme {time.time() - t0:.0f} sn")
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"  GPU belleği: {free / 1024**3:.1f} GB boş / {total / 1024**3:.1f} GB")

    summ_path = store.out / "ozet.json"
    summ = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.exists() else {}
    base = {} if args.smoke else load_baselines()
    errors = []
    if args.pilot:
        cfg = f3.merge(conf["base"], conf["grid"][0])
        steps = run_steps(conf, cfg, args.steps_scale)
        print(f"\n=== ön deneme: yapılandırma 0, doğrulama katı 1, {steps} adım ===")
        r = run_one("mamba", cfg, data, 1, SEED + 1, steps, store, "mamba__c0__val1", conf["eval_fracs"])
        n_var = sum(1 for v in conf["variants"] if not v.get("eval_only"))
        runs = min(args.max_configs, len(conf["grid"])) * len(conf["search_val_parts"]) + 3 + len(conf["final_seeds"]) \
            + n_var * (5 + len(conf["variant_final_seeds"]))
        tl = [c["train_loss"] for _, c in sorted(r["checkpoints"].items(), key=lambda kv: int(kv[0]))]
        print("\n" + "=" * 70 + "\n ÖN DENEME (Faz 4A, düzeltilmiş eğitim)\n" + "=" * 70)
        print(" kayıp günlüğü (adım: ortalama kayıp, adım/sn):")
        for st, lo, sp in r.get("loss_log", []):
            print(f"   {st:>5}: {lo:.4f}   {sp:.2f}" + ("   <- kısa kırpıntı aşamasının sonu" if st == r.get("warm_steps") else ""))
        for st, c in sorted(r["checkpoints"].items(), key=lambda kv: int(kv[0])):
            print(f" değerlendirme adım {st}: eğitim kaybı {c['train_loss']:.4f}, doğrulama U {c['best_U']:.4f} "
                  f"(eşik {c['best_thr']:.2f}), çıkarım {c['eval_seconds']} sn")
        print(f" koşu süresi {r['total_seconds'] / 60:.1f} dk (eğitim {r['train_seconds'] / 60:.1f} dk), ortalama {r['it_per_s']} adım/sn, "
              f"tepe bellek {r.get('peak_mem_mb', '-')} MB, yığın bölme {r.get('accum')}")
        print(f" tahmini tam süre: {runs} koşu x {r['total_seconds'] / 60:.1f} dk = {runs * r['total_seconds'] / 3600:.1f} saat (kaba tahmin; "
              "çift yönlü ve 6 bloklu koşular daha uzun sürer)")
        print(f" son dilimde eğitim kaybı: {tl[-1]:.4f}  ->  " + ("ÖĞRENMEDİ (0,5'in üzerinde)" if r.get("not_learned") else "öğrenme var"))
        print(" Bu çıktıyı sohbete gönderin; tam çalıştırmayı değerlendirmeden sonra başlatın.")
        return 0
    if args.stage != "report":
        print(f"\n=== mamba: {NAMES['mamba']} ===")
        tf = time.time()
        summ["mamba"] = stage_main(conf, data, store, args, DEV_PARTS)
        summ["mamba"]["wall_minutes"] = round((time.time() - tf) / 60, 1)
        write_json(summ_path, summ)
        log_experiment(tag, "faz4_run.py", {"family": "mamba", "cfg": summ["mamba"]["cfg"], "steps_scale": args.steps_scale},
                       time.time() - tf, {"oof_U": summ["mamba"]["oof_U"], "threshold": summ["mamba"]["threshold"],
                                          "episode_f1": summ["mamba"]["detail"]["episode"]["f1"]})
        if args.stage == "all":
            for v in conf["variants"]:
                if args.variants and v["name"] not in args.variants:
                    continue
                print(f"\n=== {v['name']} ===")
                tf = time.time()
                try:
                    s = stage_variant(v, summ["mamba"], conf, data, store, args, DEV_PARTS)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f"   HATA: {v['name']} atlandı ({type(e).__name__}: {e})")
                    errors.append(v["name"])
                    continue
                if s is None:
                    summ.pop(v["name"], None)
                    continue
                s["wall_minutes"] = round((time.time() - tf) / 60, 1)
                summ[v["name"]] = s
                write_json(summ_path, summ)
                log_experiment(tag, "faz4_run.py", {"family": v["name"], "cfg": s["cfg"], "steps_scale": args.steps_scale},
                               time.time() - tf, {"oof_U": s["oof_U"], "threshold": s["threshold"],
                                                  "episode_f1": s["detail"]["episode"]["f1"]})
    ex = None
    try:
        if args.stage != "report" and f3.OOF_U:
            ex = f3.explore(data, store.out)
        elif (store.out / "kesif.json").exists():
            ex = json.loads((store.out / "kesif.json").read_text(encoding="utf-8"))
    except Exception as e:
        print(f"   UYARI: keşifsel çözümleme yazılamadı ({type(e).__name__}: {e})")

    if args.smoke:
        m = summ["mamba"]
        r0 = store.load(m["cv_run_ids"][0])
        n_var = sum(1 for v in conf["variants"] if not v.get("eval_only"))
        runs = min(args.max_configs, len(conf["grid"])) * len(conf["search_val_parts"]) + 3 + len(conf["final_seeds"]) \
            + n_var * (5 + len(conf["variant_final_seeds"]))
        per = conf["steps"] / max(r0.get("it_per_s") or 1e-9, 1e-9)
        print("\n" + "=" * 70 + "\n DUMAN TESTİ (Faz 4A)\n" + "=" * 70)
        print(f" birincil model: {r0.get('it_per_s')} adım/sn, tepe bellek {r0.get('peak_mem_mb', '-')} MB, "
              f"yığın {r0.get('batch')} / {r0.get('accum')} parça, parametre {r0.get('n_params')}")
        print(f" tahmini tam süre: {runs} koşu x ~{per / 60:.1f} dk eğitim = {runs * per / 3600:.1f} saat "
              f"(doğrulama çıkarımları hariç; kaba tahmin)")
        print(" SONUÇ:", "DUMAN TESTİ GEÇTİ" if not errors else f"HATA VAR: {', '.join(errors)}")
        return 0 if not errors else 1

    write_report(summ, base, conf, args, env, ex)
    print("\n" + "=" * 70 + "\n FAZ 4A ÖZETİ (kat dışı resmî skor)\n" + "=" * 70)
    for s in sorted((s for s in summ.values() if "oof_U" in s), key=lambda s: -s["oof_U"]):
        print(f" {s['family']:<16} U = {s['oof_U']:.4f}   U/tavan = {s['oof_U_ratio']:.3f}   atak F1 = {s['detail']['episode']['f1']:.3f}")
    for k, b in base.items():
        print(f" {k:<16} U = {b['oof_U']:.4f}   U/tavan = {b['oof_U_ratio']:.3f}   atak F1 = {b['detail']['episode']['f1']:.3f}   (Faz 3)")
    if errors:
        print(" Hata veren ablasyonlar:", ", ".join(errors))
    print(f" Toplam süre: {(time.time() - t0) / 3600:.2f} saat")
    print(f" Rapor: docs\\{REPORT}_rapor.md    Özet: results\\{TAG}\\ozet.json")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
