"""Phase 5, part 1: predictions of every final model on the internal test set and the external databases.

    python src/faz5_run.py --smoke      # short end-to-end run on a few recordings, with a time estimate
    python src/faz5_run.py              # small RR-LSTM references -> predictions of all models on all databases

Nothing is tuned here. Every model keeps the threshold and the stopping step that were frozen from its out-of-fold
scores (Phases 3, 4A, 4B); post-processing is the common frozen rule. Labels are not read by this script.

Stages:
  small  three small RR-LSTM models with the estimated energy of the spiking networks (plan 14.5; exploratory):
         5-fold CV on the development folds for threshold and stopping step, then one final model each;
  infer  for every model and seed: probability traces on the internal test set (CPSC2021 part 0), SHDB-AF, LTAFDB,
         AFDB and NSRDB (first channel). Stored per group of recordings under data/preds/<tag>/<database>/:
         the mean trace of the seeds (uint8), the episodes of the mean trace and of every seed at the frozen
         threshold, run time, peak memory and, for spiking networks, operation counts.
Scoring, statistics and the report are done by src/faz5_analiz.py from these files. Finished groups are skipped on a
restart; the process restarts itself after a crash; the GPU-memory watchdog is active.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faz3_run as f3  # noqa: E402
from af_eval import postprocess  # noqa: E402
from common import RESULTS, ROOT, SEED, SHORT, ensure_dirs, log_experiment, write_json  # noqa: E402

TAG = "faz5"
SMALL = {"rr_lstm_h8": 8, "rr_lstm_h16": 16, "rr_lstm_h32": 32}     # hidden units; one bidirectional layer
ECG_FREE = ("rr_xgb", "rr_logreg", "rr_lstm")                       # Phase 3 families that need beats only


def fname(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


# ------------------------------------------------------------------ the models and their frozen settings
def model_specs(tags: dict, smoke: bool) -> list[dict]:
    specs = []

    def load(tag):
        p = RESULTS / tag / "ozet.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    for k, s in load(tags["faz3"]).items():
        if not s.get("final_weights"):
            continue                                        # the union is derived from its members at scoring time
        specs.append(dict(name=k, src="faz3", family=k, cfg=s["best_cfg"], thr=s["threshold"], weights=s["final_weights"],
                          need_signal=k not in ECG_FREE, group="baseline"))
    f4 = load(tags["faz4v2"])
    for k, s in f4.items():
        w = s.get("final_weights") or (f4["mamba"]["final_weights"] if s.get("eval_only") else None)
        if not w:
            continue
        specs.append(dict(name=k, src="faz4", family=k, cfg=s["cfg"], thr=s["threshold"], weights=w,
                          need_signal="ecg" in s["cfg"]["model"].get("inputs", "ecg"),
                          group="mamba" if k == "mamba" else "mamba_abl"))
    for k, s in load(tags["faz4b"]).items():
        if not s.get("final_weights"):
            continue
        specs.append(dict(name=k, src="faz4b", family=k, cfg=s["cfg"], thr=s["threshold"], weights=s["final_weights"],
                          need_signal=s["cfg"]["input"] != "rr", group="snn" if k == "snn" else "snn_abl"))
    sm = RESULTS / (TAG + ("_smoke" if smoke else "")) / "kucuk_lstm.json"
    if sm.exists():
        for k, s in json.loads(sm.read_text(encoding="utf-8")).items():
            specs.append(dict(name=k, src="faz3", family="rr_lstm", cfg=s["cfg"], thr=s["threshold"],
                              weights=s["final_weights"], need_signal=False, group="small"))
    for sp in specs:
        sp["weights"] = [ROOT / w for w in sp["weights"]]
        if smoke:
            sp["weights"] = sp["weights"][:2]
    return specs


# ------------------------------------------------------------------ inference of one model on one group
def snn_rr_infer(model, data, ids, cfg):
    """Per-beat spiking network on long recordings: padded batches, currents built piece by piece."""
    import torch
    from af_data import beat_probs_to_grid
    dev = data.device
    model.eval()
    model.count, model._c = True, None
    out = {}
    recs = [data.recs[i] for i in ids]
    tot_s, tot_b = float(sum(r.duration_s for r in recs)), float(sum(r.nb for r in recs))
    for r in recs:
        if r.nb == 0:
            out[r.key] = np.zeros(r.n10, dtype=np.float32)
    order = sorted((r for r in recs if r.nb > 0), key=lambda r: r.nb)
    bs = int(cfg.get("infer_batch", 64))
    with torch.no_grad():
        for a in range(0, len(order), bs):
            grp = order[a:a + bs]
            lens = torch.tensor([r.nb for r in grp], device=dev)
            pos = torch.arange(int(lens.max()), device=dev)[None, :].minimum(lens[:, None] - 1)
            g = torch.tensor([r.boff for r in grp], device=dev)[:, None] + pos
            p = torch.sigmoid(model.forward_long(data.rr_features(g), lens)).cpu().numpy()
            for row, r in enumerate(grp):
                out[r.key] = beat_probs_to_grid(data.beats_s[r.idx], p[row, : r.nb], r.n10)
    st = model.pop_stats()
    model.count = False
    if st is not None:
        st["seconds"] = tot_s * (st["beats"] / max(tot_b, 1.0))
    return out, st


def lstm_long(rnn, x, piece: int = 8192):
    """Output of a (stacked, bidirectional) nn.LSTM in evaluation mode for one long sequence x [1, T, C], computed
    layer by layer and in pieces with the state carried over. The result equals rnn(x)[0]; cuDNN refuses a single
    call on very long sequences (seen on SHDB-AF: a 24-hour recording has about 100,000 beats)."""
    import torch
    D = 2 if rnn.bidirectional else 1
    h = x.float()
    with torch.autocast(device_type=x.device.type, enabled=False):
        for layer in range(rnn.num_layers):
            outs = []
            for d in range(D):
                sfx = f"_l{layer}" + ("_reverse" if d else "")
                cell = torch.nn.LSTM(h.shape[-1], rnn.hidden_size, 1, batch_first=True).to(x.device)
                cell.load_state_dict({f"{n}_l0": getattr(rnn, n + sfx).detach() for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")})
                cell.eval()
                seq = h.flip(1) if d else h
                st, ys = None, []
                for a in range(0, seq.shape[1], piece):
                    y, st = cell(seq[:, a:a + piece].contiguous(), st)
                    ys.append(y)
                y = torch.cat(ys, dim=1)
                outs.append(y.flip(1) if d else y)
            h = torch.cat(outs, dim=-1)
    return h


def rr_lstm_infer(model, data, ids, piece: int = 8192):
    """The Phase 3 per-beat branch for RR-LSTM models (whole recording in one pass), safe for long recordings."""
    import torch
    from af_data import beat_probs_to_grid
    model.eval()
    out = {}
    with torch.no_grad():
        for i in ids:
            r = data.recs[i]
            if r.nb == 0:
                out[r.key] = np.zeros(r.n10, dtype=np.float32)
                continue
            f = data.rr_features(r.boff + torch.arange(r.nb, device=data.device))[None]
            if r.nb <= piece:
                pb = torch.sigmoid(model(f).float())[0]
            else:
                pb = torch.sigmoid(model.head(lstm_long(model.rnn.rnn, model.inp(f.float()), piece)).squeeze(-1).float())[0]
            out[r.key] = beat_probs_to_grid(data.beats_s[r.idx], pb.cpu().numpy(), r.n10)
    return out


def run_model(sp: dict, wpath: Path, data, ids):
    """Probability traces {key: float32 [n10]} of one model (one seed) and optional operation counts."""
    import torch
    dev = data.device
    if len(ids) == 0:
        return {}, None
    if sp["src"] == "faz3":
        from af_data import beat_probs_to_grid
        from af_models import KIND, build
        from af_train import infer
        kind = KIND[sp["family"]]
        if kind == "tab":
            from af_rr import predict_tabular, rr_feature_matrix
            with open(wpath, "rb") as f:
                m = pickle.load(f)["model"]
            return {data.recs[i].key: beat_probs_to_grid(data.beats_s[i], predict_tabular(m, rr_feature_matrix(data.beats_s[i])),
                                                         data.recs[i].n10) for i in ids}, None
        model = build(sp["family"], sp["cfg"].get("model", {})).to(dev)
        model.load_state_dict(torch.load(wpath, map_location=dev, weights_only=False)["state_dict"])
        if kind == "rr":
            return rr_lstm_infer(model, data, ids), None
        return infer(kind, model, data, ids, sp["cfg"]), None
    if sp["src"] == "faz4":
        import faz4_train as f4t
        model = f4t.build(sp["cfg"]).to(dev)
        model.load_state_dict(torch.load(wpath, map_location=dev, weights_only=False)["state_dict"])
        if "rr" in model.inputs:
            data.build_rr10()
        return f4t.infer(model, data, ids, sp["cfg"]), None
    import faz4b_train as f4bt
    model = f4bt.build(sp["cfg"]).to(dev)
    model.load_state_dict(torch.load(wpath, map_location=dev, weights_only=False)["state_dict"])
    if sp["cfg"]["input"] == "rr":
        return snn_rr_infer(model, data, ids, sp["cfg"])
    return f4bt.infer(model, data, ids, sp["cfg"])


def stage_infer(specs, args, store, log=print) -> list[str]:
    import torch
    import af_snn as S
    from faz5_data import ALL_SETS, EvalData, chunks, meta_of
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    errors = []
    t_all = time.time()
    for ds in ALL_SETS:
        if args.datasets and SHORT[ds] not in args.datasets:
            continue
        meta = meta_of(ds)
        if len(meta) == 0:
            log(f"   {SHORT[ds]}: kayıt yok, atlandı")
            continue
        if args.smoke:
            meta = meta.sort_values("duration_s").head(3).sort_values("record").reset_index(drop=True)
        groups = chunks(meta, args.max_samples)
        out_dir = store.preds / fname(ds)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / "kayitlar.json", {"dataset": ds, "groups": [[meta.key[i] for i in g] for g in groups]})
        log(f"\n=== {SHORT[ds]}: {len(meta)} kayıt, {meta.duration_s.sum() / 3600:.1f} saat, {len(groups)} grup ===")
        for gi, rows in enumerate(groups):
            todo = [sp for sp in specs if not (out_dir / f"{fname(sp['name'])}__g{gi}.npz").exists()
                    and (not args.models or sp["name"] in args.models)]
            if not todo:
                continue
            t0 = time.time()
            data = EvalData(ds, meta.iloc[rows], device)
            hours = sum(r.duration_s for r in data.recs) / 3600
            log(f"   grup {gi + 1}/{len(groups)}: {len(rows)} kayıt, {hours:.1f} saat (yükleme {time.time() - t0:.0f} sn)")
            for sp in todo:
                ids = data.ids(sp["need_signal"])
                try:
                    if device == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                    ts = time.time()
                    mean, eps, stats = None, {}, None
                    for si, w in enumerate(sp["weights"]):
                        probs, st = run_model(sp, w, data, ids)
                        stats = S.add_stats(stats, st)
                        for k, p in probs.items():
                            eps[f"e{si}__{k}"] = postprocess(p.astype(np.float32), sp["thr"]).astype(np.int32)
                        if mean is None:
                            mean = {k: p.astype(np.float32).copy() for k, p in probs.items()}
                        else:
                            for k, p in probs.items():
                                mean[k] += p
                    arrays = dict(eps)
                    for k, p in (mean or {}).items():
                        p = p / len(sp["weights"])
                        arrays[f"em__{k}"] = postprocess(p, sp["thr"]).astype(np.int32)
                        arrays[f"p__{k}"] = np.clip(np.rint(p * 255), 0, 255).astype(np.uint8)
                    sec = time.time() - ts
                    info = {"model": sp["name"], "dataset": ds, "group": gi, "n_seeds": len(sp["weights"]), "threshold": sp["thr"],
                            "keys": [data.recs[i].key for i in ids], "hours": float(sum(data.recs[i].duration_s for i in ids) / 3600),
                            "seconds": round(sec, 2), "snn": stats,
                            "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 1024**2) if device == "cuda" else None}
                    write_json(out_dir / f"{fname(sp['name'])}__g{gi}.json", info)
                    np.savez_compressed(out_dir / f"{fname(sp['name'])}__g{gi}.npz", **arrays)     # written last: marks "done"
                    log(f"      {sp['name']:<16} {len(sp['weights'])} tohum  {sec:6.1f} sn  "
                        f"({info['hours'] * len(sp['weights']) / max(sec, 1e-9):.1f} saat EKG / sn)")
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    log(f"      HATA: {sp['name']} / {SHORT[ds]} grup {gi} atlandı ({type(e).__name__}: {e})")
                    errors.append(f"{sp['name']}/{SHORT[ds]}/g{gi}")
            del data
            if device == "cuda":
                torch.cuda.empty_cache()
    log(f"\n   çıkarım süresi: {(time.time() - t_all) / 3600:.2f} saat")
    return errors


# ------------------------------------------------------------------ small RR-LSTM references (development folds only)
def stage_small(args, store, log=print) -> dict:
    import torch
    import faz4_run as f4
    from af_data import DevData
    from af_snn import lstm_macs_per_beat
    out_path = store.out / "kucuk_lstm.json"
    summ = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    base = json.loads((RESULTS / args.tags["faz3"] / "ozet.json").read_text(encoding="utf-8"))["rr_lstm"]
    conf3 = json.loads((ROOT / "configs" / "faz3.json").read_text(encoding="utf-8"))
    fam_cfg = {"steps": conf3["families"]["rr_lstm"]["steps"]}
    scale = conf3.get("smoke_steps_scale", 0.01) if args.smoke else 1.0
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    data = None
    for name, h in SMALL.items():
        cfg = f3.merge(base["best_cfg"], {"model": {"hidden": h, "layers": 1, "drop": 0.0}})
        if name in summ and summ[name].get("cfg") == cfg and all((ROOT / w).exists() for w in summ[name]["final_weights"]):
            continue
        if data is None:
            data = DevData(f3.DEV_PARTS, device, max_records_per_part=4 if args.smoke else None)
        log(f"\n=== {name}: RR-LSTM, {h} birim, tek katman (keşifsel enerji karşılaştırması) ===")
        ids = []
        for vp in f3.DEV_PARTS:
            rid = f"{name}__val{vp}"
            f3.run_one("rr_lstm", fam_cfg, cfg, data, vp, SEED + 300 + vp, store, rid, conf3["eval_fracs"], scale, log=log)
            ids.append(rid)
        s = f4.summarise(name, f"RR-LSTM, {h} birim, tek katman", cfg, ids, data, store)
        w = store.weights / f"{name}__seed1.pt"
        f3.run_one("rr_lstm", fam_cfg, cfg, data, None, SEED + 7919, store, f"{name}__final__seed1", conf3["eval_fracs"],
                   scale, weights=w, stop_at=s["stop_at"], log=log)
        s["final_weights"] = [str(w.relative_to(ROOT)).replace("\\", "/")]
        s["mac_per_beat"] = lstm_macs_per_beat(h, 1)
        summ[name] = s
        write_json(out_path, summ)
        log(f"   {name}: kat dışı U = {s['oof_U']:.4f}, atak F1 = {s['detail']['episode']['f1']:.3f}, eşik {s['threshold']:.2f}, "
            f"adım {s['stop_at']}, {s['mac_per_beat']:.0f} MAC / vuruş")
        log_experiment(TAG, "faz5_run.py", {"family": name, "cfg": cfg}, 0.0,
                       {"oof_U": s["oof_U"], "threshold": s["threshold"], "episode_f1": s["detail"]["episode"]["f1"]})
    if data is not None:
        del data
        if device == "cuda":
            torch.cuda.empty_cache()
    return summ


# ------------------------------------------------------------------ main
def n_done() -> int:
    return sum(len(list((ROOT / "data" / "preds" / t).glob("*/*.npz"))) + len(list((RESULTS / t / "runs").glob("*.json")))
               for t in (TAG, TAG + "_smoke"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="three short recordings per database, two seeds, short training")
    ap.add_argument("--stage", choices=["small", "infer", "all"], default="all")
    ap.add_argument("--models", nargs="+", help="only these models")
    ap.add_argument("--datasets", nargs="+", help="only these databases (CPSC2021 SHDB-AF LTAFDB AFDB NSRDB)")
    ap.add_argument("--max-samples", type=int, default=400_000_000, help="samples (100 Hz) per group of recordings")
    ap.add_argument("--tags", default="faz3,faz4v2,faz4b", help="result tags of Phases 3, 4A and 4B (testing only)")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU (testing only)")
    ap.add_argument("--no-restart", action="store_true")
    args = ap.parse_args()
    t3, t4, t4b = args.tags.split(",")
    args.tags = {"faz3": t3, "faz4v2": t4, "faz4b": t4b}
    tag = TAG + ("_smoke" if args.smoke else "")
    if not args.no_restart and not os.environ.get("FAZ3_CHILD"):
        return f3.supervise([sys.executable, str(Path(__file__).resolve())] + sys.argv[1:], RESULTS / tag / "konsol.log",
                            count=n_done)
    import torch
    ensure_dirs()
    if not torch.cuda.is_available() and not args.cpu:
        print("CUDA kullanılamıyor. GPU olmadan çalıştırma çok uzun sürer; --cpu yalnızca sınama içindir.")
        return 1
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")
    store = f3.Store(args.smoke, TAG)
    f3.start_console_log(store.out / "konsol.log")
    f3.start_monitor(store.out / "izleme.csv")
    t0 = time.time()
    print(f"Cihaz: {torch.cuda.get_device_name(0) if torch.cuda.is_available() and not args.cpu else 'CPU'}   PyTorch {torch.__version__}")
    if args.stage in ("small", "all"):
        stage_small(args, store)
    errors = []
    if args.stage in ("infer", "all"):
        specs = model_specs(args.tags, args.smoke)
        print(f"\nModeller ({len(specs)}): " + ", ".join(f"{s['name']} x{len(s['weights'])}" for s in specs))
        missing = [str(w) for s in specs for w in s["weights"] if not w.exists()]
        if missing:
            print("Eksik ağırlık dosyaları:\n  " + "\n  ".join(missing))
            return 1
        write_json(store.out / "modeller.json", [dict(s, weights=[str(w.relative_to(ROOT)).replace("\\", "/") for w in s["weights"]])
                                                 for s in specs])
        errors = stage_infer(specs, args, store)
    print("\n" + "=" * 70 + f"\n FAZ 5 ÇIKARIM {'(DUMAN TESTİ) ' if args.smoke else ''}BİTTİ\n" + "=" * 70)
    if args.smoke and args.stage in ("infer", "all"):
        # time estimate from the measured throughput of every model on the smoke recordings
        from faz5_data import ALL_SETS, meta_of
        full_h = sum(meta_of(ds).duration_s.sum() for ds in ALL_SETS) / 3600
        tot = 0.0
        for sp in model_specs(args.tags, False):
            hs = ss = 0.0
            for f in store.preds.glob(f"*/{fname(sp['name'])}__g*.json"):
                j = json.loads(f.read_text(encoding="utf-8"))
                hs, ss = hs + j["hours"] * j["n_seeds"], ss + j["seconds"]
            if hs > 0:
                tot += full_h * len(sp["weights"]) * ss / hs
        print(f" toplam veri: {full_h:.0f} saat EKG; tahmini tam çıkarım süresi: {tot / 3600:.1f} saat (kaba tahmin; kısa kayıtlardan)")
    if errors:
        print(" Hata verenler:", ", ".join(errors))
    print(f" Süre: {(time.time() - t0) / 3600:.2f} saat   Tahminler: data\\preds\\{tag}\\")
    print(" SONUÇ:", ("DUMAN TESTİ GEÇTİ" if args.smoke else "TAMAM") if not errors else "HATA VAR")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
