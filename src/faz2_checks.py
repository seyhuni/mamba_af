"""Faz 2 - step 3: checks on the processed data and the phase report.

  1. the port of the official CPSC2021 scorer (src/cpsc2021_score.py) is compared with the organisers'
     original python_entry/score_2021.py on real records and several kinds of predictions
  2. score of a perfect prediction (the ceiling of the official score on the public data)
  3. label statistics of the external databases under the frozen rules and both AFL variants
  4. the person-level split: reproduced exactly? balance per part
  5. integrity of the processed signals

Writes results/faz2/kontroller.json and docs/faz_2_rapor.md.

Usage:  python src/faz2_checks.py            (add --n-score 0 to compare the scorer on every record)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpsc2021_score as cs  # noqa: E402
from common import (BAND_HZ, BEAT_DIR, CPSC_REF_DIR, DATASETS, DOCS, ECG_DIR, FILTER_ORDER, FS,  # noqa: E402
                    MIN_EPISODE_BEATS, PROCESSED, QUAL_DIR, RESULTS, SEED, SHORT, SPLITS_JSON, extracted_dir,
                    log_experiment, rec_key, set_seed, write_json)
from faz2_make_splits import build, stats  # noqa: E402
from labels import IGNORE, episodes, record_segments, signal_loss_spans  # noqa: E402


def fmt(x, nd=1):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}".replace(",", ".")
    return f"{x:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def md_table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def load_ref(key: str) -> dict:
    z = np.load(CPSC_REF_DIR / f"{key}.npz")
    return {"len_sig": int(z["len_sig"]), "beat_loc": z["beat_loc"], "af_starts": z["af_starts"],
            "af_ends": z["af_ends"], "class_true": int(z["class_true"])}


def prediction_variants(ref: dict, rs: np.random.RandomState) -> dict:
    """Predictions that exercise every branch of the scorer."""
    b, n = ref["beat_loc"], ref["len_sig"]
    perfect = cs.perfect_endpoints(ref)
    out = {"perfect": perfect, "empty": [], "whole": [[0, n - 1]]}
    if perfect:
        jit = []
        for s, e in perfect:
            i = int(np.clip(np.searchsorted(b, s) + rs.randint(-3, 4), 0, len(b) - 1))
            j = int(np.clip(np.searchsorted(b, e) + rs.randint(-3, 4), 0, len(b) - 1))
            jit.append([int(min(b[i], n - 1)), int(min(max(b[j], b[i]), n - 1))])
        out["jitter"] = jit
        out["extra"] = perfect + [[int(n // 3), int(n // 3 + min(500, n - n // 3 - 1))]]
    else:
        out["false_alarm"] = [[int(n // 4), int(n // 2)]]
    return out


def compare_with_original(meta: pd.DataFrame, n_score: int) -> dict:
    """Run the organisers' score_2021.py and the port on the same records and predictions."""
    root = extracted_dir("cpsc2021_1.0.0")
    orig_path = root / "python_entry" / "score_2021.py"
    if not orig_path.exists():
        return {"status": "atlandı", "reason": f"{orig_path} bulunamadı"}
    if not hasattr(np, "float"):
        np.float = float                    # the only change the original needs on current NumPy
    spec = importlib.util.spec_from_file_location("score_2021_original", orig_path)
    orig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orig)

    c = meta[meta.dataset == "cpsc2021_1.0.0"]
    rs = np.random.RandomState(SEED)
    if n_score and n_score < len(c):        # all paroxysmal records + a random sample of the others
        par = c[c.cpsc_class == 2]
        rest = c[c.cpsc_class != 2]
        rest = rest.iloc[rs.permutation(len(rest))[: max(0, n_score - len(par))]]
        c = pd.concat([par, rest])
    n_cmp, max_diff, mism, both_fail, one_fail = 0, 0.0, [], 0, []
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for i, r in enumerate(c.itertuples(), 1):
            ref = load_ref(r.key)
            try:
                tr = orig.RefInfo(str(root / r.record))
                orig_err = None
            except Exception as e:
                tr, orig_err = None, f"{type(e).__name__}: {e}"
            for name, pred in prediction_variants(ref, rs).items():
                try:
                    mine = cs.score_record(ref, pred)["u"]
                    my_err = None
                except Exception as e:
                    mine, my_err = None, f"{type(e).__name__}: {e}"
                theirs, th_err = None, orig_err
                if tr is not None:
                    try:
                        f = Path(tmp) / "p.json"
                        f.write_text(json.dumps({"predict_endpoints": pred}))
                        ep = orig.load_ans(str(f))
                        if len(ep) == 0:
                            cp = 0
                        elif len(ep) == 1 and np.diff(ep)[-1] == tr.len_sig - 1:
                            cp = 1
                        else:
                            cp = 2
                        theirs = orig.ur_calculate(tr.class_true, cp)
                        if tr.class_true in (1, 2):
                            theirs += orig.ue_calculate(ep, tr.endpoints_true, tr.onset_score_range, tr.offset_score_range)
                    except Exception as e:
                        th_err = f"{type(e).__name__}: {e}"
                if mine is None and theirs is None:
                    both_fail += 1
                elif mine is None or theirs is None:
                    one_fail.append(f"{r.record}/{name}: port={my_err} özgün={th_err}")
                else:
                    n_cmp += 1
                    d = abs(float(mine) - float(theirs))
                    max_diff = max(max_diff, d)
                    if d > 1e-9:
                        mism.append(f"{r.record}/{name}: port={mine} özgün={theirs}")
            if i % 100 == 0:
                print(f"\r  puanlama karşılaştırması: {i}/{len(c)} kayıt", end="", flush=True)
    print()
    return {"status": "tamam", "n_records": int(len(c)), "n_comparisons": n_cmp, "max_abs_diff": max_diff,
            "n_mismatch": len(mism), "mismatch_examples": mism[:10], "n_both_raise": both_fail,
            "n_only_one_raises": len(one_fail), "one_raises_examples": one_fail[:10],
            "seconds": round(time.time() - t0, 1)}


def ceiling(meta: pd.DataFrame) -> dict:
    c = meta[meta.dataset == "cpsc2021_1.0.0"]
    rows, fails = [], []
    for r in c.itertuples():
        ref = load_ref(r.key)
        try:
            rows.append((ref["class_true"], cs.score_record(ref, cs.perfect_endpoints(ref))["u"]))
        except Exception as e:
            fails.append(f"{r.record}: {type(e).__name__}: {e}")
    d = pd.DataFrame(rows, columns=["cls", "u"])
    names = {0: "AF dışı", 1: "kalıcı AF", 2: "paroksismal AF"}
    return {"U_all": float(d.u.mean()), "n": int(len(d)),
            "by_class": {names[k]: {"n": int(len(g)), "U": float(g.u.mean())} for k, g in d.groupby("cls")},
            "n_fail": len(fails), "fail_examples": fails[:10]}


def label_stats(meta: pd.DataFrame, iv: pd.DataFrame) -> dict:
    out = {}
    groups = {k: g for k, g in iv.groupby(["dataset", "record"], sort=False)}
    for ds in DATASETS:
        m = meta[(meta.dataset == ds) & meta.has_rhythm]
        if m.empty:
            continue
        res = {}
        for variant in (("primary",) if ds.startswith(("cpsc", "nsrdb")) else ("primary", "afl_pos", "afl_neg")):
            n_ep, af_s, ign_s, neg_s, durs, n_rec_af, loss_s = 0, 0.0, 0.0, 0.0, [], 0, 0.0
            for r in m.itertuples():
                g = groups.get((ds, r.record))
                raw = [] if g is None else list(zip(g.start_s, g.end_s, g.label))
                beats = np.load(BEAT_DIR / ds / f"{r.key}.npy")
                qp = QUAL_DIR / ds / f"{r.key}.npy"
                qual = np.load(qp) if qp.exists() else None
                loss_s += sum(e - s for s, e in signal_loss_spans(qual))
                segs = record_segments(ds, raw, r.duration_s, beats, variant, qual)
                ep = episodes(segs)
                n_ep += len(ep)
                n_rec_af += bool(ep)
                durs += [e - s for s, e in ep]
                af_s += sum(e - s for s, e, y in segs if y == 1)
                ign_s += sum(e - s for s, e, y in segs if y == IGNORE)
                neg_s += sum(e - s for s, e, y in segs if y == 0)
            durs = np.array(durs)
            res[variant] = {"n_records": int(len(m)), "n_records_with_af": int(n_rec_af), "n_episodes": int(n_ep),
                            "af_hours": af_s / 3600, "non_af_hours": neg_s / 3600, "ignored_hours": ign_s / 3600,
                            "signal_loss_hours": loss_s / 3600,
                            "episode_median_s": float(np.median(durs)) if len(durs) else None,
                            "n_episodes_lt30s": int((durs < 30).sum()), "n_episodes_ge30s": int((durs >= 30).sum())}
        out[ds] = res
    return out


def integrity(meta: pd.DataFrame) -> dict:
    out = {}
    for ds in DATASETS:
        m = meta[(meta.dataset == ds) & meta.has_signal]
        if m.empty:
            continue
        bad_len, missing = 0, 0
        for r in m.itertuples():
            p = ECG_DIR / ds / f"{r.key}.npy"
            if not p.exists():
                missing += 1
                continue
            n = np.load(p, mmap_mode="r").shape[0]
            if abs(n - r.duration_s * FS) > 1.5 or n != r.n:
                bad_len += 1
        out[ds] = {"n": int(len(m)), "missing_files": missing, "length_mismatch": bad_len,
                   "hours": float(m.duration_s.sum() / 3600),
                   "bad_win_pct_ch1_median": float(m.bad_win_pct_ch1.median()),
                   "bad_win_pct_ch1_max": float(m.bad_win_pct_ch1.max()),
                   "bad_win_pct_ch2_max": float(m.bad_win_pct_ch2.max()),
                   "clip_pct_max": float(m[["clip_pct_ch1", "clip_pct_ch2"]].max().max()),
                   "nan_pct_max": float(m[["nan_pct_ch1", "nan_pct_ch2"]].max().max()),
                   "std_uv_ch1_median": float(m.std_uv_ch1.median())}
    return out


def write_report(res: dict, split_table: pd.DataFrame):
    L = ["# Faz 2 raporu: ön işleme, bölme ve analiz planı", "",
         f"Üretim: `src/faz2_checks.py`, {time.strftime('%Y-%m-%d %H:%M')}. Sayılar işlenmiş veriden hesaplanmıştır. "
         "Kurallar ve gerekçeleri `docs/analiz_plani.md` dosyasındadır.", "",
         "## 1. İşlenmiş veri", "",
         f"Ortak frekans {FS} Hz; {FILTER_ORDER}. dereceden sıfır fazlı Butterworth bant geçiren {fmt(BAND_HZ[0])}-{fmt(BAND_HZ[1], 0)} Hz; "
         "int16 mikrovolt. Kalite: 10 sn'lik pencere düz, yüksek genlikli ya da eksik örnekli ise sorunlu.", ""]
    L.append(md_table(["Veri seti", "Sinyalli kayıt", "Saat", "Eksik dosya", "Uzunluk uyuşmazlığı", "Sorunlu pencere % k1: medyan (en çok)",
                       "Sorunlu pencere % k2: en çok", "Kırpılan örnek %: en çok", "Eksik örnek %: en çok", "Std medyanı k1 (µV)"],
                      [[SHORT[ds], v["n"], fmt(v["hours"]), v["missing_files"], v["length_mismatch"],
                        f"{fmt(v['bad_win_pct_ch1_median'], 2)} ({fmt(v['bad_win_pct_ch1_max'])})", fmt(v["bad_win_pct_ch2_max"]),
                        fmt(v["clip_pct_max"], 3), fmt(v["nan_pct_max"], 3), fmt(v["std_uv_ch1_median"], 0)]
                       for ds, v in res["integrity"].items()]))
    pre = res.get("preprocess") or {}
    if pre:
        L += ["", f"İşlenmiş EKG boyutu: {fmt(pre.get('ecg_gb'), 2)} GB; kayıt sayısı: {pre.get('n_records')}; "
                  f"hata veren kayıt: {pre.get('n_errors')}."]

    sc = res["scorer"]
    L += ["", "## 2. Resmî CPSC2021 skorunun taşınması", ""]
    if sc.get("status") == "tamam":
        L += [f"Özgün `python_entry/score_2021.py` ile `src/cpsc2021_score.py` {sc['n_records']} kayıtta ve "
              f"{fmt(sc['n_comparisons'])} tahmin üzerinde karşılaştırıldı (kusursuz, boş, tüm kayıt, kaydırılmış uç noktalar, "
              "fazladan atak, yanlış alarm).", "",
              md_table(["Öğe", "Değer"], [
                  ["En büyük mutlak fark", f"{sc['max_abs_diff']:.2e}"],
                  ["Farklı sonuç veren karşılaştırma", sc["n_mismatch"]],
                  ["İki kodun da hata verdiği durum", sc["n_both_raise"]],
                  ["Yalnız birinin hata verdiği durum", sc["n_only_one_raises"]]])]
        for k in ("mismatch_examples", "one_raises_examples"):
            if sc[k]:
                L += ["", "Örnekler:"] + [f"- {x}" for x in sc[k]]
        L += ["", "Özgün kodda yapılan tek değişiklik: `np.float` adının `float` ile karşılanması (güncel NumPy'de bu ad yok)."]
    else:
        L.append(f"Karşılaştırma yapılamadı: {sc.get('reason')}")
    ce = res["ceiling"]
    L += ["", "Kusursuz tahminin skoru (açık verideki tavan):", "",
          md_table(["Sınıf", "Kayıt", "Ortalama U"],
                   [[k, v["n"], fmt(v["U"], 4)] for k, v in ce["by_class"].items()] + [["Tümü", ce["n"], fmt(ce["U_all"], 4)]])]
    if ce["n_fail"]:
        L += ["", f"Kusursuz tahminin puanlanamadığı kayıt: {ce['n_fail']} (örnek: {'; '.join(ce['fail_examples'][:3])})"]

    L += ["", "## 3. Etiket kuralları uygulandıktan sonra", "",
          f"Dış setlerde ataklar CPSC2021 tanımına uyumlandı (en az {MIN_EPISODE_BEATS} vuruş; iki AF aralığı arasındaki "
          f"{MIN_EPISODE_BEATS} vuruştan kısa AF dışı boşluk AF sayılır; {MIN_EPISODE_BEATS} vuruştan kısa AF aralığı yok sayılır). "
          "İki kanalda birden düz olan 10 sn'lik pencereler sinyal kaybıdır; CPSC2021 dışındaki setlerde yok sayılır "
          "(CPSC2021 satırındaki sinyal kaybı yalnızca bilgi içindir, etikete uygulanmaz).", ""]
    rows = []
    names = {"primary": "birincil (AFL yok sayılır)", "afl_pos": "duyarlılık: AFL = AF", "afl_neg": "duyarlılık: AFL = AF dışı"}
    for ds, variants in res["labels"].items():
        for v, s in variants.items():
            rule = "resmî tanım (AFIB+AFL)" if ds.startswith("cpsc") else "tamamı AF dışı" if ds.startswith("nsrdb") else names[v]
            rows.append([SHORT[ds], rule, s["n_records"],
                         s["n_records_with_af"], s["n_episodes"], fmt(s["af_hours"]), fmt(s["non_af_hours"]),
                         fmt(s["ignored_hours"]), fmt(s["signal_loss_hours"]), fmt(s["episode_median_s"]),
                         s["n_episodes_lt30s"], s["n_episodes_ge30s"]])
    L.append(md_table(["Veri seti", "Kural", "Kayıt", "AF içeren kayıt", "Atak", "AF saat", "AF dışı saat", "Yok sayılan saat (toplam)",
                       "Bunun sinyal kaybı olan kısmı (saat)", "Atak medyanı sn", "< 30 sn", ">= 30 sn"], rows))

    sp = res["split"]
    L += ["", "## 4. Kişi düzeyi bölme", "",
          f"Kayıtlı bölme yeniden üretildi: **{'evet' if sp['reproduced'] else 'HAYIR'}**. Tohum {SEED}; dosya `configs/splits/cpsc2021_splits.json`.", "",
          md_table(list(split_table.columns), split_table.values.tolist()), "",
          f"İç test hastaları: {', '.join(map(str, sp['test_patients']))}."]

    evalp = DOCS / "faz_2_degerlendirme.md"
    L += ["", "## 5. Değerlendirme", ""]
    L += [evalp.read_text(encoding="utf-8").strip()] if evalp.exists() else ["_Sonuçlar incelendikten sonra `docs/faz_2_degerlendirme.md` dosyasına yazılacak._"]
    L.append("")
    (DOCS / "faz_2_rapor.md").write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-score", type=int, default=400,
                    help="records used for the scorer comparison (0 = all; all paroxysmal records are always included)")
    args = ap.parse_args()
    t0 = time.time()
    set_seed()
    meta = pd.read_parquet(PROCESSED / "meta.parquet")
    iv = pd.read_parquet(PROCESSED / "intervals.parquet")
    for col in ("has_signal", "has_rhythm"):
        meta[col] = meta[col].fillna(False).astype(bool)

    res: dict = {}
    print("1/5 işlenmiş sinyallerin bütünlüğü...")
    res["integrity"] = integrity(meta)
    p = RESULTS / "faz2" / "onisleme_ozet.json"
    res["preprocess"] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    print("2/5 resmî skor: özgün kod ile karşılaştırma...")
    res["scorer"] = compare_with_original(meta, args.n_score)
    print("3/5 kusursuz tahmin skoru...")
    res["ceiling"] = ceiling(meta)
    print("4/5 etiket istatistikleri...")
    res["labels"] = label_stats(meta, iv)
    print("5/5 bölme...")
    inv = pd.read_csv(RESULTS / "eda" / "kayit_envanteri.csv", dtype={"record": str})
    split = build(inv)
    stored = json.loads(SPLITS_JSON.read_text(encoding="utf-8")) if SPLITS_JSON.exists() else None
    same = bool(stored and stored["test_patients"] == split["test_patients"] and stored["folds"] == split["folds"])
    # every CPSC2021 record must belong to exactly one part
    part = {int(r["patient"]): int(r["part"]) for r in (stored or split)["patients"]}
    cp = meta[meta.dataset == "cpsc2021_1.0.0"].cpsc_patient.astype(int)
    res["split"] = {"reproduced": same, "test_patients": (stored or split)["test_patients"],
                    "n_records_without_part": int((~cp.isin(list(part))).sum())}
    table = stats(stored or split)

    write_json(RESULTS / "faz2" / "kontroller.json", res)
    write_report(res, table)
    sc = res["scorer"]
    ok = (same and sc.get("status") == "tamam" and sc["n_mismatch"] == 0 and sc["n_only_one_raises"] == 0
          and all(v["missing_files"] == 0 and v["length_mismatch"] == 0 for v in res["integrity"].values())
          and res["split"]["n_records_without_part"] == 0)
    log_experiment("faz2", "faz2_checks.py", vars(args), time.time() - t0,
                   {"ok": bool(ok), "scorer_max_abs_diff": sc.get("max_abs_diff"), "scorer_mismatch": sc.get("n_mismatch"),
                    "ceiling_U": res["ceiling"]["U_all"], "split_reproduced": same})

    print("\n" + "=" * 62)
    print(" FAZ 2 KONTROLLERİ")
    print("=" * 62)
    if sc.get("status") == "tamam":
        print(f" Resmî skor taşıması : {sc['n_comparisons']} karşılaştırma, en büyük fark {sc['max_abs_diff']:.1e}, "
              f"farklı sonuç {sc['n_mismatch']}, tek taraflı hata {sc['n_only_one_raises']}")
    else:
        print(" Resmî skor taşıması : KARŞILAŞTIRILAMADI -", sc.get("reason"))
    print(f" Kusursuz tahmin skoru: U = {res['ceiling']['U_all']:.4f} ({res['ceiling']['n']} kayıt)")
    print(f" Bölme yeniden üretildi: {same}")
    print(table.to_string(index=False))
    print(" SONUÇ:", "TÜM KONTROLLER GEÇTİ" if ok else "KONTROL GEREKİYOR (docs\\faz_2_rapor.md)")
    print(" Rapor: docs\\faz_2_rapor.md")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
