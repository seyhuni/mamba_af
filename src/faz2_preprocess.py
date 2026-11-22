"""Faz 2 - step 1: turn the extracted WFDB records into the processed data set used by all models.

For every record (rules are frozen in docs/analiz_plani.md):
  * ECG: first two channels, NaN gaps interpolated, zero-phase Butterworth band-pass (0.5-40 Hz, order 4)
    at the native rate, polyphase resampling to 100 Hz, stored as int16 microvolts
        data/processed/ecg/<dataset>/<record>.npy              shape (n, 2)
  * quality flags per 10-s window and channel (1 = flat, 2 = high amplitude, 4 = contained NaN)
        data/processed/quality/<dataset>/<record>.npy          shape (n_windows, 2), uint8
  * beat times in seconds from the database annotations
        data/processed/beats/<dataset>/<record>.npy
  * CPSC2021 only: the arrays the official scorer needs (native 200 Hz sample indices)
        data/processed/cpsc_ref/<record>.npz
  * tables: data/processed/meta.parquet (one row per record), data/processed/intervals.parquet (raw rhythm
    intervals in seconds)

Usage (from the project root):
    python src/faz2_preprocess.py                  # everything; finished records are skipped on a re-run
    python src/faz2_preprocess.py --workers 4
    python src/faz2_preprocess.py --force          # recompute everything
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BAND_HZ, BEAT_DIR, CPSC_REF_DIR, DATASETS, ECG_DIR, FILTER_ORDER, FS, PROCESSED,  # noqa: E402
                    QUAL_DIR, QUALITY_FLAT_UV, QUALITY_PTP_UV, QUALITY_WIN_S, RECMETA_DIR, RESULTS, SHORT,
                    UV_PER_LSB, ensure_dirs, extracted_dir, log_experiment, rec_key, set_seed, write_json)
from labels import UNLABELED  # noqa: E402

BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")
CPSC_RE = re.compile(r"data_(\d+)_(\d+)$")
MIN_FREE_GB = 15


def raw_intervals(ann_sample, ann_aux, sig_len: int) -> list[tuple[int, int, str]]:
    """Rhythm intervals from aux_note marks that start with '(' (same rule as the Faz 0 analysis)."""
    changes = []
    for s, aux in zip(ann_sample, ann_aux):
        a = (aux or "").replace("\x00", "").strip()
        if a.startswith("("):
            changes.append((int(s), a[1:].strip() or "?"))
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
    out: list[tuple[int, int, str]] = []
    for s, e, lab in raw:
        if out and out[-1][2] == lab and out[-1][1] == s:
            out[-1] = (out[-1][0], e, lab)
        else:
            out.append((s, e, lab))
    return out


def process_record(dataset: str, base: str, rel: str, force: bool) -> dict:
    import wfdb
    from scipy.signal import butter, resample_poly, sosfiltfilt

    key = rec_key(rel)
    meta_path = RECMETA_DIR / dataset / f"{key}.json"
    if meta_path.exists() and not force:
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    row: dict = {"dataset": dataset, "record": rel, "key": key, "errors": []}
    intervals: list = []
    h = wfdb.rdheader(base)
    fs = float(h.fs)
    sig_len = int(h.sig_len or 0)
    files = set(h.file_name or [])
    has_signal = bool(h.n_sig) and bool(files) and all(
        os.path.exists(os.path.join(os.path.dirname(base), f)) for f in files)
    comments = list(h.comments or [])

    # ---- annotations: rhythm marks, beats
    ann = None
    if os.path.exists(base + ".atr"):
        try:
            ann = wfdb.rdann(base, "atr")
        except Exception as e:
            row["errors"].append(f"atr: {type(e).__name__}: {e}")
    beat_samples, beat_source = np.array([], dtype=np.int64), ""
    order = {"shdb-af": ("qrs",), "afdb": ("qrsc", "qrs")}.get(dataset.split("_")[0], ("atr", "qrsc", "qrs"))
    for ext in order:
        try:
            if ext == "atr" and ann is not None:
                b = np.array([s for s, sym in zip(ann.sample, ann.symbol) if sym in BEAT_SYMBOLS], dtype=np.int64)
            elif ext != "atr" and os.path.exists(f"{base}.{ext}"):
                b = np.asarray(wfdb.rdann(base, ext).sample, dtype=np.int64)
            else:
                continue
            if len(b):
                beat_samples, beat_source = np.unique(b), ext
                break
        except Exception as e:
            row["errors"].append(f"{ext}: {type(e).__name__}: {e}")

    duration_estimated = False
    if sig_len == 0:      # header without signal description (AFDB 00735, 03665)
        last = max([int(beat_samples[-1]) + 1 if len(beat_samples) else 0,
                    int(ann.sample[-1]) + 1 if ann is not None and len(ann.sample) else 0])
        sig_len, duration_estimated = last, last > 0
    duration_s = sig_len / fs

    has_rhythm = ann is not None
    if has_rhythm:
        intervals = [(dataset, rel, s / fs, e / fs, lab) for s, e, lab in raw_intervals(ann.sample, ann.aux_note, sig_len)]

    (BEAT_DIR / dataset).mkdir(parents=True, exist_ok=True)
    np.save(BEAT_DIR / dataset / f"{key}.npy", beat_samples / fs)

    # ---- CPSC2021: arrays for the official scorer (native sample indices, all annotations)
    if dataset.startswith("cpsc2021") and ann is not None:
        from cpsc2021_score import reference_from_annotation
        ref = reference_from_annotation(ann.sample, ann.aux_note, comments, sig_len)
        (CPSC_REF_DIR).mkdir(parents=True, exist_ok=True)
        np.savez(CPSC_REF_DIR / f"{key}.npz", **ref)
        m = CPSC_RE.search(rel)
        row.update(cpsc_patient=int(m.group(1)) if m else None, cpsc_subset=Path(rel).parent.name,
                   cpsc_class=int(ref["class_true"]), cpsc_n_episodes=int(len(ref["af_starts"])))
        if len(ref["af_starts"]) != len(ref["af_ends"]):
            row["errors"].append(f"cpsc: {len(ref['af_starts'])} starts but {len(ref['af_ends'])} ends")

    # ---- signal
    n_out = 0
    if has_signal and sig_len > 0:
        try:
            x = wfdb.rdrecord(base, physical=True, return_res=32).p_signal[:, :2]
            nch = x.shape[1]
            frac = Fraction(FS / fs).limit_denominator(1000)
            sos = butter(FILTER_ORDER, BAND_HZ, btype="bandpass", fs=fs, output="sos")
            n_out = int(np.ceil(x.shape[0] * frac.numerator / frac.denominator))
            out = np.zeros((n_out, 2), dtype=np.int16)
            win = QUALITY_WIN_S * FS
            n_win = n_out // win
            qual = np.zeros((n_win, 2), dtype=np.uint8)
            nan_frac, clip_frac = [], []
            for c in range(nch):
                v = x[:, c].astype(np.float64)
                bad = ~np.isfinite(v)
                nan_frac.append(float(bad.mean()))
                if bad.all():
                    v[:] = 0.0
                elif bad.any():
                    idx = np.arange(len(v))
                    v[bad] = np.interp(idx[bad], idx[~bad], v[~bad])
                y = sosfiltfilt(sos, v) if len(v) > 3 * (2 * FILTER_ORDER * 2 + 1) else v - np.mean(v)
                if frac != 1:
                    y = resample_poly(y, frac.numerator, frac.denominator)
                y = y[:n_out] * (1000.0 / UV_PER_LSB)                       # mV -> stored units
                clip_frac.append(float((np.abs(y) > 32767).mean()))
                out[: len(y), c] = np.clip(np.rint(y), -32767, 32767).astype(np.int16)
                if n_win:
                    w = y[: n_win * win].reshape(n_win, win) * UV_PER_LSB
                    q = (w.std(axis=1) < QUALITY_FLAT_UV).astype(np.uint8)
                    q |= ((w.max(axis=1) - w.min(axis=1)) > QUALITY_PTP_UV).astype(np.uint8) << 1
                    if bad.any():
                        t = (np.flatnonzero(bad) / fs / QUALITY_WIN_S).astype(np.int64)
                        t = np.unique(t[t < n_win])
                        q[t] |= 4
                    qual[:, c] = q
            if nch == 1:                                                    # never the case here, kept for safety
                out[:, 1] = out[:, 0]
                qual[:, 1] = qual[:, 0]
            (ECG_DIR / dataset).mkdir(parents=True, exist_ok=True)
            (QUAL_DIR / dataset).mkdir(parents=True, exist_ok=True)
            np.save(ECG_DIR / dataset / f"{key}.npy", out)
            np.save(QUAL_DIR / dataset / f"{key}.npy", qual)
            row.update(nan_pct_ch1=nan_frac[0] * 100, nan_pct_ch2=nan_frac[-1] * 100,
                       clip_pct_ch1=clip_frac[0] * 100, clip_pct_ch2=clip_frac[-1] * 100,
                       bad_win_pct_ch1=float((qual[:, 0] > 0).mean() * 100) if n_win else 0.0,
                       bad_win_pct_ch2=float((qual[:, 1] > 0).mean() * 100) if n_win else 0.0,
                       std_uv_ch1=float(out[:, 0].std()), std_uv_ch2=float(out[:, 1].std()))
        except Exception as e:
            has_signal = False
            row["errors"].append(f"signal: {type(e).__name__}: {e}")

    row.update(fs_native=fs, n_native=sig_len, duration_s=duration_s, duration_estimated=duration_estimated,
               n_sig_native=int(h.n_sig or 0), sig_names=";".join(h.sig_name or []),
               has_signal=bool(has_signal), n=int(n_out), has_rhythm=bool(has_rhythm),
               n_beats=int(len(beat_samples)), beat_source=beat_source, comments=" | ".join(comments),
               seconds=round(time.time() - t0, 2))
    row["errors"] = " || ".join(row["errors"])
    row["_intervals"] = intervals
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--force", action="store_true", help="recompute records that are already done")
    ap.add_argument("--only", nargs="+", choices=list(DATASETS))
    args = ap.parse_args()

    try:
        import pyarrow  # noqa: F401
    except ImportError:
        print("pyarrow kurulu değil. Önce şunu çalıştırın:  pip install pyarrow")
        return 1
    t0 = time.time()
    ensure_dirs()
    set_seed()
    free_gb = shutil.disk_usage(PROCESSED).free / 1024**3
    print(f"Boş disk alanı: {free_gb:.1f} GB (işlenmiş veri yaklaşık 9 GB yer tutar)")
    if free_gb < MIN_FREE_GB:
        print(f"UYARI: {MIN_FREE_GB} GB'den az boş yer var.")

    jobs = []
    for ds in (args.only or DATASETS):
        root = extracted_dir(ds)
        heas = sorted(root.rglob("*.hea")) if root.exists() else []
        print(f"{SHORT[ds]:<9}: {len(heas)} kayıt")
        for hea in heas:
            b = hea.with_suffix("")
            jobs.append((ds, str(b), b.relative_to(root).as_posix(), args.force))
    if not jobs:
        print("Açılmış veri yok; önce faz0_prepare_data.py çalıştırılmalı.")
        return 1
    # longest records first so that the progress estimate is conservative and memory peaks come early
    jobs.sort(key=lambda j: -os.path.getsize(j[1] + ".dat") if os.path.exists(j[1] + ".dat") else 0)

    rows = []
    print(f"\n{len(jobs)} kayıt {args.workers} işçiyle işleniyor (ortak frekans {FS} Hz, bant {BAND_HZ[0]}-{BAND_HZ[1]} Hz)...")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_record, *j): j for j in jobs}
        last = time.time()
        for i, f in enumerate(as_completed(futs), 1):
            j = futs[f]
            try:
                rows.append(f.result())
            except Exception as e:
                rows.append({"dataset": j[0], "record": j[2], "key": rec_key(j[2]), "has_signal": False,
                             "has_rhythm": False, "errors": f"record: {type(e).__name__}: {e}", "_intervals": []})
            if time.time() - last > 5 or i == len(futs):
                print(f"\r  {i}/{len(futs)} kayıt  ({(time.time() - t0) / 60:.1f} dk)", end="", flush=True)
                last = time.time()
    print()

    order = {d: i for i, d in enumerate(DATASETS)}
    iv = pd.DataFrame([x for r in rows for x in r.get("_intervals", [])],
                      columns=["dataset", "record", "start_s", "end_s", "label"])
    meta = pd.DataFrame([{k: v for k, v in r.items() if k != "_intervals"} for r in rows])
    for d in (meta, iv):
        d["_o"] = d.dataset.map(order)
    meta = meta.sort_values(["_o", "record"]).drop(columns="_o").reset_index(drop=True)
    iv = iv.sort_values(["_o", "record", "start_s"]).drop(columns="_o").reset_index(drop=True)
    if args.only:                                   # partial run: keep rows of the other datasets
        for name, d in (("meta", meta), ("intervals", iv)):
            p = PROCESSED / f"{name}.parquet"
            if p.exists():
                old = pd.read_parquet(p)
                d = pd.concat([old[~old.dataset.isin(args.only)], d], ignore_index=True)
                if name == "meta":
                    meta = d
                else:
                    iv = d
    meta.to_parquet(PROCESSED / "meta.parquet", index=False)
    iv.to_parquet(PROCESSED / "intervals.parquet", index=False)

    n_err = int((meta.errors.fillna("").str.len() > 0).sum())
    size_gb = sum(f.stat().st_size for f in ECG_DIR.rglob("*.npy")) / 1024**3 if ECG_DIR.exists() else 0.0
    summ = {"n_records": int(len(meta)), "n_errors": n_err, "ecg_gb": round(size_gb, 2),
            "fs": FS, "band_hz": list(BAND_HZ), "filter_order": FILTER_ORDER,
            "per_dataset": {ds: {"records": int((meta.dataset == ds).sum()),
                                 "with_signal": int(meta[meta.dataset == ds].has_signal.sum()),
                                 "with_rhythm": int(meta[meta.dataset == ds].has_rhythm.sum()),
                                 "hours": float(meta[meta.dataset == ds].duration_s.sum() / 3600),
                                 "beats": int(meta[meta.dataset == ds].n_beats.sum())}
                            for ds in DATASETS if (meta.dataset == ds).any()}}
    write_json(RESULTS / "faz2" / "onisleme_ozet.json", summ)
    log_experiment("faz2", "faz2_preprocess.py", vars(args), time.time() - t0,
                   {"n_records": len(meta), "n_errors": n_err, "ecg_gb": round(size_gb, 2)})

    print("\n" + "=" * 62)
    print(" ÖN İŞLEME ÖZETİ")
    print("=" * 62)
    for ds, s in summ["per_dataset"].items():
        print(f" {SHORT[ds]:<9} kayıt={s['records']:<5} sinyalli={s['with_signal']:<5} ritim etiketli={s['with_rhythm']:<5} "
              f"saat={s['hours']:.1f}")
    print(f" Hata veren kayıt: {n_err}")
    print(f" İşlenmiş EKG boyutu: {size_gb:.2f} GB   Süre: {(time.time() - t0) / 60:.1f} dk")
    print(" Tablolar: data\\processed\\meta.parquet, intervals.parquet")
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
