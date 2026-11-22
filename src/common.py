"""Shared helpers: project paths, dataset registry, seeding, experiment log.

All scripts are run from the project root, e.g.  python src/faz0_check_gpu.py
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import os
import random
import sys
from pathlib import Path

# Never crash on a console that cannot display a character (e.g. redirected output on Windows).
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
VERI = ROOT / "VERI"                # read-only source archives (never written to)
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DOCS = ROOT / "docs"
EXPERIMENTS = ROOT / "experiments"
LOG_CSV = EXPERIMENTS / "log.csv"

SEED = 20261122

# name -> role in the study (order is fixed everywhere: tables, figures, colours)
DATASETS = {
    "cpsc2021_1.0.0": "Eğitim ve ana kıyaslama",
    "shdb-af_1.0.1": "Dış doğrulama 1",
    "ltafdb_1.0.0": "Dış doğrulama 2",
    "afdb_1.0.0": "Dış doğrulama 3",
    "nsrdb_1.0.0": "Yanlış alarm testi",
}
SHORT = {
    "cpsc2021_1.0.0": "CPSC2021",
    "shdb-af_1.0.1": "SHDB-AF",
    "ltafdb_1.0.0": "LTAFDB",
    "afdb_1.0.0": "AFDB",
    "nsrdb_1.0.0": "NSRDB",
}

PROJECT_DIRS = [
    RAW, PROCESSED, ROOT / "src", ROOT / "configs", EXPERIMENTS, RESULTS, FIGURES,
    DOCS, ROOT / "manuscript", ROOT / "notebooks",
]


def ensure_dirs() -> None:
    for d in PROJECT_DIRS:
        d.mkdir(parents=True, exist_ok=True)


def extracted_dir(name: str) -> Path:
    return RAW / name / "extracted"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


LOG_FIELDS = ["tarih", "faz", "betik", "yapilandirma", "tohum", "sure_sn", "metrikler"]


def log_experiment(faz: str, betik: str, yapilandirma: dict, sure_sn: float,
                   metrikler: dict, tohum: int = SEED) -> None:
    """Append one row to experiments/log.csv (date, config, seed, duration, metrics)."""
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    new = not LOG_CSV.exists()
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "tarih": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "faz": faz,
            "betik": betik,
            "yapilandirma": json.dumps(yapilandirma, ensure_ascii=False, sort_keys=True),
            "tohum": tohum,
            "sure_sn": round(float(sure_sn), 1),
            "metrikler": json.dumps(metrikler, ensure_ascii=False, sort_keys=True),
        })


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ----------------------------------------------------------------------------------------------
# Phase 2 constants (frozen in docs/analiz_plani.md; changing them afterwards is "plan dışı")
# ----------------------------------------------------------------------------------------------
FS = 100                    # common sampling frequency (Hz)
BAND_HZ = (0.5, 40.0)       # zero-phase Butterworth band-pass
FILTER_ORDER = 4
UV_PER_LSB = 1.0            # processed ECG is stored as int16 microvolts
QUALITY_WIN_S = 10
QUALITY_FLAT_UV = 10.0      # window std below this -> flat
QUALITY_PTP_UV = 10000.0    # window peak-to-peak above this -> high amplitude
MIN_EPISODE_BEATS = 5       # CPSC2021 episode definition, applied to the external databases
SPLITS_JSON = ROOT / "configs" / "splits" / "cpsc2021_splits.json"

ECG_DIR = PROCESSED / "ecg"
BEAT_DIR = PROCESSED / "beats"
QUAL_DIR = PROCESSED / "quality"
CPSC_REF_DIR = PROCESSED / "cpsc_ref"
RECMETA_DIR = PROCESSED / "recmeta"


def rec_key(record: str) -> str:
    """File-system safe record key ('Training_set_I/data_0_1' -> 'Training_set_I__data_0_1')."""
    return record.replace("/", "__")
