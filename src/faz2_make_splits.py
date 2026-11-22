"""Faz 2 - step 2: person-level split of CPSC2021 (frozen in docs/analiz_plani.md, section 5).

105 patients are partitioned into 6 parts: part 0 is the internal test set, parts 1-5 are the folds of
the 5-fold cross-validation. The partition is stratified by patient category (paroxysmal if the patient
has at least one paroxysmal record, else persistent if at least one persistent record, else non-AF). The
two patients whose records contain atrial flutter (AFL) form a stratum of their own, so that they can
never fall into the same part. The partition is block-randomised: within a category patients are sorted (paroxysmal: number of annotated AF/AFL episodes,
others: total recording time) and every block of six consecutive patients is spread over the six parts
in random order.

Input : results/eda/kayit_envanteri.csv (Faz 0 output, tracked in git)
Output: configs/splits/cpsc2021_splits.json

Usage:
    python src/faz2_make_splits.py            # verify that the stored split is reproduced exactly
    python src/faz2_make_splits.py --write    # (re)create the file
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, SEED, SPLITS_JSON  # noqa: E402

N_PARTS = 6
CATEGORIES = ("non-AF", "persistent AF", "paroxysmal AF")
STRATA = ("non-AF", "persistent AF", "paroxysmal AF", "paroxysmal AF + AFL")


def patient_table(inv: pd.DataFrame) -> pd.DataFrame:
    c = inv[inv.dataset == "cpsc2021_1.0.0"].copy()
    c["cpsc_patient"] = c.cpsc_patient.astype(int)
    c["n_ep"] = c.n_af_episodes.fillna(0).astype(int) + c.n_afl_episodes.fillna(0).astype(int)
    rows = []
    for pid, g in c.groupby("cpsc_patient"):
        classes = set(g.cpsc_class)
        cat = "paroxysmal AF" if "paroxysmal AF" in classes else "persistent AF" if "persistent AF" in classes else "non-AF"
        par = g[g.cpsc_class == "paroxysmal AF"]
        n_afl = int(g.n_afl_episodes.fillna(0).sum())
        rows.append({"patient": int(pid), "category": cat,
                     "stratum": "paroxysmal AF + AFL" if n_afl > 0 else cat, "n_afl_episodes": n_afl,
                     "n_records": int(len(g)),
                     "n_paroxysmal_records": int(len(par)), "hours": round(float(g.duration_s.sum()) / 3600, 6),
                     "n_paroxysmal_episodes": int(par.n_ep.sum())})
    return pd.DataFrame(rows).sort_values("patient").reset_index(drop=True)


def make_split(pt: pd.DataFrame, seed: int = SEED) -> dict[int, int]:
    rs = np.random.RandomState(seed)          # legacy generator: its stream is frozen across NumPy versions
    part = {}
    for cat in STRATA:
        g = pt[pt.stratum == cat]
        key = "n_paroxysmal_episodes" if cat.startswith("paroxysmal") else "hours"
        g = g.sort_values([key, "patient"], ascending=[False, True])
        ids = g.patient.tolist()
        for b in range(0, len(ids), N_PARTS):
            block = ids[b: b + N_PARTS]
            perm = rs.permutation(N_PARTS)[: len(block)]
            for pid, p in zip(block, perm):
                part[int(pid)] = int(p)
    return part


def build(inv: pd.DataFrame) -> dict:
    pt = patient_table(inv)
    part = make_split(pt)
    pt["part"] = pt.patient.map(part)
    digest = hashlib.sha256(pt.drop(columns="part").to_csv(index=False).encode()).hexdigest()
    return {
        "description": "CPSC2021 person-level split: part 0 = internal test, parts 1-5 = cross-validation folds",
        "seed": SEED, "n_parts": N_PARTS, "source": "results/eda/kayit_envanteri.csv",
        "patient_table_sha256": digest,
        "test_patients": sorted(p for p, k in part.items() if k == 0),
        "folds": {str(k): sorted(p for p, q in part.items() if q == k) for k in range(1, N_PARTS)},
        "patients": pt.to_dict(orient="records"),
    }


def stats(split: dict) -> pd.DataFrame:
    pt = pd.DataFrame(split["patients"])
    rows = []
    for k in range(N_PARTS):
        g = pt[pt.part == k]
        rows.append({"bölüm": "iç test" if k == 0 else f"kat {k}", "hasta": len(g),
                     "AF dışı": int((g.category == "non-AF").sum()),
                     "kalıcı": int((g.category == "persistent AF").sum()),
                     "paroksismal": int((g.category == "paroxysmal AF").sum()),
                     "kayıt": int(g.n_records.sum()), "paroksismal kayıt": int(g.n_paroxysmal_records.sum()),
                     "saat": round(float(g.hours.sum()), 1),
                     "paroksismal atak": int(g.n_paroxysmal_episodes.sum()),
                     "AFL atağı": int(g.n_afl_episodes.sum())})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="write configs/splits/cpsc2021_splits.json")
    args = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except Exception:
            pass

    inv = pd.read_csv(RESULTS / "eda" / "kayit_envanteri.csv", dtype={"record": str})
    split = build(inv)
    print(stats(split).to_string(index=False))
    if args.write or not SPLITS_JSON.exists():
        SPLITS_JSON.parent.mkdir(parents=True, exist_ok=True)
        SPLITS_JSON.write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nYazıldı: {SPLITS_JSON}")
        return 0
    stored = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    # the split itself is what must be reproduced: the assignment of every patient to a part
    old = {int(r["patient"]): int(r["part"]) for r in stored["patients"]}
    new = {int(r["patient"]): int(r["part"]) for r in split["patients"]}
    moved = sorted(p for p in set(old) | set(new) if old.get(p) != new.get(p))
    same = not moved and stored["test_patients"] == split["test_patients"] and stored["folds"] == split["folds"]
    print("\nKayıtlı bölme ile karşılaştırma:", "AYNI (yeniden üretildi)" if same else "FARKLI !!!")
    if moved:
        print(" Bölümü değişen hastalar:", ", ".join(f"{p}: {old.get(p)} -> {new.get(p)}" for p in moved))
    if stored["patient_table_sha256"] != split["patient_table_sha256"]:
        # informational only: the digest covers the text form of the patient table, which can differ
        # between pandas/NumPy versions (float formatting) although every patient is in the same part
        so = pd.DataFrame(stored["patients"]).set_index("patient")
        sn = pd.DataFrame(split["patients"]).set_index("patient")
        cols = [c for c in so.columns if c != "part"]
        diff_cols = [c for c in cols if not (so[c].astype(str) == sn[c].astype(str)).all()]
        dh = float((so.hours - sn.hours).abs().max())
        print(f" Bilgi: hasta tablosunun metin özeti farklı (farklı sütunlar: {diff_cols or 'yok'}; "
              f"saat sütununda en büyük fark {dh:.2e}). Bölme ataması bundan etkilenmez.")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
