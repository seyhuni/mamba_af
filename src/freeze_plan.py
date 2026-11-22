"""Freeze the analysis plan: record SHA-256 digests of the plan and of the split, and commit them to git.

After this script has run, any change to docs/analiz_plani.md or configs/splits/cpsc2021_splits.json is a
deviation from the plan and has to be listed in the plan's "Plan dışı değişiklikler" section.

Usage:
    python src/freeze_plan.py            # freeze (refuses if a different frozen version already exists)
    python src/freeze_plan.py --check    # only verify that the files still match the frozen digests
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DOCS, ROOT, SPLITS_JSON, log_experiment  # noqa: E402

FILES = [DOCS / "analiz_plani.md", SPLITS_JSON, ROOT / "src" / "labels.py", ROOT / "src" / "cpsc2021_score.py"]
STAMP = DOCS / "analiz_plani_dondurma.json"


def digest(p: Path) -> str:
    # line endings are normalised so that the digest is the same on Windows and Linux checkouts
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git(*args) -> tuple[int, str]:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout + r.stderr).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    missing = [str(p.relative_to(ROOT)) for p in FILES if not p.exists()]
    if missing:
        print("Eksik dosya:", ", ".join(missing))
        return 1
    now = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in FILES}

    if STAMP.exists():
        old = json.loads(STAMP.read_text(encoding="utf-8"))
        changed = [k for k, v in now.items() if old["sha256"].get(k) != v]
        if not changed:
            print(f"Plan {old['frozen_at']} tarihinde donduruldu; dosyalar değişmemiş.")
            return 0
        print("DİKKAT: dondurulmuş sürümden farklı dosyalar:", ", ".join(changed))
        print("Bu bir plan dışı değişikliktir; planın son bölümüne işlenmeli.")
        return 1
    if args.check:
        print("Plan henüz dondurulmamış.")
        return 1

    stamp = {"frozen_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "sha256": now}
    STAMP.write_text(json.dumps(stamp, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Plan donduruldu:", stamp["frozen_at"])
    for k, v in now.items():
        print(f"  {v[:16]}…  {k}")

    commit = None
    if shutil.which("git"):
        if not (ROOT / ".git").exists():
            print(git("init")[1].splitlines()[-1])
        if git("config", "user.name")[0] != 0:
            git("config", "user.name", "AF Mamba SNN")
            git("config", "user.email", "af-mamba-snn@localhost")
            print("git kimliği tanımlı değildi; bu depoya özel geçici bir ad yazıldı "
                  "(değiştirmek için: git config user.name \"Adınız\").")
        tracked = [".gitignore", "requirements-base.txt", "KOMUTLAR.md", "PROMPT.md", "CLAUDE.md", "src", "docs",
                   "configs", "results", "figures", "experiments"]
        git("add", "--", *[t for t in tracked if (ROOT / t).exists()])
        code, out = git("commit", "-m", "Faz 2: analiz plani donduruldu")
        print(out.splitlines()[0] if out else "")
        if code == 0:
            commit = git("rev-parse", "HEAD")[1]
            print("git commit:", commit)
    else:
        print("git bulunamadı: dondurma kaydı yalnızca docs\\analiz_plani_dondurma.json ve experiments\\log.csv içinde. "
              "Git için: conda install -c conda-forge git -y, sonra bu komutu yeniden çalıştırmaya gerek yok; "
              "git init / git add / git commit elle yapılabilir.")
    log_experiment("faz2", "freeze_plan.py", {}, 0.0, {"sha256": now, "git_commit": commit})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
