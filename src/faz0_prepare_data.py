"""Faz 0 - step 2: copy the archives from VERI\\ to data/raw/, verify SHA-256, extract.

VERI\\ is only ever opened for reading. For every dataset:
  1. copy  VERI/<name>/<name>.zip  ->  data/raw/<name>/<name>.zip  (SHA-256 computed on the fly)
  2. compare the archive hash with VERI/<name>/DOGRULAMA.json (when it has one)
  3. extract every member, hashing it while writing, and compare with the provider
     manifest VERI/<name>/SHA256SUMS.txt (zip CRC is checked by Python at the same time)
  4. write data/raw/<name>/DOGRULAMA_yerel.json

Usage (from the project root):
    python src/faz0_prepare_data.py                 # all five datasets
    python src/faz0_prepare_data.py --only afdb_1.0.0 nsrdb_1.0.0
    python src/faz0_prepare_data.py --remove-zip-copy   # delete the copied zip after a clean extraction
    python src/faz0_prepare_data.py --force             # redo datasets that are already done
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATASETS, RAW, RESULTS, ROOT, VERI, ensure_dirs, extracted_dir,  # noqa: E402
                    log_experiment, write_json)

CHUNK = 8 * 1024 * 1024
MIN_FREE_GB = 35


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def load_manifest(path: Path) -> dict[str, str]:
    """SHA256SUMS.txt -> {relative posix path: sha256 hex}."""
    man: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            man[parts[1].lstrip("*").strip().replace("\\", "/")] = parts[0].lower()
    return man


def copy_with_hash(src: Path, dst: Path, label: str) -> str:
    h = hashlib.sha256()
    total = src.stat().st_size
    done = 0
    last = time.time()
    tmp = dst.with_suffix(dst.suffix + ".part")
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        while True:
            buf = fi.read(CHUNK)
            if not buf:
                break
            h.update(buf)
            fo.write(buf)
            done += len(buf)
            if time.time() - last > 2:
                print(f"\r   {label}: kopyalanıyor {done / total * 100:5.1f}%  ({human(done)} / {human(total)})",
                      end="", flush=True)
                last = time.time()
    tmp.replace(dst)
    print(f"\r   {label}: kopyalandı ({human(total)})" + " " * 30)
    return h.hexdigest()


def hash_file(path: Path, label: str) -> str:
    h = hashlib.sha256()
    total = path.stat().st_size
    done = 0
    last = time.time()
    with open(path, "rb") as f:
        while True:
            buf = f.read(CHUNK)
            if not buf:
                break
            h.update(buf)
            done += len(buf)
            if time.time() - last > 2:
                print(f"\r   {label}: SHA-256 hesaplanıyor {done / total * 100:5.1f}%", end="", flush=True)
                last = time.time()
    print(f"\r   {label}: SHA-256 hesaplandı" + " " * 30)
    return h.hexdigest()


def manifest_key(member: str, manifest: dict[str, str]) -> str | None:
    """A zip member may sit under one or more wrapper folders; strip them until it matches."""
    parts = PurePosixPath(member).parts
    for i in range(len(parts)):
        key = "/".join(parts[i:])
        if key in manifest:
            return key
    return None


def process(name: str, force: bool, remove_zip: bool) -> dict:
    t0 = time.time()
    src_dir = VERI / name
    src_zip = src_dir / f"{name}.zip"
    out_dir = RAW / name
    ext_dir = extracted_dir(name)
    report_path = out_dir / "DOGRULAMA_yerel.json"
    rep: dict = {"dataset": name, "source_zip": str(src_zip.relative_to(ROOT))}

    if report_path.exists() and not force:
        old = json.loads(report_path.read_text(encoding="utf-8"))
        if old.get("status") == "ok":
            print(f"[{name}] zaten hazır, atlanıyor (yeniden yapmak için --force).")
            return old

    if not src_zip.exists():
        rep.update(status="error", error=f"Kaynak zip bulunamadı: {src_zip}")
        print(f"[{name}] HATA: {rep['error']}")
        return rep

    print(f"[{name}]")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(src_dir / "SHA256SUMS.txt") if (src_dir / "SHA256SUMS.txt").exists() else {}
    expected_archive = None
    dj = src_dir / "DOGRULAMA.json"
    if dj.exists():
        try:
            expected_archive = json.loads(dj.read_text(encoding="utf-8")).get("archive_sha256")
        except json.JSONDecodeError:
            pass

    # --- 1) copy (or reuse an identical-size copy) + archive hash
    dst_zip = out_dir / src_zip.name
    if dst_zip.exists() and dst_zip.stat().st_size == src_zip.stat().st_size:
        archive_sha = hash_file(dst_zip, "arşiv")
    else:
        archive_sha = copy_with_hash(src_zip, dst_zip, "arşiv")
    rep["archive_bytes"] = dst_zip.stat().st_size
    rep["archive_sha256"] = archive_sha
    rep["archive_sha256_expected"] = expected_archive
    rep["archive_sha256_match"] = (archive_sha == expected_archive) if expected_archive else None
    if expected_archive:
        print("   arşiv SHA-256:", "EŞLEŞTİ" if rep["archive_sha256_match"] else "EŞLEŞMEDİ !!!")
    else:
        print("   arşiv SHA-256: beklenen değer yok (DOGRULAMA.json içinde kayıtlı değil); "
              "üye dosyalar tek tek doğrulanacak")

    # --- 2) extract + per-member hash
    if ext_dir.exists() and force:
        shutil.rmtree(ext_dir)
    ext_dir.mkdir(parents=True, exist_ok=True)
    ext_root = ext_dir.resolve()
    verified, mismatched, unmanifested, seen = 0, [], [], set()
    n_bytes = 0
    with zipfile.ZipFile(dst_zip) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        # PhysioNet zips wrap everything in one (sometimes very long) folder. Drop that wrapper so
        # paths stay short on Windows: files land at extracted/<path as listed in SHA256SUMS.txt>.
        prefixes = Counter()
        for m in members:
            k = manifest_key(m.filename, manifest)
            if k is not None:
                prefixes[m.filename[: len(m.filename) - len(k)]] += 1
        wrapper = prefixes.most_common(1)[0][0] if prefixes else ""
        rep["zip_wrapper_folder_removed"] = wrapper
        last = time.time()
        for i, m in enumerate(members, 1):
            rel = m.filename[len(wrapper):] if wrapper and m.filename.startswith(wrapper) else m.filename
            target = (ext_dir / rel).resolve()
            if ext_root not in target.parents:  # zip-slip guard
                raise RuntimeError(f"Güvensiz zip yolu: {m.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with zf.open(m) as fi, open(target, "wb") as fo:   # CRC is verified at EOF by zipfile
                while True:
                    buf = fi.read(CHUNK)
                    if not buf:
                        break
                    h.update(buf)
                    fo.write(buf)
                    n_bytes += len(buf)
            key = manifest_key(m.filename, manifest)
            if key is None:
                unmanifested.append(m.filename)
            elif h.hexdigest() == manifest[key]:
                verified += 1
                seen.add(key)
            else:
                mismatched.append(m.filename)
                seen.add(key)
            if time.time() - last > 2 or i == len(members):
                print(f"\r   açılıyor ve doğrulanıyor: {i}/{len(members)} dosya ({human(n_bytes)})",
                      end="", flush=True)
                last = time.time()
    print()
    missing = sorted(set(manifest) - seen)

    rep.update(
        zip_members=len(members),
        zip_crc_verified=True,          # zipfile raises BadZipFile on any CRC error
        extracted_bytes=n_bytes,
        manifest_entries=len(manifest),
        sha256_verified_members=verified,
        sha256_mismatched_members=mismatched,
        manifest_missing_in_zip=missing,
        unmanifested_members=unmanifested,
        extracted_to=str(ext_dir.relative_to(ROOT)),
        seconds=round(time.time() - t0, 1),
    )
    clean = (not mismatched and not missing and rep["archive_sha256_match"] is not False
             and verified == len(manifest) and len(manifest) > 0)
    rep["status"] = "ok" if clean else "check"
    print(f"   üye SHA-256: {verified}/{len(manifest)} eşleşti, {len(mismatched)} uyuşmayan, "
          f"{len(missing)} eksik, {len(unmanifested)} listede olmayan")
    if unmanifested:
        print("   listede olmayan (bilgi):", ", ".join(unmanifested[:5]) + (" ..." if len(unmanifested) > 5 else ""))
    print("   DURUM:", "TAMAM" if clean else "KONTROL GEREKİYOR (ayrıntı DOGRULAMA_yerel.json)")

    if clean and remove_zip:
        dst_zip.unlink()
        rep["zip_copy_removed"] = True
        print("   kopyalanan zip silindi (asıl dosya VERI\\ altında duruyor).")
    write_json(report_path, rep)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(DATASETS), help="process only these datasets")
    ap.add_argument("--force", action="store_true", help="redo datasets that already have status ok")
    ap.add_argument("--remove-zip-copy", action="store_true",
                    help="delete data/raw/<name>/<name>.zip after a clean extraction (VERI is untouched)")
    args = ap.parse_args()

    t0 = time.time()
    ensure_dirs()
    free_gb = shutil.disk_usage(ROOT).free / 1024**3
    print(f"Proje klasörü : {ROOT}")
    print(f"Boş disk alanı: {free_gb:.1f} GB")
    if free_gb < MIN_FREE_GB:
        print(f"UYARI: {MIN_FREE_GB} GB'den az boş yer var. Yer açın ya da --remove-zip-copy kullanın.")

    names = args.only or list(DATASETS)
    reports = []
    for name in names:
        try:
            reports.append(process(name, args.force, args.remove_zip_copy))
        except Exception as e:
            print(f"\n[{name}] HATA: {type(e).__name__}: {e}")
            reports.append({"dataset": name, "status": "error", "error": f"{type(e).__name__}: {e}"})

    # the summary file always covers all five datasets, also after a partial (--only) run
    by_name = {r["dataset"]: r for r in reports}
    all_reports = []
    for name in DATASETS:
        p = RAW / name / "DOGRULAMA_yerel.json"
        if name in by_name and by_name[name].get("status") != "ok":
            all_reports.append(by_name[name])
        elif p.exists():
            all_reports.append(json.loads(p.read_text(encoding="utf-8")))
        else:
            all_reports.append(by_name.get(name, {"dataset": name, "status": "yapılmadı"}))
    write_json(RESULTS / "faz0" / "veri_dogrulama.json", all_reports)
    log_experiment("faz0", "faz0_prepare_data.py", vars(args), time.time() - t0,
                   {r["dataset"]: r.get("status") for r in reports})

    print("\n" + "=" * 62)
    print(" ÖZET")
    print("=" * 62)
    for r in all_reports:
        print(f" {r['dataset']:<18} {r.get('status', '?'):<6} "
              f"{r.get('sha256_verified_members', '-')}/{r.get('manifest_entries', '-')} dosya doğrulandı"
              + (f"   [{r['error']}]" if r.get("error") else ""))
    print(f" Toplam süre: {(time.time() - t0) / 60:.1f} dk")
    print(" Ayrıntı: results\\faz0\\veri_dogrulama.json")
    if all(r.get("status") == "ok" for r in all_reports):
        print(" Beş veri setinin tamamı doğrulandı ve açıldı.")
    return 0 if all(r.get("status") == "ok" for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
