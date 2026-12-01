"""Read-only check of processor speed limiting (Windows event 37, "speed is being limited by system firmware").

    python src/tani_islemci.py

Measures the effective processor frequency when idle, with one busy core and with all cores busy (about one minute
in total), and reads the Windows power-plan limits. Nothing is changed. Output: results/tani/islemci_tani.txt.
Run it when no training is running, otherwise the numbers describe the training load instead.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS  # noqa: E402
from tani_sistem import ps, run  # noqa: E402

# language-independent WMI class (the performance-counter names are translated on a Turkish Windows)
SAMPLE = r"""
Get-CimInstance Win32_PerfFormattedData_Counters_ProcessorInformation |
  Where-Object { $_.Name -notmatch '_Total' } |
  ForEach-Object { '{0};{1};{2};{3};{4}' -f $_.Name, $_.ProcessorFrequency, $_.PercentProcessorPerformance, $_.PercentofMaximumFrequency, $_.PercentProcessorUtility }
"""

STATIC = r"""
'--- islemci'; Get-CimInstance Win32_Processor | Format-List Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed,CurrentClockSpeed,LoadPercentage
'--- BIOS'; Get-CimInstance Win32_BIOS | Format-List Manufacturer,SMBIOSBIOSVersion,ReleaseDate
'--- sanallastirma / Hyper-V'; Get-CimInstance Win32_ComputerSystem | Format-List HypervisorPresent
"""


def burn(seconds: float):
    end = time.time() + seconds
    x = 1.0001
    while time.time() < end:
        for _ in range(200000):
            x = x * 1.0000001 % 7.0


def sample() -> list[tuple[str, float, float, float, float]]:
    rows = []
    for line in ps(SAMPLE, 60).splitlines():
        p = line.strip().split(";")
        if len(p) == 5:
            try:
                rows.append((p[0], float(p[1]), float(p[2]), float(p[3]), float(p[4])))
            except ValueError:
                pass
    return rows


def describe(rows) -> str:
    if not rows:
        return "  (ölçüm okunamadı)"
    eff = sorted(((f * perf / 100.0, name, f, perf, util) for name, f, perf, _, util in rows), reverse=True)
    busy = [e for e in eff if e[4] >= 50] or eff[:1]
    out = [f"  çekirdek sayısı {len(rows)}; taban frekans {rows[0][1]:.0f} MHz",
           f"  meşgul çekirdek sayısı (kullanım >= %50): {sum(1 for e in eff if e[4] >= 50)}",
           f"  meşgul çekirdeklerde etkin frekans: en yüksek {busy[0][0]:.0f} MHz, en düşük {busy[-1][0]:.0f} MHz, "
           f"ortalama {sum(e[0] for e in busy) / len(busy):.0f} MHz",
           f"  performans yüzdesi (100 = taban frekans; üstü turbo): en yüksek {max(e[3] for e in eff):.0f}, "
           f"en düşük {min(e[3] for e in eff):.0f}"]
    return "\n".join(out)


def measure(n_proc: int, seconds: float, label: str) -> str:
    procs = [mp.Process(target=burn, args=(seconds,)) for _ in range(n_proc)]
    for p in procs:
        p.start()
    time.sleep(min(6.0, seconds / 2))
    a = sample()
    time.sleep(max(0.0, seconds - 16))
    b = sample() if seconds >= 20 else []
    for p in procs:
        p.join()
    return f"{label}\n ilk ölçüm:\n{describe(a)}" + (f"\n son ölçüm:\n{describe(b)}" if b else "")


def main() -> int:
    out_dir = RESULTS / "tani"
    out_dir.mkdir(parents=True, exist_ok=True)
    n = os.cpu_count() or 1
    print("İşlemci ölçülüyor (yaklaşık bir dakika; hiçbir ayar değiştirilmez)...")
    S = [("ZAMAN VE SİSTEM", f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n{platform.platform()}\nmantıksal işlemci: {n}"),
         ("İŞLEMCİ VE BIOS", ps(STATIC)),
         ("GÜÇ PLANI", run(["powercfg", "/getactivescheme"])),
         ("GÜÇ PLANI: EN YÜKSEK İŞLEMCİ DURUMU (AC değeri 0x64 = %100 olmalı)", run(["powercfg", "/query", "SCHEME_CURRENT", "SUB_PROCESSOR", "PROCTHROTTLEMAX"])),
         ("GÜÇ PLANI: EN DÜŞÜK İŞLEMCİ DURUMU", run(["powercfg", "/query", "SCHEME_CURRENT", "SUB_PROCESSOR", "PROCTHROTTLEMIN"])),
         ("BOŞTA", describe(sample())),
         ("TEK ÇEKİRDEK YÜK (12 sn)", measure(1, 12, "1 süreç")),
         (f"BÜTÜN ÇEKİRDEKLER YÜK (30 sn, {n} süreç)", measure(n, 30, f"{n} süreç")),
         ("YÜKTEN SONRA", describe(sample())),
         ("NASIL OKUNUR", "Etkin frekans = taban frekans x performans yüzdesi / 100. Tek çekirdek yükünde performans yüzdesi 100'ün "
          "belirgin üstüne çıkıyorsa turbo çalışıyor demektir. Bütün çekirdekler yükteyken ilk ölçümden son ölçüme belirgin düşüş "
          "ısı ya da güç sınırına işaret eder. Yük altında bile 100'ün altında kalıyorsa işlemci gerçekten kısılıyor demektir.")]
    text = "\n\n".join(f"{'=' * 100}\n{h}\n{'=' * 100}\n{b}" for h, b in S) + "\n"
    (out_dir / "islemci_tani.txt").write_text(text, encoding="utf-8")
    print(f"Yazıldı: {out_dir / 'islemci_tani.txt'}")
    print("Sohbete \"işlemci tanısı bitti\" yazın.")
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
