"""Read-only system check after unexpected shutdowns: what Windows recorded, and the state of the machine.

    python src/tani_sistem.py

Collects, without changing anything: shutdown / crash / power / hardware-error / low-memory events of the last
days from the Windows event log, memory and page-file sizes, power-plan sleep settings, GPU temperature limits and
current state, and whether crash dumps exist. Output: results/tani/sistem_tani.txt (the file can be read by Claude).
Some items need administrator rights; when they are refused the report says so and continues.
"""
from __future__ import annotations

import base64
import datetime as dt
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS  # noqa: E402

DAYS = 12

EVENTS = r"""
$start = (Get-Date).AddDays(-%d)
$groups = @(41,6008,1074,1076,1001,109,42,107,12,13,6005,6006), @(4101,153,14,17,18,19,20,46,47,1,86,125,37,2004,161,51,7,11,129)
$all = @()
foreach ($g in $groups) {
  try { $all += Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=$start; Id=$g} -ErrorAction Stop }
  catch { 'sorgu notu: ' + $_.Exception.Message }
}
$all | Where-Object { $_.Id -ne 1 -or $_.ProviderName -match 'Power-Troubleshooter' } |
  Sort-Object TimeCreated | Select-Object -Last 500 | ForEach-Object {
    $m = ($_.Message -replace '\s+',' ')
    if ($m.Length -gt 260) { $m = $m.Substring(0,260) }
    $p = ''
    if ($_.Id -eq 41 -or $_.ProviderName -match 'WHEA') { $p = ' | props=' + (($_.Properties | ForEach-Object { $_.Value }) -join ',') }
    '{0:yyyy-MM-dd HH:mm:ss} | {1,5} | {2} | {3}{4}' -f $_.TimeCreated, $_.Id, $_.ProviderName, $m, $p
  }
'olay sayisi: ' + $all.Count
""" % DAYS

APP_EVENTS = r"""
$start = (Get-Date).AddDays(-%d)
try {
  Get-WinEvent -FilterHashtable @{LogName='Application'; StartTime=$start; Id=1000,1001,1002,1005} -ErrorAction Stop |
    Where-Object { $_.Message -match 'python|nvidia|nvlddmkm|torch|cudnn|BlueScreen|LiveKernelEvent' } |
    Sort-Object TimeCreated | Select-Object -Last 80 | ForEach-Object {
      $m = ($_.Message -replace '\s+',' ')
      if ($m.Length -gt 300) { $m = $m.Substring(0,300) }
      '{0:yyyy-MM-dd HH:mm:ss} | {1,5} | {2} | {3}' -f $_.TimeCreated, $_.Id, $_.ProviderName, $m
    }
} catch { 'sorgu notu: ' + $_.Exception.Message }
""" % DAYS

HARDWARE = r"""
'--- bilgisayar'; Get-CimInstance Win32_ComputerSystem | Format-List Manufacturer,Model,TotalPhysicalMemory
'--- anakart'; Get-CimInstance Win32_BaseBoard | Format-List Manufacturer,Product
'--- islemci'; Get-CimInstance Win32_Processor | Format-List Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed
'--- bellek modulleri'; Get-CimInstance Win32_PhysicalMemory | Format-Table Capacity,Speed,Manufacturer,PartNumber -AutoSize
'--- isletim sistemi (KB cinsinden bellek)'; Get-CimInstance Win32_OperatingSystem | Format-List Caption,Version,LastBootUpTime,TotalVisibleMemorySize,FreePhysicalMemory,TotalVirtualMemorySize,FreeVirtualMemory
'--- sayfa dosyasi (MB)'; Get-CimInstance Win32_PageFileUsage | Format-List Name,AllocatedBaseSize,CurrentUsage,PeakUsage
'--- sayfa dosyasi ayari'; Get-CimInstance Win32_PageFileSetting | Format-List Name,InitialSize,MaximumSize
'--- ekran kartlari'; Get-CimInstance Win32_VideoController | Format-List Name,DriverVersion,DriverDate
'--- diskler (GB)'; Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' | ForEach-Object { '{0}  bos {1:N1} / {2:N1}' -f $_.DeviceID, ($_.FreeSpace/1GB), ($_.Size/1GB) }
'--- ACPI sicaklik bolgeleri (yonetici hakki isteyebilir; 0.1 Kelvin)'
try { Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature -ErrorAction Stop | Format-Table InstanceName,CurrentTemperature,CriticalTripPoint -AutoSize } catch { 'okunamadi: ' + $_.Exception.Message }
"""

DUMPS = r"""
'--- C:\Windows\Minidump'
try { Get-ChildItem C:\Windows\Minidump -ErrorAction Stop | Sort-Object LastWriteTime | ForEach-Object { '{0:yyyy-MM-dd HH:mm:ss}  {1}  {2:N0} bayt' -f $_.LastWriteTime, $_.Name, $_.Length } } catch { 'okunamadi ya da yok: ' + $_.Exception.Message }
'--- C:\Windows\MEMORY.DMP'
try { Get-Item C:\Windows\MEMORY.DMP -ErrorAction Stop | ForEach-Object { '{0:yyyy-MM-dd HH:mm:ss}  {1:N0} bayt' -f $_.LastWriteTime, $_.Length } } catch { 'okunamadi ya da yok' }
'--- LiveKernelReports'
try { Get-ChildItem C:\Windows\LiveKernelReports -Recurse -File -ErrorAction Stop | Sort-Object LastWriteTime | Select-Object -Last 15 | ForEach-Object { '{0:yyyy-MM-dd HH:mm:ss}  {1}' -f $_.LastWriteTime, $_.FullName } } catch { 'okunamadi ya da yok' }
'--- kullanici cokme dokumleri'
try { Get-ChildItem "$env:LOCALAPPDATA\CrashDumps" -ErrorAction Stop | Sort-Object LastWriteTime | Select-Object -Last 15 | ForEach-Object { '{0:yyyy-MM-dd HH:mm:ss}  {1}' -f $_.LastWriteTime, $_.Name } } catch { 'yok' }
"""


def run(cmd: list[str], timeout: int = 120) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
        out = r.stdout + (b"\n[stderr] " + r.stderr if r.stderr.strip() else b"")
        for enc in ("utf-8", "cp1254", "cp857", "latin-1"):
            try:
                return out.decode(enc).strip() or "(çıktı yok)"
            except UnicodeDecodeError:
                continue
        return out.decode("utf-8", errors="replace")
    except FileNotFoundError:
        return f"(komut bulunamadı: {cmd[0]})"
    except subprocess.TimeoutExpired:
        return f"(zaman aşımı: {timeout} sn)"
    except Exception as e:                                       # never fail: this is a diagnostic
        return f"(çalıştırılamadı: {type(e).__name__}: {e})"


def ps(script: str, timeout: int = 180) -> str:
    pre = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $ProgressPreference='SilentlyContinue';\n"
    enc = base64.b64encode((pre + script).encode("utf-16-le")).decode("ascii")
    return run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", enc], timeout)


def main() -> int:
    out_dir = RESULTS / "tani"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "sistem_tani.txt"
    S: list[tuple[str, str]] = []
    print("Sistem bilgileri toplanıyor (bir iki dakika sürebilir; hiçbir şey değiştirilmez)...")
    S.append(("ZAMAN VE SİSTEM", f"{dt.datetime.now().astimezone().isoformat(timespec='seconds')}\n{platform.platform()}\nPython {platform.python_version()}"))
    S.append((f"SİSTEM OLAY GÜNLÜĞÜ, SON {DAYS} GÜN (kapanma, çökme, güç, donanım hatası, düşük bellek, ekran kartı sürücüsü)\n"
              "41 = beklenmedik yeniden başlama (props: ilk değer hata kodu, 0 ise güç kesilmesi/donma); 6008 = beklenmedik kapanma; "
              "1074 = istenmiş kapanma; 1001 = mavi ekran kaydı; 2004 = düşük sanal bellek; 4101/153/14 = ekran kartı sürücüsü; "
              "17-20, 46, 47 = donanım hatası (WHEA); 42/107 = uyku/uyanma; 12/13 = açılış/kapanış", ps(EVENTS)))
    S.append((f"UYGULAMA OLAY GÜNLÜĞÜ, SON {DAYS} GÜN (python / nvidia / mavi ekran)", ps(APP_EVENTS)))
    S.append(("DONANIM VE BELLEK", ps(HARDWARE)))
    S.append(("ÇÖKME DÖKÜMLERİ", ps(DUMPS)))
    S.append(("GÜÇ PLANI", run(["powercfg", "/getactivescheme"])))
    S.append(("KULLANILABİLİR UYKU DURUMLARI", run(["powercfg", "/a"])))
    S.append(("UYKU AYARLARI (saniye; AC = prizde)", run(["powercfg", "/query", "SCHEME_CURRENT", "SUB_SLEEP"])))
    S.append(("SON UYANMA NEDENİ", run(["powercfg", "/lastwake"])))
    S.append(("NVIDIA-SMI", run(["nvidia-smi"])))
    S.append(("EKRAN KARTI SICAKLIK VE GÜÇ SINIRLARI", run(["nvidia-smi", "-q", "-d", "TEMPERATURE,POWER,MEMORY"])))
    S.append(("EKRAN KARTINI KULLANAN SÜREÇLER", run(["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv"])))
    try:
        import torch
        t = f"torch {torch.__version__}, CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}, kullanılabilir: {torch.cuda.is_available()}"
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            t += f"\n{torch.cuda.get_device_name(0)}: {free / 1024**3:.1f} GB boş / {total / 1024**3:.1f} GB"
    except Exception as e:
        t = f"(torch okunamadı: {type(e).__name__}: {e})"
    S.append(("PYTORCH", t))
    text = "\n\n".join(f"{'=' * 100}\n{h}\n{'=' * 100}\n{b}" for h, b in S) + "\n"
    path.write_text(text, encoding="utf-8")
    print(f"Yazıldı: {path}  ({len(text):,} karakter)")
    print("Sohbete \"tanı bitti\" yazın.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
