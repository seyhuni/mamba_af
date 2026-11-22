"""Faz 0 - step 1: verify that PyTorch sees the GPU and that it really computes.

Usage (from the project root):
    python src/faz0_check_gpu.py

Writes results/faz0/ortam.json and prints a short Turkish summary.
Exit code 0 = GPU usable, 1 = not usable (reason is printed).
"""
from __future__ import annotations

import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, ensure_dirs, log_experiment, set_seed, write_json  # noqa: E402


def nvidia_smi() -> dict:
    q = "name,driver_version,memory.total,memory.used,temperature.gpu"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True).stdout.strip()
        first = [x.strip() for x in out.splitlines()[0].split(",")]
        return dict(zip(q.split(","), first)) | {"gpu_count": len(out.splitlines())}
    except Exception as e:  # nvidia-smi missing or failing is itself a finding
        return {"error": f"{type(e).__name__}: {e}"}


def main() -> int:
    t0 = time.time()
    ensure_dirs()
    set_seed()
    info: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "nvidia_smi": nvidia_smi(),
    }
    ok = False
    try:
        import torch
    except ImportError as e:
        info["error"] = f"PyTorch içe aktarılamadı: {e}"
        write_json(RESULTS / "faz0" / "ortam.json", info)
        print("HATA:", info["error"])
        return 1

    info["torch"] = torch.__version__
    info["torch_cuda_build"] = torch.version.cuda
    info["cuda_available"] = bool(torch.cuda.is_available())

    if not info["cuda_available"]:
        info["error"] = ("torch.cuda.is_available() False döndü. Olası nedenler: CPU derlemesi "
                         "kurulmuş (torch sürümünde '+cpu' yazıyorsa), sürücü eski, ya da GPU yok.")
    else:
        dev = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["vram_gb"] = round(props.total_memory / 1024**3, 2)
        info["compute_capability"] = f"{props.major}.{props.minor}"
        info["arch_list"] = torch.cuda.get_arch_list()
        info["cudnn"] = torch.backends.cudnn.version()
        sm = f"sm_{props.major}{props.minor}"
        info["arch_supported_by_build"] = sm in info["arch_list"]
        try:
            # 1) correctness: GPU matmul must match CPU matmul
            a = torch.randn(1024, 1024)
            b = torch.randn(1024, 1024)
            ref = a @ b
            got = (a.to(dev) @ b.to(dev)).cpu()
            info["matmul_max_abs_err"] = float((ref - got).abs().max())
            info["matmul_ok"] = bool(torch.allclose(ref, got, rtol=1e-3, atol=1e-2))

            # 2) speed: 4096x4096 float32 matmul
            x = torch.randn(4096, 4096, device=dev)
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(10):
                y = x @ x
            torch.cuda.synchronize()
            info["matmul_4096_ms"] = round((time.time() - t) / 10 * 1000, 2)
            del x, y

            # 3) bf16 autocast: forward + backward through a small 1-D CNN
            net = torch.nn.Sequential(
                torch.nn.Conv1d(1, 32, 7, padding=3), torch.nn.GELU(),
                torch.nn.Conv1d(32, 32, 7, padding=3), torch.nn.GELU(),
                torch.nn.Conv1d(32, 1, 1)).to(dev)
            sig = torch.randn(8, 1, 6000, device=dev)
            try:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = net(sig).float().pow(2).mean()
                loss.backward()
                info["bf16_autocast_ok"] = bool(torch.isfinite(loss))
            except Exception as e:
                info["bf16_autocast_ok"] = False
                info["bf16_error"] = f"{type(e).__name__}: {e}"
            info["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            ok = info["matmul_ok"]
        except Exception as e:
            info["error"] = f"GPU üzerinde hesaplama başarısız: {type(e).__name__}: {e}"

    info["gpu_usable"] = ok
    write_json(RESULTS / "faz0" / "ortam.json", info)
    log_experiment("faz0", "faz0_check_gpu.py", {}, time.time() - t0,
                   {k: info.get(k) for k in ("gpu_name", "vram_gb", "torch", "torch_cuda_build",
                                             "gpu_usable", "bf16_autocast_ok", "matmul_4096_ms")})

    print("=" * 62)
    print(" ORTAM KONTROLÜ")
    print("=" * 62)
    print(f" Python            : {info['python']}")
    print(f" PyTorch           : {info['torch']}  (CUDA derlemesi: {info['torch_cuda_build']})")
    smi = info["nvidia_smi"]
    print(f" NVIDIA sürücüsü   : {smi.get('driver_version', smi.get('error'))}")
    print(f" CUDA kullanılabilir: {info['cuda_available']}")
    if info["cuda_available"]:
        print(f" GPU               : {info.get('gpu_name')}")
        print(f" VRAM              : {info.get('vram_gb')} GB")
        print(f" Mimari            : sm_{info.get('compute_capability', '').replace('.', '')} "
              f"(bu derlemede destekleniyor: {info.get('arch_supported_by_build')})")
        print(f" Matris çarpımı    : doğru={info.get('matmul_ok')}  "
              f"4096x4096 süresi={info.get('matmul_4096_ms')} ms")
        print(f" bf16 autocast     : {info.get('bf16_autocast_ok')}")
    if "error" in info:
        print(" HATA              :", info["error"])
    print("-" * 62)
    print(" SONUÇ:", "GPU KULLANIMA HAZIR" if ok else "GPU KULLANILAMIYOR - çıktıyı Claude'a gönderin")
    print(" Ayrıntı: results\\faz0\\ortam.json")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
