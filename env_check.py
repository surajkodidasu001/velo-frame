"""
Run this FIRST on Kaggle/Colab, before anything else.
Confirms GPU, CUDA, and FastVideo are actually available so you don't burn
session time discovering a broken environment three cells deep.

Usage (in a Kaggle/Colab cell):
    !python env_check.py
"""
import subprocess
import sys


def check_gpu():
    print("=" * 60)
    print("GPU / CUDA check")
    print("=" * 60)
    try:
        import torch
    except ImportError:
        print("[FAIL] torch is not installed.")
        return False

    print(f"torch version:       {torch.__version__}")
    print(f"CUDA available:      {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("[FAIL] No CUDA GPU visible. On Kaggle: Settings -> Accelerator -> GPU.")
        return False

    device_name = torch.cuda.get_device_name(0)
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU device:           {device_name}")
    print(f"Total VRAM:            {total_mem_gb:.1f} GB")

    if total_mem_gb < 14:
        print(
            "[WARN] Under ~14GB VRAM detected. FastWan2.1-1.3B needs CPU offload "
            "enabled (see baseline_benchmark.py) to fit comfortably."
        )
    return True


def check_fastvideo():
    print("=" * 60)
    print("FastVideo check")
    print("=" * 60)
    try:
        import fastvideo  # noqa: F401

        print("[OK] fastvideo importable.")
        return True
    except ImportError:
        print("[FAIL] fastvideo not installed. Run: pip install fastvideo")
        return False


def check_disk_space():
    print("=" * 60)
    print("Disk space check (model weights are several GB)")
    print("=" * 60)
    result = subprocess.run(["df", "-h", "/"], capture_output=True, text=True)
    print(result.stdout)


if __name__ == "__main__":
    ok = True
    ok &= check_gpu()
    ok &= check_fastvideo()
    check_disk_space()

    print("=" * 60)
    if ok:
        print("[OK] Environment looks ready. Proceed to baseline_benchmark.py")
    else:
        print("[FAIL] Fix the issues above before running the benchmark.")
        sys.exit(1)
