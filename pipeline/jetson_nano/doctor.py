"""Read-only Jetson Nano / Orin Nano checks, compatible with host Python 3.6."""

import argparse
import glob
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess


def read(path):
    try:
        return Path(path).read_text().replace("\x00", "").strip()
    except OSError:
        return ""


def board_family(model, l4t):
    name = model.lower()
    release = re.search(r"\bR(\d+)\b", l4t)
    major = release.group(1) if release else ""
    if "orin nano" in name:
        return "Orin Nano", major in ("35", "36")
    if "jetson nano" in name and "orin" not in name:
        return "P3450", major == "32"
    return "unknown", False


def probe_fp16():
    result = {"cuda_available": False, "fp16_matmul": False, "onnxruntime_providers": []}
    try:
        import onnxruntime as ort
        result["onnxruntime_version"] = ort.__version__
        result["onnxruntime_providers"] = ort.get_available_providers()
        result["onnxruntime_cuda"] = "CUDAExecutionProvider" in result["onnxruntime_providers"]
    except (ImportError, OSError, RuntimeError) as error:
        result["onnxruntime_error"] = str(error)
    try:
        import torch
        result.update(torch_version=torch.__version__, cuda_version=torch.version.cuda,
                      cuda_available=torch.cuda.is_available())
        if result["cuda_available"]:
            result.update(device=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0))
            x = torch.ones((16, 16), device="cuda", dtype=torch.float16)
            product = x @ x
            result["fp16_matmul"] = product.dtype == torch.float16 and (product == 16).all().item()
    except (ImportError, OSError, RuntimeError) as error:
        result["error"] = str(error)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--require-fp16", action="store_true", help="Run a CUDA FP16 matmul and require success")
    args = parser.parse_args()
    model = read("/proc/device-tree/model") or read("/run/jetson-info/model")
    l4t = read("/etc/nv_tegra_release")
    memory = {}
    for line in read("/proc/meminfo").splitlines():
        key, _, value = line.partition(":")
        if key in ("MemTotal", "MemAvailable", "SwapTotal"):
            memory[key] = value.strip()
    docker = {"executable": bool(shutil.which("docker")), "server": None}
    if docker["executable"]:
        try:
            result = subprocess.run(
                ["docker", "version", "--format", "{{.Server.Version}}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                timeout=10,
            )
            if result.returncode == 0:
                docker["server"] = result.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    board, compatible = board_family(model, l4t)
    gpu = probe_fp16() if board == "Orin Nano" or args.require_fp16 else None
    report = {
        "model": model or "not_detected",
        "target_board": board, "l4t_compatible": compatible,
        "architecture": platform.machine(),
        "l4t": l4t or "not_detected",
        "memory": memory,
        "free_disk_gib": round(shutil.disk_usage(str(Path.cwd())).free / 1024 ** 3, 2),
        "docker": docker,
        "camera_nodes": glob.glob("/dev/video*"),
        "nano_detected": board != "unknown",
        "pytorch": gpu,
        "hardware_inference_verified": False,
    }
    print(json.dumps(report, indent=2))
    if args.strict and not (compatible and platform.machine() == "aarch64" and
                            (board != "P3450" or docker["server"])):
        raise SystemExit("Expected Orin Nano on R35/R36 or original Nano on R32 with Docker access.")
    if args.require_fp16 and not gpu["fp16_matmul"]:
        raise SystemExit("CUDA FP16 matmul failed in this Python environment.")


if __name__ == "__main__":
    main()
