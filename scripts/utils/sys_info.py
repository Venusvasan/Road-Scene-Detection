"""System hardware & runtime metadata helpers for honest benchmark reporting."""

from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict


def get_cpu_name() -> str:
    """Return a clean human-readable CPU model name across Windows/Linux/macOS."""
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                return " ".join(str(name).split())
        except Exception:
            pass
    elif sys_name == "Linux":
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            for line in cpuinfo.splitlines():
                if "model name" in line.lower():
                    return " ".join(line.split(":", 1)[1].split())
        except Exception:
            pass
    elif sys_name == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return out
        except Exception:
            pass

    return platform.processor() or f"{platform.machine()} CPU"


def get_gpu_name() -> str:
    """Return NVIDIA GPU model name if nvidia-smi is available, else 'None'."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if out:
            return out.splitlines()[0].strip()
    except Exception:
        pass
    return "None"


def get_hardware_summary() -> Dict[str, Any]:
    """Collect CPU, logical cores, RAM, GPU, OS, and Python version."""
    ram_gb = None
    try:
        import psutil

        ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        pass

    return {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": get_cpu_name(),
        "logical_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "gpu": get_gpu_name(),
    }


def get_model_size_mb(model_path: Path) -> float:
    """Return total size in MB of a model file (.pt/.engine/.onnx) or directory (OpenVINO)."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")
    if model_path.is_file():
        return round(model_path.stat().st_size / (1024 * 1024), 2)
    total = sum(p.stat().st_size for p in model_path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)
