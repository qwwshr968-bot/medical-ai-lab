"""Runtime diagnostics shared by Streamlit and the environment report."""
import platform
import shutil
import sqlite3
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import psutil

from .core import ROOT


def run(args: list[str], timeout: int = 5) -> str | None:
    try:
        return subprocess.check_output(args, text=True, encoding="utf-8", errors="replace",
                                       stderr=subprocess.STDOUT, timeout=timeout).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def packages() -> list[dict]:
    return sorted([{"package": dist.metadata["Name"], "version": dist.version}
                   for dist in metadata.distributions()], key=lambda item: item["package"].lower())


def diagnostics() -> dict:
    memory = psutil.virtual_memory()
    disk = shutil.disk_usage(ROOT)
    return {
        "python": platform.python_version(),
        "isolated_venv": sys.prefix != sys.base_prefix,
        "os": platform.platform(),
        "cpu_physical": psutil.cpu_count(logical=False),
        "cpu_logical": psutil.cpu_count(),
        "ram_gib": round(memory.total / 1024**3, 2),
        "ram_available_gib": round(memory.available / 1024**3, 2),
        "project_disk_free_gib": round(disk.free / 1024**3, 2),
        "sqlite": sqlite3.sqlite_version,
        "git": run(["git", "--version"]),
        "gpu": run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,"
                    "utilization.gpu", "--format=csv"]),
        "python_executable": str(Path(sys.executable)),
        "base_executable": str(Path(sys._base_executable)),
    }
