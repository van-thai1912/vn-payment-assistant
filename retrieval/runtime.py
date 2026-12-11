"""Device, memory, git and version facts for index manifests and experiment reports.

The module keeps its own VN_TZ: the Kaggle job must not import ingestion.extract (PyMuPDF).
"""

from __future__ import annotations

import gc
import importlib.metadata
import os
import platform
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VN_TZ = timezone(timedelta(hours=7))  # Asia/Saigon

PACKAGES = (
    "llama-index-core",
    "llama-index-vector-stores-faiss",
    "faiss-cpu",
    "sentence-transformers",
    "transformers",
    "tokenizers",
    "huggingface-hub",
    "torch",
    "rank-bm25",
    "pyvi",
    "numpy",
    "scikit-learn",
    "pydantic",
)


def now_vn() -> datetime:
    return datetime.now(VN_TZ)


def stamp(moment: datetime | None = None) -> str:
    """'20261212-093000', for file names."""
    return (moment or now_vn()).strftime("%Y%m%d-%H%M%S")


def pick_device(requested: str | None = None) -> str:
    """'cuda' when torch sees a GPU, else 'cpu'; an explicit request wins."""
    if requested and requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def device_report(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "device": device,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch
    except ImportError:
        info["torch"] = None
        return info
    info["torch"] = torch.__version__
    info["torch_threads"] = torch.get_num_threads()
    info["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
    return info


def memory_mb() -> dict[str, float | None]:
    """This process's resident memory now and at its peak, in MB (peak: the Windows peak working
    set, or ru_maxrss elsewhere). On a GPU, also the peak memory torch allocated."""
    out: dict[str, float | None] = {"rss_mb": None, "peak_mb": None}
    try:
        import psutil

        info = psutil.Process().memory_info()
        out["rss_mb"] = round(info.rss / 2**20, 1)
        peak = getattr(info, "peak_wset", None)
        if peak:
            out["peak_mb"] = round(peak / 2**20, 1)
    except ImportError:
        pass
    if out["peak_mb"] is None:
        try:
            import resource

            maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            out["peak_mb"] = round(maxrss / (2**20 if sys.platform == "darwin" else 2**10), 1)
        except ImportError:
            pass
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        out["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return out


def release_memory() -> None:
    """Collect garbage and give cached GPU memory back after a model is dropped."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def git_info(root: Path = ROOT) -> dict[str, Any]:
    """Current commit and whether tracked files have uncommitted changes."""

    def run(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, timeout=10, check=True
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def hf_revision(repo_id: str) -> str | None:
    """The commit of a Hugging Face model in the local cache (its snapshot folder name)."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    path = try_to_load_from_cache(repo_id, "config.json")
    if not isinstance(path, str):
        return None
    parts = Path(path).parts
    return parts[parts.index("snapshots") + 1] if "snapshots" in parts else None


def package_versions(names: tuple[str, ...] = PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions
