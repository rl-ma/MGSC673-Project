"""Shared project configuration, class definitions, and hardware/reproducibility utilities.

Course alignment:
- [IN-COURSE: MGSC 673 Lecture 5 & Feedforward_version4.ipynb] Deterministic
  seeding across Python, NumPy, and PyTorch for reproducible experiments.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEMES_DIR = PROJECT_ROOT / "Memes"
DATA_DIR = PROJECT_ROOT / "data" / "synthetic"
REAL_DATA_DIR = PROJECT_ROOT / "data" / "real_webcam"
BG_DIR = PROJECT_ROOT / "data" / "backgrounds"
DEMO_DIR = PROJECT_ROOT / "demo"
RUNS_DIR = PROJECT_ROOT / "runs"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

IMAGE_SIZE = 640

# Exact 7 meme templates present in Memes/ (ordered deterministically for class IDs 0..6).
# For Faster R-CNN (Solution 2), class ID 0 is reserved for __background__, so meme
# class IDs are shifted by +1 (1..7) internally and mapped back to 0..6 at evaluation.
MEME_CLASSES: List[Dict[str, object]] = [
    {
        "id": 0,
        "slug": "roll_safe",
        "display_name": "Roll Safe",
        "filename": "black-guy-pointing-at-head.png",
        "ide_action": "Run Test Suite",
        "hotkey": ["command", "shift", "t"],
    },
    {
        "id": 1,
        "slug": "woman_yelling_cat",
        "display_name": "Woman Yelling at a Cat",
        "filename": "cat.webp",
        "ide_action": "Format Document",
        "hotkey": ["shift", "option", "f"],
    },
    {
        "id": 2,
        "slug": "clarkson",
        "display_name": "Jeremy Clarkson",
        "filename": "clarkson.jpg",
        "ide_action": "Run / Build Fast",
        "hotkey": ["f5"],
    },
    {
        "id": 3,
        "slug": "eminem_throwing",
        "display_name": "Eminem Throwing",
        "filename": "eminem.jpeg",
        "ide_action": "Toggle Terminal",
        "hotkey": ["ctrl", "`"],
    },
    {
        "id": 4,
        "slug": "angry_bird_ear",
        "display_name": "Angry Bird Ear",
        "filename": "red-angry-bird.webp",
        "ide_action": "Quick Open / Search",
        "hotkey": ["command", "p"],
    },
    {
        "id": 5,
        "slug": "disintegrating_emoji",
        "display_name": "Disintegrating Emoji",
        "filename": "shock.webp",
        "ide_action": "Stop / Abort Debug",
        "hotkey": ["shift", "f5"],
    },
    {
        "id": 6,
        "slug": "shocked_black_guy",
        "display_name": "Shocked Black Guy",
        "filename": "shocked-black-guy.jpg",
        "ide_action": "Undo Last Action",
        "hotkey": ["command", "z"],
    },
]

CLASS_NAMES: List[str] = [str(c["slug"]) for c in MEME_CLASSES]
DISPLAY_NAMES: List[str] = [str(c["display_name"]) for c in MEME_CLASSES]
NUM_CLASSES: int = len(MEME_CLASSES)


def seed_everything(seed: int = 42) -> None:
    """[IN-COURSE: MGSC 673 Lecture 5 & Feedforward_version4.ipynb]
    Fix random seeds across Python, NumPy, and PyTorch to eliminate run-to-run variance.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Select the fastest available accelerator (CUDA A100 > Apple Silicon MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    """Synchronize GPU streams for accurate inference latency measurements."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def is_cuda_bf16_supported(device: torch.device) -> bool:
    """Return True on Ampere+ NVIDIA GPUs (e.g., A100) supporting native bfloat16."""
    return device.type == "cuda" and torch.cuda.is_bf16_supported()


def default_num_workers(device: torch.device) -> int:
    """Use parallel DataLoader workers on Linux/CUDA A100; 0 on macOS MPS to avoid fork overhead."""
    if device.type == "cuda":
        return min(4, os.cpu_count() or 2)
    return 0


def device_summary(device: torch.device) -> str:
    """Human-readable accelerator string for benchmark reports."""
    if device.type == "cuda":
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return f"CUDA ({name}, {vram_gb:.1f} GB VRAM)"
    if device.type == "mps":
        return "MPS (Apple Silicon)"
    return "CPU"


def to_rel_path(path: Path | str) -> str:
    """Convert paths inside PROJECT_ROOT to portable project-relative POSIX strings."""
    p = Path(path).resolve()
    try:
        return p.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)
