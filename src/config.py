"""Shared configuration for Meme Mirror (Webcam Face/Hand Pose -> Display Matching Meme).

Course alignment:
- [IN-COURSE: MGSC 673 Lecture 5 & Feedforward_version4.ipynb] Deterministic
  seeding across Python, NumPy, and PyTorch for reproducible experiments.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEMES_DIR = PROJECT_ROOT / "Memes"
POSES_DIR = PROJECT_ROOT / "data" / "poses"
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
MODELS_CACHE_DIR = PROJECT_ROOT / "data" / "mediapipe_models"
DEMO_DIR = PROJECT_ROOT / "demo"
RUNS_DIR = PROJECT_ROOT / "runs"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# ImageNet standard resolution used in MGSC 673 Transfer_Learning.ipynb / Transfer_Learning2.ipynb
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# 8 target pose classes: 0 = neutral + 1..7 corresponding to the 7 meme photos in Memes/
POSE_CLASSES: List[Dict[str, object]] = [
    {
        "id": 0,
        "slug": "neutral",
        "display_name": "Neutral",
        "filename": None,
        "pose_prompt": "Relaxed normal coding posture, neutral expression, hands down",
        "ide_action": None,
        "hotkey": [],
    },
    {
        "id": 1,
        "slug": "roll_safe",
        "display_name": "Roll Safe",
        "filename": "black-guy-pointing-at-head.png",
        "pose_prompt": "Point index finger to your temple with a knowing smirk",
        "ide_action": "Run Test Suite",
        "hotkey": ["command", "shift", "t"],
    },
    {
        "id": 2,
        "slug": "woman_yelling_cat",
        "display_name": "Woman Yelling at a Cat",
        "filename": "cat.webp",
        "pose_prompt": "Point finger forward/sideways aggressively with wide yelling mouth",
        "ide_action": "Format Document",
        "hotkey": ["shift", "option", "f"],
    },
    {
        "id": 3,
        "slug": "clarkson",
        "display_name": "Jeremy Clarkson",
        "filename": "clarkson.jpg",
        "pose_prompt": "Wide-open shocked grimace mouth, squinted eyes, leaning back",
        "ide_action": "Run / Build",
        "hotkey": ["f5"],
    },
    {
        "id": 4,
        "slug": "eminem_throwing",
        "display_name": "Eminem Throwing",
        "filename": "eminem.jpeg",
        "pose_prompt": "Extend one open hand straight toward the webcam with serious stare",
        "ide_action": "Toggle Terminal",
        "hotkey": ["ctrl", "`"],
    },
    {
        "id": 5,
        "slug": "angry_bird_ear",
        "display_name": "Angry Bird Ear",
        "filename": "red-angry-bird.webp",
        "pose_prompt": "Cup one hand behind your ear (listening pose) and lean in",
        "ide_action": "Quick Open",
        "hotkey": ["command", "p"],
    },
    {
        "id": 6,
        "slug": "disintegrating_emoji",
        "display_name": "Disintegrating Emoji",
        "filename": "shock.webp",
        "pose_prompt": "Raise both open hands up beside face, eyes squeezed shut, screaming mouth",
        "ide_action": "Stop Debug",
        "hotkey": ["shift", "f5"],
    },
    {
        "id": 7,
        "slug": "shocked_black_guy",
        "display_name": "Shocked Black Guy",
        "filename": "shocked-black-guy.jpg",
        "pose_prompt": "Put both hands on sides/back of your head, eyes wide open, jaw dropped",
        "ide_action": "Undo Last Action",
        "hotkey": ["command", "z"],
    },
]

CLASS_NAMES: List[str] = [str(c["slug"]) for c in POSE_CLASSES]
DISPLAY_NAMES: List[str] = [str(c["display_name"]) for c in POSE_CLASSES]
NUM_CLASSES: int = len(POSE_CLASSES)
SLUG_TO_ID: Dict[str, int] = {str(c["slug"]): int(c["id"]) for c in POSE_CLASSES}


def meme_image_path(class_id: int) -> Optional[Path]:
    """Return path to the display meme photo for class_id (None for neutral)."""
    fname = POSE_CLASSES[class_id]["filename"]
    return (MEMES_DIR / str(fname)) if fname else None


def seed_everything(seed: int = 42) -> None:
    """[IN-COURSE: MGSC 673 Lecture 5 & Feedforward_version4.ipynb]"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Select fastest accelerator (CUDA A100 > Apple Silicon MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def is_cuda_bf16_supported(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_bf16_supported()


def default_num_workers(device: torch.device) -> int:
    return min(4, os.cpu_count() or 2) if device.type == "cuda" else 0


def device_summary(device: torch.device) -> str:
    if device.type == "cuda":
        name = torch.cuda.get_device_name(0)
        gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return f"CUDA ({name}, {gb:.1f} GB VRAM)"
    if device.type == "mps":
        return "MPS (Apple Silicon)"
    return "CPU"


def to_rel_path(path: Path | str) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)
