"""One-command Google Colab A100 runner for MGSC 673 Meme Mirror (Pose -> Display Meme).

Workflow:
  1. On your laptop (~2 minutes):
       python src/collect_poses.py
       zip -r poses.zip data/poses
     Upload `poses.zip` to Google Drive (e.g., MyDrive/MGSC673/poses.zip) or Colab.
  2. On Google Colab (A100 GPU):
       !python colab_run_a100.py --poses-zip /content/drive/MyDrive/MGSC673/poses.zip

What it runs automatically (~5-12 minutes on NVIDIA A100):
  1. Installs missing packages (`mediapipe`, `scikit-learn`, `opencv-python-headless`).
  2. Extracts `poses.zip` (if provided) and builds `manifest.csv`.
  3. Extracts 104-dim MediaPipe Face Blendshapes + Hand-to-Face features.
  4. Runs all 5 MGSC 673 experiments:
       - Exp 1: ResNet-50 (V5) vs. ResNet-18 (V5) vs. Landmark MLP vs. Landmark LSTM (T=8)
       - Exp 2: ResNet-50 Transfer Learning V2 / V3 / V4 / V5 (Transfer_Learning2.ipynb)
       - Exp 3: Webcam Data Augmentation Ablation (No Aug / Photo / Geo / Full)
       - Exp 4: MLP Learning Rate & LSTM Window Length (T=4, 8, 12)
       - Exp 5: 3-Seed Stability (mean +/- std)
  5. Generates all rubric figures (EDA, Architecture Diagrams, Loss/Acc Curves, 8x8 Confusion
     Matrices, Grad-CAM XAI, Landmark Feature Importance, Failure Gallery, Ablation Dashboard).
  6. Generates Step 5 Split-Screen Meme Mirror demo video + keyframe strip from held-out test split.
  7. Bundles results/, figures/, demo/, and best checkpoints into `mgsc673_meme_mirror_a100_outputs.zip`.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def ensure_dependencies() -> None:
    required = {
        "mediapipe": "mediapipe>=0.10.14",
        "cv2": "opencv-python-headless>=4.10",
        "sklearn": "scikit-learn>=1.5",
        "yaml": "pyyaml>=6.0",
    }
    to_install = []
    for mod, spec in required.items():
        try:
            __import__(mod)
        except ImportError:
            to_install.append(spec)
    if to_install:
        print(f"[Colab Setup] Installing: {to_install}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *to_install])


def extract_poses_zip(zip_path: Path, project_root: Path) -> None:
    """Unzip poses.zip cleanly into data/poses/ regardless of whether zip contains data/poses or train/val/test."""
    if not zip_path.exists():
        raise FileNotFoundError(f"poses zip not found: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if any(n.startswith("data/poses/") for n in names):
            zf.extractall(project_root)
        elif any(n.startswith("poses/") for n in names):
            zf.extractall(project_root / "data")
        else:
            target = project_root / "data" / "poses"
            target.mkdir(parents=True, exist_ok=True)
            zf.extractall(target)
    print(f"[Data] Extracted {zip_path.name} into data/poses/")


def package_outputs(zip_path: Path) -> Path:
    include_dirs = [PROJECT_ROOT / "results", PROJECT_ROOT / "demo"]
    weights = [
        PROJECT_ROOT / "runs" / "solution1_cnn" / "exp1_resnet50_V5" / "best_cnn.pth",
        PROJECT_ROOT / "runs" / "solution2_landmarks" / "exp1_landmarks_mlp" / "best_mlp.pth",
        PROJECT_ROOT / "runs" / "solution2_landmarks" / "exp1_landmarks_lstm_T8" / "best_lstm.pth",
    ]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for base in include_dirs:
            if base.exists():
                for p in sorted(base.rglob("*")):
                    if p.is_file():
                        zf.write(p, p.relative_to(PROJECT_ROOT))
        for wp in weights:
            if wp.exists():
                zf.write(wp, wp.relative_to(PROJECT_ROOT))
    print(f"[Package] Created {zip_path.name} ({zip_path.stat().st_size / (1024 * 1024):.1f} MB)")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MGSC 673 Meme Mirror A100 suite on Google Colab.")
    parser.add_argument("--poses-zip", type=Path, default=None, help="Path to poses.zip recorded via src/collect_poses.py.")
    parser.add_argument("--cnn-epochs", type=int, default=20)
    parser.add_argument("--lm-epochs", type=int, default=50)
    parser.add_argument("--cnn-batch", type=int, default=32)
    parser.add_argument("--copy-to-drive", type=Path, default=None, help="Optional Google Drive backup folder.")
    args = parser.parse_args()

    ensure_dependencies()

    from collect_poses import rebuild_manifest
    from config import POSES_DIR, device_summary, get_device
    from meme_mirror_app import run_offline_test_showcase
    from run_a100_suite import run_suite

    dev = get_device()
    print(f"[Colab A100 Runner] Accelerator: {device_summary(dev)}")
    if dev.type != "cuda":
        print("WARNING: CUDA GPU not detected! In Colab, go to Runtime -> Change runtime type -> A100 GPU.")

    if args.poses_zip is not None:
        extract_poses_zip(args.poses_zip, PROJECT_ROOT)

    if not (POSES_DIR / "manifest.csv").exists():
        if (POSES_DIR / "train").exists():
            rebuild_manifest(POSES_DIR)
        else:
            raise FileNotFoundError(
                "No webcam pose dataset found in data/poses/!\n"
                "Step 1: On your Mac, run `python src/collect_poses.py` (~2 min) and `zip -r poses.zip data/poses`.\n"
                "Step 2: Upload poses.zip to Colab/Drive and pass `--poses-zip /path/to/poses.zip`."
            )

    run_suite(
        poses_dir=POSES_DIR,
        cnn_epochs=args.cnn_epochs,
        lm_epochs=args.lm_epochs,
        cnn_batch=args.cnn_batch,
        force_reextract=True,
    )

    # Generate Step 5 split-screen Webcam | Matched Meme showcase (both MLP and CNN!)
    run_offline_test_showcase(poses_dir=POSES_DIR, backend="landmarks_mlp")

    zip_out = package_outputs(PROJECT_ROOT / "mgsc673_meme_mirror_a100_outputs.zip")
    if args.copy_to_drive is not None:
        args.copy_to_drive.mkdir(parents=True, exist_ok=True)
        shutil.copy2(zip_out, args.copy_to_drive / zip_out.name)
        print(f"[Drive] Copied archive to {args.copy_to_drive / zip_out.name}")


if __name__ == "__main__":
    main()
