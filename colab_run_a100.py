"""One-command Google Colab A100 runner for the full MGSC 673 Meme-Driven IDE suite.

Usage inside a Google Colab (A100 GPU) cell:
    !python colab_run_a100.py --use-coco-bg

What it does end-to-end (~15-25 min on NVIDIA A100 40GB/80GB):
  1. Verifies NVIDIA CUDA A100 GPU & installs any missing Python dependencies.
  2. Downloads COCO val2017 (~780 MB, 5,000 real photos) as realistic desk/room backgrounds.
  3. Generates 2,000 train / 400 val / 400 hard test scenes + augmentation ablation splits + OBB labels.
  4. Runs all 5 MGSC 673 experiments (Architecture/Scale, Transfer Learning/Freezing,
     Data Augmentation Ablation, Batch Size & LR Sensitivity, 3-Seed Stability).
  5. Generates all rubric figures (EDA, Architecture Diagrams, Loss Curves, 8x8 Confusion
     Matrices, PR Curves, Confidence Sweep, Failure Gallery, Condition Breakdown, Ablation Dashboard).
  6. Runs Step 5 offline video demo (uses demo/webcam_demo.mp4 if uploaded, else synthetic demo).
  7. Packages results/, figures/, trained best weights, and demo outputs into
     `mgsc673_a100_outputs.zip` ready to download back to your Mac!
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def ensure_dependencies() -> None:
    """Install lightweight missing dependencies in Google Colab without touching Colab's PyTorch/CUDA."""
    required = {
        "ultralytics": "ultralytics>=8.3",
        "cv2": "opencv-python-headless>=4.10",
        "yaml": "pyyaml>=6.0",
        "scipy": "scipy>=1.13",
    }
    to_install = []
    for mod, spec in required.items():
        try:
            __import__(mod)
        except ImportError:
            to_install.append(spec)
    if to_install:
        print(f"[Colab Setup] Installing missing packages: {to_install}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *to_install])


def package_outputs(zip_path: Path) -> Path:
    """Bundle results, figures, trained best weights, and demo outputs into one downloadable archive."""
    include_paths = [
        PROJECT_ROOT / "results",
        PROJECT_ROOT / "demo",
    ]
    # Also include the two primary best checkpoints for local laptop webcam inference
    weight_candidates = [
        PROJECT_ROOT / "runs" / "solution1_yolo" / "exp1_yolo11s" / "weights" / "best.pt",
        PROJECT_ROOT / "runs" / "solution1_yolo" / "exp1_yolo11n" / "weights" / "best.pt",
        PROJECT_ROOT / "runs" / "solution2_fasterrcnn" / "exp1_frcnn_r50v2_L2" / "best_fasterrcnn.pth",
    ]

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for base in include_paths:
            if not base.exists():
                continue
            for p in sorted(base.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(PROJECT_ROOT))
        for wp in weight_candidates:
            if wp.exists():
                zf.write(wp, wp.relative_to(PROJECT_ROOT))

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[Package] Created {zip_path.name} ({size_mb:.1f} MB) ready for download.")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full MGSC 673 A100 suite on Google Colab.")
    parser.add_argument("--use-coco-bg", action="store_true", default=True, help="Use COCO val2017 real backgrounds (default: True).")
    parser.add_argument("--no-coco-bg", dest="use_coco_bg", action="store_false", help="Skip COCO download and use procedural backgrounds.")
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--val", type=int, default=400)
    parser.add_argument("--test", type=int, default=400)
    parser.add_argument("--yolo-epochs", type=int, default=35)
    parser.add_argument("--frcnn-epochs", type=int, default=12)
    parser.add_argument("--include-rtdetr", action="store_true", help="Also train/benchmark RT-DETR-L Transformer.")
    parser.add_argument("--fast-smoke", action="store_true", help="Tiny smoke test (2 epochs).")
    parser.add_argument("--copy-to-drive", type=Path, default=None, help="Optional Google Drive dir (e.g., /content/drive/MyDrive/MGSC673).")
    args = parser.parse_args()

    ensure_dependencies()

    from config import DEMO_DIR, REAL_DATA_DIR, RESULTS_DIR, device_summary, get_device
    from benchmark import run_primary_benchmark
    from realtime_meme_ide import create_synthetic_demo_video, process_video_offline
    from run_a100_suite import run_suite

    dev = get_device()
    print(f"[Colab A100 Runner] Accelerator: {device_summary(dev)}")
    if dev.type != "cuda":
        print("WARNING: CUDA GPU not detected! In Colab, go to Runtime -> Change runtime type -> A100 GPU.")

    # 1. Run full 5-experiment A100 ablation suite + primary benchmark & figures
    run_suite(
        use_coco_bg=args.use_coco_bg,
        n_train=args.train,
        n_val=args.val,
        n_test=args.test,
        yolo_epochs=args.yolo_epochs,
        frcnn_epochs=args.frcnn_epochs,
        yolo_batch=32,
        frcnn_batch=16,
        include_rtdetr=args.include_rtdetr,
        fast_smoke=args.fast_smoke,
    )

    # 2. Run Step 5 offline video demo (real webcam clip if present, else synthetic demo)
    real_demo = DEMO_DIR / "webcam_demo.mp4"
    demo_vid = real_demo if real_demo.exists() else create_synthetic_demo_video()
    process_video_offline(
        video_path=demo_vid,
        output_video=DEMO_DIR / "meme_ide_annotated_demo.mp4",
        backend="yolo",
        conf_thresh=0.65,
        hold_frames=5,
        cooldown_sec=2.0,
    )

    # 3. Optional evaluation on real laptop-webcam test split if uploaded
    if (REAL_DATA_DIR / "images" / "test").exists() and list((REAL_DATA_DIR / "images" / "test").glob("*.jpg")):
        print("\n[Real Webcam Split] Running sim-to-real test evaluation...")
        run_primary_benchmark(data_dir=REAL_DATA_DIR, conf=0.50, split="test")

    # 4. Zip all outputs for easy download (and optionally copy to Google Drive)
    zip_out = package_outputs(PROJECT_ROOT / "mgsc673_a100_outputs.zip")
    if args.copy_to_drive is not None:
        args.copy_to_drive.mkdir(parents=True, exist_ok=True)
        shutil.copy2(zip_out, args.copy_to_drive / zip_out.name)
        print(f"[Drive] Copied archive to {args.copy_to_drive / zip_out.name}")


if __name__ == "__main__":
    main()
