"""Solution 1: Single-Stage End-to-End Object Detection via Fine-Tuned YOLOv11 (n/s/m, A100 Ready).

Course Alignment Audit (MGSC 673):
----------------------------------
[IN-COURSE]
- Lecture 9 (Object Detection): YOLO single-stage, single-pass CNN architecture
  predicting bounding boxes, confidence scores, and class probabilities in one
  forward pass, followed by Non-Max Suppression (NMS).
- Lab (`YOLO_image.ipynb`, `YOLO_video.ipynb`): Uses `ultralytics.YOLO` (exact lab
  checkpoint: `yolo11s.pt`) with OpenCV frame I/O.
- Lecture 8 & `Transfer_Learning2.ipynb`: Supports COCO transfer learning, frozen-backbone
  feature extraction (`freeze=10`), full fine-tuning, and from-scratch control (`yolo11n.yaml`).
- Lectures 5-6: Reproducibility seeding (`seed`), LR/optimizer/batch-size ablations,
  and train vs. validation loss tracking for overfitting diagnostics.

[OUT-OF-TEXTBOOK]
- Supervised custom fine-tuning (`model.train(data=..., ...)`) on YOLO-format labels.
- Anchor-free CIoU + Distribution Focal Loss (DFL), AdamW, cosine LR decay, and
  online Mosaic/HSV/affine augmentations (with `fliplr=0.0` to preserve meme layout/text).
- Optional Transformer comparison (`rtdetr-l.pt`) via Ultralytics `RTDETR`.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from ultralytics import RTDETR, YOLO

from config import (
    DATA_DIR,
    IMAGE_SIZE,
    RESULTS_DIR,
    RUNS_DIR,
    default_num_workers,
    device_summary,
    get_device,
    seed_everything,
    sync_device,
    to_rel_path,
)


def _ultralytics_device_str(device: torch.device) -> str:
    if device.type == "cuda":
        return "0"
    if device.type == "mps":
        return "mps"
    return "cpu"


def _load_ultralytics_model(model_spec: str):
    """Instantiate YOLO or RT-DETR depending on model_spec string."""
    if "rtdetr" in model_spec.lower():
        return RTDETR(model_spec)
    return YOLO(model_spec)


def train_yolo(
    data_yaml: Path = DATA_DIR / "data.yaml",
    base_weights: str = "yolo11s.pt",
    epochs: int = 30,
    batch_size: int = 32,
    lr0: float = 1e-3,
    optimizer: str = "AdamW",
    freeze: Optional[int] = None,
    use_yolo_aug: bool = True,
    seed: int = 42,
    run_name: str = "yolo11s_memes",
    out_json: Optional[Path] = None,
    workers: Optional[int] = None,
) -> Dict[str, object]:
    """Train or fine-tune a YOLOv11 (or RT-DETR) detector and record portable JSON metrics."""
    seed_everything(seed)
    device = get_device()
    dev_str = _ultralytics_device_str(device)
    n_workers = default_num_workers(device) if workers is None else workers

    run_project = RUNS_DIR / "solution1_yolo"
    from_scratch = base_weights.endswith(".yaml")

    # [IN-COURSE: YOLO_image.ipynb] Load pretrained Ultralytics model (or .yaml for from-scratch control).
    model = _load_ultralytics_model(base_weights)

    aug_kwargs = (
        {
            "fliplr": 0.0,   # [OUT-OF-TEXTBOOK] Preserve left-right meme semantics & text!
            "flipud": 0.0,
            "mosaic": 0.5,
            "degrees": 10.0,
            "hsv_h": 0.015,
            "hsv_s": 0.4,
            "hsv_v": 0.3,
            "scale": 0.5,
            "translate": 0.1,
            "erasing": 0.2,
        }
        if use_yolo_aug
        else {
            "fliplr": 0.0,
            "flipud": 0.0,
            "mosaic": 0.0,
            "degrees": 0.0,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "scale": 0.0,
            "translate": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
        }
    )

    t0 = time.perf_counter()
    # [OUT-OF-TEXTBOOK] Supervised Ultralytics training loop with cosine LR and optional layer freezing.
    model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=IMAGE_SIZE,
        batch=batch_size,
        lr0=lr0,
        optimizer=optimizer,
        cos_lr=True,
        pretrained=not from_scratch,
        freeze=freeze,
        seed=seed,
        deterministic=True,
        amp=(device.type == "cuda"),
        device=dev_str,
        project=str(run_project.resolve()),
        name=run_name,
        exist_ok=True,
        patience=20,
        workers=n_workers,
        verbose=False,
        **aug_kwargs,
    )
    train_seconds = time.perf_counter() - t0

    run_dir = run_project / run_name
    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.exists():
        best_weights = run_dir / "weights" / "last.pt"

    history: List[Dict[str, float]] = []
    results_csv = run_dir / "results.csv"
    if results_csv.exists():
        with results_csv.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                clean = {k.strip(): float(v.strip()) for k, v in row.items() if k and v.strip()}
                train_total = (
                    clean.get("train/box_loss", 0.0)
                    + clean.get("train/cls_loss", 0.0)
                    + clean.get("train/dfl_loss", 0.0)
                    + clean.get("train/giou_loss", 0.0)
                    + clean.get("train/l1_loss", 0.0)
                )
                val_total = (
                    clean.get("val/box_loss", 0.0)
                    + clean.get("val/cls_loss", 0.0)
                    + clean.get("val/dfl_loss", 0.0)
                    + clean.get("val/giou_loss", 0.0)
                    + clean.get("val/l1_loss", 0.0)
                )
                history.append(
                    {
                        "epoch": int(clean.get("epoch", len(history) + 1)),
                        "train_loss": train_total,
                        "val_loss": val_total,
                        "train_box_loss": clean.get("train/box_loss", clean.get("train/giou_loss", 0.0)),
                        "train_cls_loss": clean.get("train/cls_loss", 0.0),
                        "val_box_loss": clean.get("val/box_loss", clean.get("val/giou_loss", 0.0)),
                        "val_cls_loss": clean.get("val/cls_loss", 0.0),
                        "val_map50": clean.get("metrics/mAP50(B)", 0.0),
                        "val_map50_95": clean.get("metrics/mAP50-95(B)", 0.0),
                    }
                )

    best_model = _load_ultralytics_model(str(best_weights))
    total_params = sum(p.numel() for p in best_model.model.parameters())
    model_size_mb = best_weights.stat().st_size / (1024 * 1024)

    summary = {
        "solution": f"Single-Stage {base_weights} ({run_name})",
        "architecture": f"{base_weights} (Ultralytics {'RT-DETR' if 'rtdetr' in base_weights.lower() else 'Single-Stage CNN + NMS'})",
        "base_weights": base_weights,
        "from_scratch": from_scratch,
        "freeze": freeze,
        "use_yolo_aug": use_yolo_aug,
        "optimizer": optimizer,
        "seed": seed,
        "best_weights": to_rel_path(best_weights),
        "device": device_summary(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr0": lr0,
        "train_seconds": round(train_seconds, 2),
        "total_params": int(total_params),
        "model_size_mb": round(model_size_mb, 2),
        "history": history,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = out_json or (RESULTS_DIR / "solution1_yolo_train.json")
    save_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Solution 1 - {run_name}] Done in {train_seconds:.1f}s | best weights: {to_rel_path(best_weights)}")
    return summary


def predict_yolo(
    weights_path: Path,
    image_paths: List[Path],
    device: Optional[torch.device] = None,
    conf: float = 0.01,
    iou: float = 0.45,
) -> tuple[List[Dict[str, np.ndarray]], List[float]]:
    """Run inference on image_paths, returning standardized detections & synchronized latencies (ms)."""
    dev = device or get_device()
    dev_str = _ultralytics_device_str(dev)
    model = _load_ultralytics_model(str(weights_path))

    # Preload images in BGR so timing isolates model forward + NMS latency from disk I/O
    frames = [cv2.imread(str(p)) for p in image_paths]

    for w_img in frames[: min(5, len(frames))]:
        _ = model.predict(w_img, imgsz=IMAGE_SIZE, conf=conf, iou=iou, device=dev_str, verbose=False)
    sync_device(dev)

    predictions: List[Dict[str, np.ndarray]] = []
    latencies_ms: List[float] = []

    for frame in frames:
        t0 = time.perf_counter()
        res = model.predict(frame, imgsz=IMAGE_SIZE, conf=conf, iou=iou, device=dev_str, verbose=False)[0]
        sync_device(dev)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if res.boxes is None or len(res.boxes) == 0:
            predictions.append(
                {
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "scores": np.zeros((0,), dtype=np.float32),
                    "labels": np.zeros((0,), dtype=np.int64),
                }
            )
        else:
            predictions.append(
                {
                    "boxes": res.boxes.xyxy.cpu().numpy().astype(np.float32),
                    "scores": res.boxes.conf.cpu().numpy().astype(np.float32),
                    "labels": res.boxes.cls.cpu().numpy().astype(np.int64),
                }
            )
    return predictions, latencies_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Solution 1: Fine-tuned YOLOv11 (or RT-DETR).")
    parser.add_argument("--data", type=Path, default=DATA_DIR / "data.yaml")
    parser.add_argument("--weights", type=str, default="yolo11s.pt", help="e.g. yolo11n.pt, yolo11s.pt, yolo11n.yaml, rtdetr-l.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--freeze", type=int, default=None, help="Freeze first N layers (e.g., 10 for feature extraction).")
    parser.add_argument("--no-yolo-aug", action="store_true", help="Disable Ultralytics online augmentations for ablation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="yolo11s_memes")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    train_yolo(
        data_yaml=args.data,
        base_weights=args.weights,
        epochs=args.epochs,
        batch_size=args.batch,
        lr0=args.lr,
        optimizer=args.optimizer,
        freeze=args.freeze,
        use_yolo_aug=not args.no_yolo_aug,
        seed=args.seed,
        run_name=args.run_name,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
