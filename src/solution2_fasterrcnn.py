"""Solution 2: Two-Stage Object Detection via Fine-Tuned Faster R-CNN (ResNet-50 FPN v2, A100 Ready).

Course Alignment Audit (MGSC 673):
----------------------------------
[IN-COURSE]
- Lecture 9 (Object Detection): Two-stage R-CNN family architecture — Faster R-CNN
  (Region Proposal Network [RPN] + RoI Pooling/Align + CNN Box Classifier),
  explicitly contrasted in Lecture 9 against single-stage YOLO (speed vs. accuracy).
- Lecture 8 & Lab (`Transfer_Learning.ipynb`, `Transfer_Learning2.ipynb` Models V2-V5):
  Reuses a pretrained ResNet-50 backbone with configurable freezing depth:
    * trainable_backbone_layers=0 -> Pure Feature Extraction (Model V2)
    * trainable_backbone_layers=2 -> Unfreeze layer3 & layer4 (Model V5, default)
    * trainable_backbone_layers=5 -> Full Fine-Tuning (Model V3)
    * pretrained=False            -> From-Scratch control (Model V4)
- Lectures 4-6 & PyTorch Labs: Native PyTorch `Dataset`, `DataLoader` (shuffled train,
  unshuffled val), explicit 4-step training loop (`optimizer.zero_grad()`, `loss.backward()`,
  `optimizer.step()`), `optim.Adam` over `p.requires_grad`, `model.eval()` + `torch.no_grad()`,
  reproducibility seeding, and train/val loss tracking.

[OUT-OF-TEXTBOOK]
- Replacing `FastRCNNPredictor` on `torchvision.models.detection.fasterrcnn_resnet50_fpn_v2`
  (91 COCO classes -> 7 meme classes + 1 background class = 8 outputs).
- Feature Pyramid Network (FPN v2) & RoIAlign multi-scale proposals.
- Multi-task detection loss sum (`loss_classifier + loss_box_reg + loss_objectness +
  loss_rpn_box_reg`) + custom `collate_fn` for variable-length box dictionaries.
- A100 CUDA `bfloat16` Automatic Mixed Precision (`torch.amp.autocast`), gradient
  clipping (`clip_grad_norm_`), `CosineAnnealingLR`, and BatchNorm-frozen val loss.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from config import (
    DATA_DIR,
    IMAGE_SIZE,
    NUM_CLASSES,
    RESULTS_DIR,
    RUNS_DIR,
    default_num_workers,
    device_summary,
    get_device,
    is_cuda_bf16_supported,
    seed_everything,
    sync_device,
    to_rel_path,
)


class MemeDetectionDataset(Dataset):
    """[IN-COURSE: Lectures 4 & 6] Custom PyTorch Dataset loading YOLO-format meme frames
    into Faster R-CNN target dictionaries (class IDs shifted by +1 so 0 = __background__).
    """

    def __init__(self, split_dir: Path, split_name: str) -> None:
        self.img_dir = split_dir / "images" / split_name
        self.lbl_dir = split_dir / "labels" / split_name
        self.img_paths = sorted(self.img_dir.glob("*.jpg"))
        if not self.img_paths:
            raise FileNotFoundError(f"No .jpg images found in {self.img_dir}")

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img_path = self.img_paths[idx]
        lbl_path = self.lbl_dir / f"{img_path.stem}.txt"

        # [IN-COURSE: YOLO_image.ipynb] OpenCV loads BGR -> convert to RGB
        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        img_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

        boxes: List[List[float]] = []
        labels: List[int] = []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid, xc, yc, bw, bh = map(float, parts)
                x1 = max(0.0, (xc - bw / 2.0) * w)
                y1 = max(0.0, (yc - bh / 2.0) * h)
                x2 = min(float(w), (xc + bw / 2.0) * w)
                y2 = min(float(h), (yc + bh / 2.0) * h)
                if x2 - x1 > 2.0 and y2 - y1 > 2.0:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(int(cid) + 1)

        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.int64)
            area_t = (boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1])
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            area_t = torch.zeros((0,), dtype=torch.float32)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([idx]),
            "area": area_t,
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
        }
        return img_tensor, target


def detection_collate_fn(batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]):
    """[OUT-OF-TEXTBOOK] Object detection images have variable box counts per image."""
    return tuple(zip(*batch))


def build_fasterrcnn_model(
    num_meme_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    trainable_backbone_layers: int = 2,
    variant: str = "v2",
) -> torch.nn.Module:
    """Build Faster R-CNN with ResNet-50 FPN (v2 or v1) and configurable backbone unfreezing."""
    # [IN-COURSE: Transfer_Learning2.ipynb]
    # trainable_backbone_layers=0 (V2 frozen), 2 (V5 layer3+layer4), 5 (V3 full fine-tune).
    if variant == "v2":
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = fasterrcnn_resnet50_fpn_v2(
            weights=weights,
            weights_backbone=None,
            trainable_backbone_layers=trainable_backbone_layers if pretrained else 5,
            min_size=IMAGE_SIZE,
            max_size=IMAGE_SIZE,
        )
    else:
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
        model = fasterrcnn_resnet50_fpn(
            weights=weights,
            weights_backbone=None,
            trainable_backbone_layers=trainable_backbone_layers if pretrained else 5,
            min_size=IMAGE_SIZE,
            max_size=IMAGE_SIZE,
        )

    # [OUT-OF-TEXTBOOK] Swap 91-class COCO head for (num_meme_classes + 1 background) predictor.
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_meme_classes + 1)
    return model


def _autocast_ctx(device: torch.device):
    """[OUT-OF-TEXTBOOK] Enable native bfloat16 AMP on A100/Ampere CUDA GPUs."""
    if is_cuda_bf16_supported(device):
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _compute_val_loss(model: torch.nn.Module, val_loader: DataLoader, device: torch.device) -> Dict[str, float]:
    """[OUT-OF-TEXTBOOK] Compute multi-task validation loss with frozen BatchNorm running stats."""
    model.train()
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.modules.batchnorm._BatchNorm)):
            m.eval()

    totals = {"loss": 0.0, "loss_cls": 0.0, "loss_box": 0.0, "loss_rpn": 0.0}
    n_batches = 0
    with torch.no_grad():
        for images, targets in val_loader:
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
            with _autocast_ctx(device):
                loss_dict = model(images, targets)
                total_loss = sum(loss for loss in loss_dict.values())
            totals["loss"] += float(total_loss.item())
            totals["loss_cls"] += float(loss_dict.get("loss_classifier", torch.tensor(0.0)).item())
            totals["loss_box"] += float(loss_dict.get("loss_box_reg", torch.tensor(0.0)).item())
            totals["loss_rpn"] += float(
                loss_dict.get("loss_objectness", torch.tensor(0.0)).item()
                + loss_dict.get("loss_rpn_box_reg", torch.tensor(0.0)).item()
            )
            n_batches += 1

    return {k: v / max(1, n_batches) for k, v in totals.items()}


def train_fasterrcnn(
    data_dir: Path = DATA_DIR,
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 2e-4,
    trainable_backbone_layers: int = 2,
    pretrained: bool = True,
    variant: str = "v2",
    seed: int = 42,
    run_name: str = "fasterrcnn_r50v2_L2",
    out_json: Optional[Path] = None,
    workers: Optional[int] = None,
) -> Dict[str, object]:
    """Train Faster R-CNN (ResNet-50 FPN v2/v1) via native PyTorch loop with A100 bf16 support."""
    seed_everything(seed)
    device = get_device()
    n_workers = default_num_workers(device) if workers is None else workers
    pin_mem = device.type == "cuda"

    # [IN-COURSE: Lecture 6 DataLoader] Shuffle train each epoch; keep val deterministic.
    train_ds = MemeDetectionDataset(data_dir, "train")
    val_ds = MemeDetectionDataset(data_dir, "val")
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=detection_collate_fn,
        num_workers=n_workers,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=detection_collate_fn,
        num_workers=n_workers,
        pin_memory=pin_mem,
    )

    model = build_fasterrcnn_model(
        NUM_CLASSES,
        pretrained=pretrained,
        trainable_backbone_layers=trainable_backbone_layers,
        variant=variant,
    ).to(device)

    # [IN-COURSE: Transfer_Learning2.ipynb] Pass only trainable (unfrozen) parameters to Adam!
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)

    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    run_dir = RUNS_DIR / "solution2_fasterrcnn" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_weights = run_dir / "best_fasterrcnn.pth"

    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_loss = tr_cls = tr_box = tr_rpn = 0.0
        n_batches = 0

        for images, targets in train_loader:
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

            # [IN-COURSE: Lecture 4-5 Standard 4-Step PyTorch Training Loop]
            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(device):
                loss_dict = model(images, targets)
                loss = sum(v for v in loss_dict.values())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
            optimizer.step()

            tr_loss += float(loss.item())
            tr_cls += float(loss_dict.get("loss_classifier", torch.tensor(0.0)).item())
            tr_box += float(loss_dict.get("loss_box_reg", torch.tensor(0.0)).item())
            tr_rpn += float(
                loss_dict.get("loss_objectness", torch.tensor(0.0)).item()
                + loss_dict.get("loss_rpn_box_reg", torch.tensor(0.0)).item()
            )
            n_batches += 1

        scheduler.step()
        val_metrics = _compute_val_loss(model, val_loader, device)
        ep_dt = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": tr_loss / max(1, n_batches),
            "val_loss": val_metrics["loss"],
            "train_cls_loss": tr_cls / max(1, n_batches),
            "train_box_loss": tr_box / max(1, n_batches),
            "train_rpn_loss": tr_rpn / max(1, n_batches),
            "val_cls_loss": val_metrics["loss_cls"],
            "val_box_loss": val_metrics["loss_box"],
            "val_rpn_loss": val_metrics["loss_rpn"],
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_seconds": round(ep_dt, 2),
        }
        history.append(row)
        print(
            f"[Solution 2 - {run_name}] Epoch {epoch:02d}/{epochs} | "
            f"train_loss={row['train_loss']:.4f} | val_loss={row['val_loss']:.4f} | {ep_dt:.1f}s"
        )

        if row["val_loss"] < best_val_loss:
            best_val_loss = row["val_loss"]
            torch.save(model.state_dict(), best_weights)

    train_seconds = time.perf_counter() - t0
    model_size_mb = best_weights.stat().st_size / (1024 * 1024)

    summary = {
        "solution": f"Two-Stage Faster R-CNN ResNet-50 FPN {variant} ({run_name})",
        "architecture": f"Faster R-CNN ResNet-50 FPN {variant} (trainable_backbone_layers={trainable_backbone_layers}, pretrained={pretrained})",
        "variant": variant,
        "pretrained": pretrained,
        "trainable_backbone_layers": trainable_backbone_layers,
        "bf16_amp": is_cuda_bf16_supported(device),
        "seed": seed,
        "best_weights": to_rel_path(best_weights),
        "device": device_summary(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "train_seconds": round(train_seconds, 2),
        "total_params": int(total_params),
        "trainable_params": int(trainable_count),
        "model_size_mb": round(model_size_mb, 2),
        "best_val_loss": round(best_val_loss, 4),
        "history": history,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = out_json or (RESULTS_DIR / "solution2_fasterrcnn_train.json")
    save_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Solution 2 - {run_name}] Done in {train_seconds:.1f}s | best weights: {to_rel_path(best_weights)}")
    return summary


def predict_fasterrcnn(
    weights_path: Path,
    image_paths: List[Path],
    device: Optional[torch.device] = None,
    conf: float = 0.01,
    variant: str = "v2",
) -> tuple[List[Dict[str, np.ndarray]], List[float]]:
    """Run inference on image_paths, returning standardized detections & synchronized latencies (ms)."""
    dev = device or get_device()
    model = build_fasterrcnn_model(NUM_CLASSES, pretrained=False, variant=variant)
    model.load_state_dict(torch.load(weights_path, map_location=dev, weights_only=True))
    model.to(dev)
    # [IN-COURSE: Lecture 4-5] Always switch to eval() + no_grad() for inference!
    model.eval()

    tensors = []
    for p in image_paths:
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)

    with torch.no_grad():
        for wt in tensors[: min(5, len(tensors))]:
            with _autocast_ctx(dev):
                _ = model([wt.to(dev)])
    sync_device(dev)

    predictions: List[Dict[str, np.ndarray]] = []
    latencies_ms: List[float] = []

    with torch.no_grad():
        for t in tensors:
            t0 = time.perf_counter()
            with _autocast_ctx(dev):
                out = model([t.to(dev)])[0]
            sync_device(dev)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            scores = out["scores"].float().cpu().numpy().astype(np.float32)
            keep = scores >= conf
            boxes = out["boxes"].float().cpu().numpy().astype(np.float32)[keep]
            scores = scores[keep]
            labels = (out["labels"].cpu().numpy().astype(np.int64)[keep]) - 1
            valid = labels >= 0

            predictions.append(
                {
                    "boxes": boxes[valid],
                    "scores": scores[valid],
                    "labels": labels[valid],
                }
            )
    return predictions, latencies_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Solution 2: Two-stage Faster R-CNN (ResNet-50 FPN v2/v1).")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16, help="Use 16 on A100, 4 on laptop MPS.")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--trainable-backbone-layers", type=int, default=2, choices=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--variant", choices=["v2", "v1"], default="v2")
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="fasterrcnn_r50v2_L2")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    train_fasterrcnn(
        data_dir=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        trainable_backbone_layers=args.trainable_backbone_layers,
        pretrained=not args.from_scratch,
        variant=args.variant,
        seed=args.seed,
        run_name=args.run_name,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
