"""Solution 1: End-to-End Image Transfer Learning (ResNet-50 / ResNet-18 + Grad-CAM XAI).

Course Alignment Audit (MGSC 673):
----------------------------------
[IN-COURSE]
- Lecture 8 & Labs (`Transfer_Learning.ipynb`, `Transfer_Learning2.ipynb` Models V2-V5,
  Assignment 3): Pretrained ResNet-50 / ResNet-18 with ImageNet normalization
  (`Resize(224, 224)`, `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) and
  configurable transfer learning strategy:
    * V2_frozen:  Freeze all pretrained layers; train only replaced `fc` head (Feature Extraction)
    * V5_partial: Freeze early generic layers (`conv1`..`layer2`); unfreeze `layer3`, `layer4`, `fc`
    * V3_full:    Unfreeze all layers (Full Fine-Tuning)
    * V4_scratch: Random weights (`weights=None`) control
- Lectures 4-6: PyTorch `Dataset`, `DataLoader`, 4-step training loop, `CrossEntropyLoss`,
  `Adam` filtering `p.requires_grad`, `model.eval()` + `torch.no_grad()`, train/val curves.
- Lecture 11 (Explainable AI / XAI): Visual explanations inspecting which pixels drove each prediction.

[OUT-OF-TEXTBOOK]
- Online webcam data augmentations (`ColorJitter`, `RandomAffine`, `RandomHorizontalFlip`,
  `GaussianBlur`, `RandomErasing`) with ablation flag `--aug-mode`.
- A100 CUDA `bfloat16` Automatic Mixed Precision, `CosineAnnealingLR`, label smoothing (`0.05`).
- Grad-CAM spatial heatmap overlays hooked onto `layer4[-1]` to audit background shortcut bias.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from config import (
    DISPLAY_NAMES,
    FIGURES_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    NUM_CLASSES,
    POSES_DIR,
    PROJECT_ROOT,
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


def build_transforms(aug_mode: str = "full", is_train: bool = True) -> transforms.Compose:
    """[IN-COURSE: Transfer_Learning.ipynb] Standard ImageNet preprocessing + optional [OUT-OF-TEXTBOOK] augs."""
    if not is_train or aug_mode == "none":
        return transforms.Compose(
            [
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    ops: List[object] = [transforms.Resize((IMG_SIZE, IMG_SIZE))]
    if aug_mode in ("full", "geo_only"):
        # Left/right hand mirroring is valid for human poses (e.g., pointing with either hand)
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
        ops.append(transforms.RandomAffine(degrees=14, translate=(0.08, 0.08), scale=(0.86, 1.14)))
    if aug_mode in ("full", "photo_only"):
        ops.append(transforms.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.25, hue=0.04))
        ops.append(transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.25))

    ops.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    if aug_mode in ("full", "geo_only"):
        ops.append(transforms.RandomErasing(p=0.20, scale=(0.02, 0.12)))
    return transforms.Compose(ops)


class PoseImageDataset(Dataset):
    """[IN-COURSE: Lecture 6] PyTorch Dataset reading labeled pose frames from manifest.csv."""

    def __init__(self, poses_dir: Path, split: str, transform: transforms.Compose) -> None:
        manifest = poses_dir / "manifest.csv"
        if not manifest.exists():
            raise FileNotFoundError(f"Missing {manifest}. Run `python src/collect_poses.py` first!")
        self.samples: List[Tuple[Path, int, str]] = []
        with manifest.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] == split:
                    self.samples.append((PROJECT_ROOT / row["rel_path"], int(row["class_id"]), row["rel_path"]))
        if not self.samples:
            raise ValueError(f"No samples found for split='{split}' in {manifest}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        p, label, _ = self.samples[idx]
        img = Image.open(p).convert("RGB")
        return self.transform(img), label


def build_cnn_model(
    backbone: str = "resnet50",
    mode: str = "V5_partial",
    num_classes: int = NUM_CLASSES,
    dropout: float = 0.3,
) -> nn.Module:
    """Build ResNet-50 or ResNet-18 following MGSC 673 Transfer_Learning2.ipynb (Models V2-V5)."""
    from_scratch = mode == "V4_scratch"

    if backbone == "resnet50":
        weights = None if from_scratch else models.ResNet50_Weights.IMAGENET1K_V2
        model = models.resnet50(weights=weights)
    elif backbone == "resnet18":
        weights = None if from_scratch else models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    # [IN-COURSE: Transfer_Learning2.ipynb] Configure layer freezing per MGSC 673 ablation
    if mode == "V2_frozen":
        for p in model.parameters():
            p.requires_grad = False
    elif mode == "V5_partial":
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(("layer3", "layer4", "fc"))
    elif mode in ("V3_full", "V4_scratch"):
        for p in model.parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Unsupported transfer mode: {mode}")

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def _autocast_ctx(device: torch.device):
    if is_cuda_bf16_supported(device):
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def train_cnn(
    poses_dir: Path = POSES_DIR,
    backbone: str = "resnet50",
    mode: str = "V5_partial",
    aug_mode: str = "full",
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 3e-4,
    seed: int = 42,
    run_name: str = "resnet50_V5_partial",
    out_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Train Solution 1 CNN and save best validation-accuracy checkpoint + loss/accuracy history."""
    seed_everything(seed)
    device = get_device()
    n_workers = default_num_workers(device)
    pin_mem = device.type == "cuda"

    train_ds = PoseImageDataset(poses_dir, "train", build_transforms(aug_mode, is_train=True))
    val_ds = PoseImageDataset(poses_dir, "val", build_transforms("none", is_train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=n_workers, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=n_workers, pin_memory=pin_mem)

    model = build_cnn_model(backbone=backbone, mode=mode, num_classes=NUM_CLASSES).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)

    # [IN-COURSE: Lectures 4-5] CrossEntropyLoss + Adam over trainable parameters
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    run_dir = RUNS_DIR / "solution1_cnn" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_weights = run_dir / "best_cnn.pth"

    history: List[Dict[str, float]] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0

        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(device):
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            tr_loss += float(loss.item()) * len(y)
            tr_correct += int((logits.argmax(dim=1) == y).sum().item())
            tr_total += len(y)

        scheduler.step()

        # Validation pass ([IN-COURSE: model.eval() + torch.no_grad()])
        model.eval()
        va_loss = 0.0
        va_correct = 0
        va_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with _autocast_ctx(device):
                    logits = model(x)
                    loss = criterion(logits, y)
                va_loss += float(loss.item()) * len(y)
                va_correct += int((logits.argmax(dim=1) == y).sum().item())
                va_total += len(y)

        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss / max(1, tr_total), 4),
            "val_loss": round(va_loss / max(1, va_total), 4),
            "train_acc": round(tr_correct / max(1, tr_total), 4),
            "val_acc": round(va_correct / max(1, va_total), 4),
        }
        history.append(row)

        if row["val_acc"] > best_val_acc or (row["val_acc"] == best_val_acc and row["val_loss"] < best_val_loss):
            best_val_acc = row["val_acc"]
            best_val_loss = row["val_loss"]
            torch.save({"state_dict": model.state_dict(), "backbone": backbone, "mode": mode}, best_weights)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"[Solution 1 - {run_name}] Ep {epoch:02d}/{epochs} | "
                f"tr_loss={row['train_loss']:.4f} acc={row['train_acc']:.3f} | "
                f"val_loss={row['val_loss']:.4f} acc={row['val_acc']:.3f}"
            )

    train_seconds = time.perf_counter() - t0
    summary = {
        "solution": f"Solution 1: {backbone} ({mode}, aug={aug_mode})",
        "backbone": backbone,
        "mode": mode,
        "aug_mode": aug_mode,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "device": device_summary(device),
        "bf16_amp": is_cuda_bf16_supported(device),
        "best_weights": to_rel_path(best_weights),
        "train_seconds": round(train_seconds, 2),
        "total_params": int(total_params),
        "trainable_params": int(trainable_count),
        "model_size_mb": round(best_weights.stat().st_size / (1024 * 1024), 2),
        "best_val_acc": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
        "history": history,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = out_json or (RESULTS_DIR / "solution1_cnn_train.json")
    save_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def predict_cnn(
    weights_path: Path,
    poses_dir: Path = POSES_DIR,
    split: str = "test",
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[float]]:
    """Evaluate CNN on a split, returning (y_true, y_pred, probs, rel_paths, latencies_ms)."""
    dev = device or get_device()
    ckpt = torch.load(weights_path, map_location=dev, weights_only=True)
    model = build_cnn_model(backbone=ckpt["backbone"], mode="V4_scratch", num_classes=NUM_CLASSES)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev).eval()

    ds = PoseImageDataset(poses_dir, split, build_transforms("none", is_train=False))
    tensors = [ds[i][0] for i in range(len(ds))]
    y_true = np.array([ds.samples[i][1] for i in range(len(ds))], dtype=np.int64)
    rel_paths = [ds.samples[i][2] for i in range(len(ds))]

    # Warmup
    with torch.no_grad():
        for t in tensors[: min(5, len(tensors))]:
            _ = model(t.unsqueeze(0).to(dev))
    sync_device(dev)

    probs_list: List[np.ndarray] = []
    latencies_ms: List[float] = []
    with torch.no_grad():
        for t in tensors:
            t0 = time.perf_counter()
            with _autocast_ctx(dev):
                logits = model(t.unsqueeze(0).to(dev))
            sync_device(dev)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            p = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()
            probs_list.append(p)

    probs = np.stack(probs_list, axis=0)
    y_pred = probs.argmax(axis=1)
    return y_true, y_pred, probs, rel_paths, latencies_ms


def generate_gradcam_grid(
    weights_path: Path,
    poses_dir: Path = POSES_DIR,
    split: str = "test",
    out_path: Path = FIGURES_DIR / "gradcam_explainability.png",
) -> None:
    """[OUT-OF-TEXTBOOK / IN-COURSE Lecture 11 XAI]
    Compute Grad-CAM spatial heatmaps on `layer4[-1]` for one test example per pose class,
    verifying whether ResNet-50 focuses on the user's face & hand gestures rather than background!
    """
    dev = get_device()
    ckpt = torch.load(weights_path, map_location=dev, weights_only=True)
    model = build_cnn_model(backbone=ckpt["backbone"], mode="V4_scratch", num_classes=NUM_CLASSES)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev).eval()

    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    target_layer = model.layer4[-1]
    h_fwd = target_layer.register_forward_hook(lambda _m, _i, o: activations.append(o.detach()))
    h_bwd = target_layer.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0].detach()))

    tf = build_transforms("none", is_train=False)
    ds = PoseImageDataset(poses_dir, split, tf)

    # Pick one representative sample per class (0..7)
    chosen_per_class: Dict[int, Path] = {}
    for p, cid, _ in ds.samples:
        if cid not in chosen_per_class:
            chosen_per_class[cid] = p

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6))
    try:
        for cid, ax in enumerate(axes.flat):
            if cid not in chosen_per_class:
                ax.axis("off")
                continue
            img_p = chosen_per_class[cid]
            pil = Image.open(img_p).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
            x = tf(pil).unsqueeze(0).to(dev)

            activations.clear()
            gradients.clear()
            model.zero_grad()
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[0]
            pred_c = int(probs.argmax().item())
            conf = float(probs[pred_c].item())
            logits[0, pred_c].backward()

            act = activations[0][0]            # (C, H, W)
            grad = gradients[0][0]             # (C, H, W)
            weights_c = grad.mean(dim=(1, 2))  # Global average pooled channel weights
            cam = torch.relu((weights_c[:, None, None] * act).sum(dim=0)).cpu().numpy()
            cam = cam / (cam.max() + 1e-8)
            cam_resized = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))

            heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            blended = (0.58 * np.array(pil) + 0.42 * heatmap_rgb).astype(np.uint8)

            ax.imshow(blended)
            ok_tag = "OK" if pred_c == cid else "MISS"
            ax.set_title(
                f"GT: {DISPLAY_NAMES[cid]}\nPred: {DISPLAY_NAMES[pred_c]} ({conf:.2f}) [{ok_tag}]",
                fontsize=8.5,
                fontweight="bold",
                color="#15803d" if pred_c == cid else "#dc2626",
            )
            ax.axis("off")
    finally:
        h_fwd.remove()
        h_bwd.remove()

    fig.suptitle("Solution 1 (ResNet-50) Grad-CAM Explainability — Where Does the CNN Look? (Lecture 11 XAI)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Solution 1: ResNet-50/18 Transfer Learning for Pose -> Meme.")
    parser.add_argument("--poses-dir", type=Path, default=POSES_DIR)
    parser.add_argument("--backbone", choices=["resnet50", "resnet18"], default="resnet50")
    parser.add_argument("--mode", choices=["V2_frozen", "V5_partial", "V3_full", "V4_scratch"], default="V5_partial")
    parser.add_argument("--aug-mode", choices=["full", "none", "photo_only", "geo_only"], default="full")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="resnet50_V5_partial")
    args = parser.parse_args()

    summary = train_cnn(
        poses_dir=args.poses_dir,
        backbone=args.backbone,
        mode=args.mode,
        aug_mode=args.aug_mode,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        seed=args.seed,
        run_name=args.run_name,
    )
    generate_gradcam_grid(PROJECT_ROOT / str(summary["best_weights"]), poses_dir=args.poses_dir)


if __name__ == "__main__":
    main()
