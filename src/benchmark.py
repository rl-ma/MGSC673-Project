"""Unified Benchmark Harness & Diagnostic Plot Suite (MGSC 673 — A100 & Laptop Ready).

[OUT-OF-TEXTBOOK: COCO-Style Object Detection Evaluation, Confusion Matrices & Diagnostics]
------------------------------------------------------------------------------------------
Framework-agnostic quantitative evaluation in NumPy so every model (YOLOv11n/s,
Faster R-CNN ResNet-50 FPN v1/v2, RT-DETR, ablations) is graded identically:
  - COCO 101-point interpolated mAP@50 and mAP@50:95 (IoU 0.50..0.95 step 0.05)
  - Per-class AP@50 & Precision-Recall (PR) curves
  - 8x8 Detection Confusion Matrix (7 meme classes + Background) [Individual Project.pdf p.5]
  - Confidence Threshold Sweep (Precision, Recall, F1, Empty-Frame FPR)
  - Failure-Case Error Gallery (automatic extraction of worst FPs & FNs) [p.5]
  - Condition-Sliced Breakdown (Paper vs. Phone, Occluded vs. Clean, Single vs. Multi) [p.6]
  - Synchronized GPU latency (mean / p50 / p95 ms/frame) & FPS
  - Clean architecture comparison block diagram [Individual Project.pdf p.4]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from config import (
    CLASS_NAMES,
    DATA_DIR,
    DISPLAY_NAMES,
    FIGURES_DIR,
    IMAGE_SIZE,
    NUM_CLASSES,
    PROJECT_ROOT,
    RESULTS_DIR,
    device_summary,
    get_device,
)
from solution1_yolo import predict_yolo
from solution2_fasterrcnn import predict_fasterrcnn


def resolve_project_path(p_str: str) -> Path:
    """Resolve either a portable project-relative path or an absolute path."""
    p = Path(p_str)
    if p.is_absolute() and p.exists():
        return p
    cand = PROJECT_ROOT / p
    return cand if cand.exists() else p


def load_ground_truth(data_dir: Path, split: str = "test") -> Tuple[List[Path], List[Dict[str, np.ndarray]]]:
    """Load image paths and ground-truth pixel boxes + class IDs (0..6) from YOLO labels."""
    img_dir = data_dir / "images" / split
    lbl_dir = data_dir / "labels" / split
    img_paths = sorted(img_dir.glob("*.jpg"))
    gts: List[Dict[str, np.ndarray]] = []

    for img_path in img_paths:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        boxes, labels = [], []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid, xc, yc, bw, bh = map(float, parts)
                x1 = (xc - bw / 2.0) * IMAGE_SIZE
                y1 = (yc - bh / 2.0) * IMAGE_SIZE
                x2 = (xc + bw / 2.0) * IMAGE_SIZE
                y2 = (yc + bh / 2.0) * IMAGE_SIZE
                boxes.append([x1, y1, x2, y2])
                labels.append(int(cid))
        gts.append(
            {
                "boxes": np.array(boxes, dtype=np.float32).reshape(-1, 4),
                "labels": np.array(labels, dtype=np.int64),
            }
        )
    return img_paths, gts


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between Nx4 and Mx4 xyxy box arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ix1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    iy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    ix2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    iy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def compute_ap_and_pr_for_class(
    preds: List[Dict[str, np.ndarray]],
    gts: List[Dict[str, np.ndarray]],
    class_id: int,
    iou_thresh: float,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """[OUT-OF-TEXTBOOK] Compute COCO 101-point AP and interpolated PR curve for one class."""
    gt_by_img: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    total_gt = 0
    for img_idx, gt in enumerate(gts):
        mask = gt["labels"] == class_id
        gt_boxes = gt["boxes"][mask]
        gt_by_img[img_idx] = (gt_boxes, np.zeros(len(gt_boxes), dtype=bool))
        total_gt += len(gt_boxes)

    recall_grid = np.linspace(0.0, 1.0, 101)
    if total_gt == 0:
        return float("nan"), recall_grid, np.zeros_like(recall_grid)

    det_records: List[Tuple[float, int, np.ndarray]] = []
    for img_idx, pred in enumerate(preds):
        mask = pred["labels"] == class_id
        for box, score in zip(pred["boxes"][mask], pred["scores"][mask]):
            det_records.append((float(score), img_idx, box))

    if not det_records:
        return 0.0, recall_grid, np.zeros_like(recall_grid)

    det_records.sort(key=lambda r: r[0], reverse=True)
    tp = np.zeros(len(det_records), dtype=np.float32)
    fp = np.zeros(len(det_records), dtype=np.float32)

    for i, (_score, img_idx, pbox) in enumerate(det_records):
        gt_boxes, matched = gt_by_img[img_idx]
        if len(gt_boxes) == 0:
            fp[i] = 1.0
            continue
        ious = box_iou_matrix(pbox[None, :], gt_boxes)[0]
        best_j = int(np.argmax(ious))
        if ious[best_j] >= iou_thresh and not matched[best_j]:
            tp[i] = 1.0
            matched[best_j] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / total_gt
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

    interp_prec = np.zeros_like(recall_grid)
    for idx_r, r in enumerate(recall_grid):
        p_above = precisions[recalls >= r]
        interp_prec[idx_r] = float(p_above.max()) if len(p_above) > 0 else 0.0
    return float(interp_prec.mean()), recall_grid, interp_prec


def compute_confusion_matrix(
    preds: List[Dict[str, np.ndarray]],
    gts: List[Dict[str, np.ndarray]],
    conf_thresh: float = 0.50,
    iou_thresh: float = 0.50,
) -> np.ndarray:
    """[OUT-OF-TEXTBOOK] Build an (NUM_CLASSES+1) x (NUM_CLASSES+1) detection confusion matrix.

    Rows = Ground Truth (0..6 memes, 7 = Background FP).
    Cols = Predicted    (0..6 memes, 7 = Background FN / missed).
    """
    bg = NUM_CLASSES
    cm = np.zeros((NUM_CLASSES + 1, NUM_CLASSES + 1), dtype=np.int64)

    for pred, gt in zip(preds, gts):
        keep = pred["scores"] >= conf_thresh
        p_boxes = pred["boxes"][keep]
        p_scores = pred["scores"][keep]
        p_labels = pred["labels"][keep]
        g_boxes = gt["boxes"]
        g_labels = gt["labels"]

        if len(g_boxes) == 0:
            for pl in p_labels:
                cm[bg, int(pl)] += 1
            continue
        if len(p_boxes) == 0:
            for gl in g_labels:
                cm[int(gl), bg] += 1
            continue

        order = np.argsort(-p_scores)
        matched_gt = np.zeros(len(g_boxes), dtype=bool)
        for idx in order:
            pbox = p_boxes[idx]
            plbl = int(p_labels[idx])
            ious = box_iou_matrix(pbox[None, :], g_boxes)[0]
            # Prefer highest IoU unmatched GT
            best_j = -1
            best_iou = 0.0
            for j in range(len(g_boxes)):
                if not matched_gt[j] and ious[j] >= iou_thresh and ious[j] > best_iou:
                    best_iou = float(ious[j])
                    best_j = j
            if best_j >= 0:
                matched_gt[best_j] = True
                cm[int(g_labels[best_j]), plbl] += 1
            else:
                cm[bg, plbl] += 1

        for j in range(len(g_boxes)):
            if not matched_gt[j]:
                cm[int(g_labels[j]), bg] += 1

    return cm


def evaluate_predictions(
    preds: List[Dict[str, np.ndarray]],
    gts: List[Dict[str, np.ndarray]],
    latencies_ms: List[float],
    conf_thresh: float = 0.50,
    iou_thresh: float = 0.50,
) -> Dict[str, object]:
    """Compute full detection accuracy, confusion matrix, IDE-safety FPR, and latency metrics."""
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    ap_matrix = np.zeros((NUM_CLASSES, len(iou_thresholds)), dtype=np.float64)
    pr_curves_50: Dict[str, List[float]] = {}

    for c in range(NUM_CLASSES):
        for t_idx, thr in enumerate(iou_thresholds):
            ap, _rg, interp_p = compute_ap_and_pr_for_class(preds, gts, c, float(thr))
            ap_matrix[c, t_idx] = ap
            if t_idx == 0:
                pr_curves_50[CLASS_NAMES[c]] = [round(float(v), 4) for v in interp_p]

    per_class_ap50 = {CLASS_NAMES[c]: round(float(ap_matrix[c, 0]), 4) for c in range(NUM_CLASSES)}
    map50 = float(np.nanmean(ap_matrix[:, 0]))
    map50_95 = float(np.nanmean(ap_matrix))

    op = _operating_point_stats(preds, gts, conf_thresh=conf_thresh, iou_thresh=iou_thresh)
    cm = compute_confusion_matrix(preds, gts, conf_thresh=conf_thresh, iou_thresh=iou_thresh)

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(lat_arr.mean()) if len(lat_arr) else 0.0
    p50_ms = float(np.percentile(lat_arr, 50)) if len(lat_arr) else 0.0
    p95_ms = float(np.percentile(lat_arr, 95)) if len(lat_arr) else 0.0

    return {
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "per_class_AP50": per_class_ap50,
        "operating_conf": conf_thresh,
        **op,
        "confusion_matrix": cm.tolist(),
        "pr_curves_50": pr_curves_50,
        "latency_mean_ms": round(mean_ms, 2),
        "latency_p50_ms": round(p50_ms, 2),
        "latency_p95_ms": round(p95_ms, 2),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def _operating_point_stats(
    preds: List[Dict[str, np.ndarray]],
    gts: List[Dict[str, np.ndarray]],
    conf_thresh: float = 0.50,
    iou_thresh: float = 0.50,
) -> Dict[str, object]:
    """Compute TP/FP/FN, Precision, Recall, F1, Mean IoU, and Negative-Frame FPR at conf_thresh."""
    tp_total = fp_total = fn_total = 0
    matched_ious: List[float] = []
    neg_frames = neg_frames_with_fp = 0

    for pred, gt in zip(preds, gts):
        keep = pred["scores"] >= conf_thresh
        p_boxes, p_scores, p_labels = pred["boxes"][keep], pred["scores"][keep], pred["labels"][keep]
        g_boxes, g_labels = gt["boxes"], gt["labels"]

        if len(g_boxes) == 0:
            neg_frames += 1
            if len(p_boxes) > 0:
                neg_frames_with_fp += 1
            fp_total += len(p_boxes)
            continue

        order = np.argsort(-p_scores)
        matched_gt = np.zeros(len(g_boxes), dtype=bool)
        for idx in order:
            pbox, plbl = p_boxes[idx], p_labels[idx]
            same_cls = np.where((g_labels == plbl) & (~matched_gt))[0]
            if len(same_cls) == 0:
                fp_total += 1
                continue
            ious = box_iou_matrix(pbox[None, :], g_boxes[same_cls])[0]
            best_local = int(np.argmax(ious))
            if ious[best_local] >= iou_thresh:
                tp_total += 1
                matched_gt[same_cls[best_local]] = True
                matched_ious.append(float(ious[best_local]))
            else:
                fp_total += 1
        fn_total += int((~matched_gt).sum())

    precision = tp_total / max(1, tp_total + fp_total)
    recall = tp_total / max(1, tp_total + fn_total)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    neg_fpr = neg_frames_with_fp / max(1, neg_frames)
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_iou": round(mean_iou, 4),
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "negative_frames_total": neg_frames,
        "negative_frames_with_fp": neg_frames_with_fp,
        "negative_frame_fpr": round(neg_fpr, 4),
    }


def evaluate_condition_slices(
    img_paths: List[Path],
    preds: List[Dict[str, np.ndarray]],
    gts: List[Dict[str, np.ndarray]],
    meta_path: Path,
    conf_thresh: float = 0.50,
) -> Dict[str, Dict[str, object]]:
    """[IN-COURSE: Step 5 Condition Analysis] Break down F1/P/R across desk & card conditions."""
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    slices: Dict[str, List[int]] = {
        "Paper Card": [],
        "Phone Screen": [],
        "Occluded": [],
        "Unoccluded": [],
        "Single Meme": [],
        "Multi-Meme (2)": [],
    }
    for i, p in enumerate(img_paths):
        m = meta.get(p.stem)
        if not m or m.get("negative"):
            continue
        styles = m.get("card_styles", [])
        if "paper_card" in styles:
            slices["Paper Card"].append(i)
        if "phone_screen" in styles:
            slices["Phone Screen"].append(i)
        if m.get("any_occluded"):
            slices["Occluded"].append(i)
        else:
            slices["Unoccluded"].append(i)
        if m.get("multi_meme"):
            slices["Multi-Meme (2)"].append(i)
        else:
            slices["Single Meme"].append(i)

    out: Dict[str, Dict[str, object]] = {}
    for name, idxs in slices.items():
        if not idxs:
            continue
        sub_p = [preds[i] for i in idxs]
        sub_g = [gts[i] for i in idxs]
        stats = _operating_point_stats(sub_p, sub_g, conf_thresh=conf_thresh)
        out[name] = {
            "n_images": len(idxs),
            "precision": stats["precision"],
            "recall": stats["recall"],
            "f1": stats["f1"],
            "mean_iou": stats["mean_iou"],
        }
    return out


def plot_architecture_diagrams(out_path: Path) -> None:
    """[IN-COURSE: Individual Project.pdf p.4 — 'diagram is preferred']
    Draw clean side-by-side block diagrams of Solution 1 (YOLOv11) vs Solution 2 (Faster R-CNN ResNet-50 FPN).
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

    def draw_box(ax, x, y, w, h, text, fc, ec="#1e293b", text_color="white", fs=9):
        box = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.18,rounding_size=0.2", facecolor=fc, edgecolor=ec, linewidth=1.4
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=text_color, fontsize=fs, fontweight="bold")

    def arrow(ax, x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#334155", lw=1.8))

    # Left: Solution 1 (Single-Stage YOLOv11)
    ax0 = axes[0]
    ax0.set_title("Solution 1: Single-Stage YOLOv11 (Single CNN Pass)", fontsize=12, fontweight="bold", color="#1d4ed8")
    draw_box(ax0, 1.0, 8.3, 8.0, 1.1, "Input Webcam Frame (640 x 640 x 3 RGB)", "#475569")
    arrow(ax0, 5.0, 8.3, 5.0, 7.6)
    draw_box(ax0, 1.0, 6.2, 8.0, 1.3, "Backbone: CSPDarknet / C3k2 + SPPF + C2PSA\n(COCO Pretrained Weights -> Fine-Tuned)", "#2563eb")
    arrow(ax0, 5.0, 6.2, 5.0, 5.5)
    draw_box(ax0, 1.0, 4.1, 8.0, 1.3, "Neck: Multi-Scale PAN-FPN (P3 / P4 / P5 Feature Fusion)\nDetects small, medium & large meme cards in one pass", "#0284c7")
    arrow(ax0, 5.0, 4.1, 5.0, 3.4)
    draw_box(ax0, 1.0, 2.0, 8.0, 1.3, "Decoupled Anchor-Free Detect Head\nBox Regression (CIoU + DFL) + 7-Class Probs", "#0f766e")
    arrow(ax0, 5.0, 2.0, 5.0, 1.35)
    draw_box(ax0, 1.0, 0.2, 8.0, 1.05, "NMS -> Temporal Debounce (5 frames) -> IDE Shortcut", "#15803d")

    # Right: Solution 2 (Two-Stage Faster R-CNN ResNet-50 FPN)
    ax1 = axes[1]
    ax1.set_title("Solution 2: Two-Stage Faster R-CNN (ResNet-50 FPN)", fontsize=12, fontweight="bold", color="#c2410c")
    draw_box(ax1, 1.0, 8.3, 8.0, 1.1, "Input Webcam Frame (640 x 640 x 3 RGB)", "#475569")
    arrow(ax1, 5.0, 8.3, 5.0, 7.6)
    draw_box(ax1, 1.0, 6.55, 8.0, 0.95, "ResNet-50 Early Layers: conv1, bn1, layer1, layer2 [FROZEN]", "#64748b")
    arrow(ax1, 5.0, 6.55, 5.0, 6.0)
    draw_box(ax1, 1.0, 4.95, 8.0, 0.95, "ResNet-50 Late Layers: layer3, layer4 + FPN [UNFROZEN: Model V5]", "#ea580c")
    arrow(ax1, 3.0, 4.95, 3.0, 4.25)
    arrow(ax1, 7.0, 4.95, 7.0, 3.05)
    draw_box(ax1, 0.6, 3.15, 4.6, 1.05, "Stage 1: Region Proposal\nNetwork (RPN) -> ~1000 RoIs", "#d97706", fs=8.5)
    arrow(ax1, 5.2, 3.65, 5.6, 2.55)
    draw_box(ax1, 5.5, 1.95, 4.0, 1.05, "RoIAlign (7x7 Pooling)\nCrops FPN features per RoI", "#b45309", fs=8.5)
    arrow(ax1, 7.5, 1.95, 5.0, 1.35)
    draw_box(ax1, 1.0, 0.2, 8.0, 1.05, "Stage 2: FastRCNNPredictor (8 classes: 7 Memes + BG) -> NMS", "#9a3412")

    fig.suptitle("MGSC 673 Architectural Comparison: Single-Stage vs. Two-Stage Object Detection", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(s1_train: Dict[str, object], s2_train: Dict[str, object], out_path: Path) -> None:
    """[IN-COURSE: Lecture 5 Overfitting Diagnostics] Plot train vs. val loss curves for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    h1 = s1_train["history"]
    ep1 = [r["epoch"] for r in h1]
    axes[0].plot(ep1, [r["train_loss"] for r in h1], marker="o", markersize=3.5, label="Train Total Loss (box+cls+dfl)", color="#1f77b4")
    axes[0].plot(ep1, [r["val_loss"] for r in h1], marker="s", markersize=3.5, label="Val Total Loss (box+cls+dfl)", color="#ff7f0e")
    axes[0].set_title(f"Solution 1: {s1_train.get('base_weights', 'YOLOv11')}", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Combined Detection Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    h2 = s2_train["history"]
    ep2 = [r["epoch"] for r in h2]
    axes[1].plot(ep2, [r["train_loss"] for r in h2], marker="o", markersize=4, label="Train Multi-Task Loss (RPN+RoI)", color="#2ca02c")
    axes[1].plot(ep2, [r["val_loss"] for r in h2], marker="s", markersize=4, label="Val Multi-Task Loss (RPN+RoI)", color="#d62728")
    axes[1].set_title(f"Solution 2: Faster R-CNN ResNet-50 FPN {s2_train.get('variant', 'v1')}", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Combined Detection Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("Training vs. Validation Loss Curves (MGSC 673 Lecture 5 Convergence Check)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(eval1: Dict[str, object], eval2: Dict[str, object], label1: str, label2: str, out_path: Path) -> None:
    """[IN-COURSE: Individual Project.pdf p.5] Plot 8x8 detection confusion matrices (7 memes + Background)."""
    labels = DISPLAY_NAMES + ["Background"]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4))

    for ax, ev, title in [(axes[0], eval1, label1), (axes[1], eval2, label2)]:
        cm = np.array(ev["confusion_matrix"], dtype=np.int64)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, np.maximum(row_sums, 1))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Predicted Class (Col 8 = Missed / FN)")
        ax.set_ylabel("Ground Truth Class (Row 8 = Spurious / FP)")
        ax.set_title(f"{title}\n(conf >= {ev['operating_conf']:.2f}, IoU >= 0.50)", fontweight="bold")

        for r in range(len(labels)):
            for c in range(len(labels)):
                val = int(cm[r, c])
                if val > 0:
                    color = "white" if cm_norm[r, c] > 0.55 else "#0f172a"
                    ax.text(c, r, str(val), ha="center", va="center", color=color, fontsize=9, fontweight="bold")

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Row-Normalized Recall / Error Share")
    fig.suptitle("8x8 Object-Detection Confusion Matrices (Held-Out Hard Test Set)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pr_curves(eval1: Dict[str, object], eval2: Dict[str, object], label1: str, label2: str, out_path: Path) -> None:
    """Plot per-class and macro Precision-Recall curves at IoU=0.50."""
    recall_grid = np.linspace(0.0, 1.0, 101)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    colors = plt.cm.tab10(np.linspace(0, 0.7, NUM_CLASSES))

    for ax, ev, title in [(axes[0], eval1, label1), (axes[1], eval2, label2)]:
        curves = ev["pr_curves_50"]
        stack = []
        for c_idx, slug in enumerate(CLASS_NAMES):
            p = np.array(curves[slug], dtype=np.float64)
            stack.append(p)
            ap = ev["per_class_AP50"][slug]
            ax.plot(recall_grid, p, lw=1.4, alpha=0.75, color=colors[c_idx], label=f"{DISPLAY_NAMES[c_idx]} (AP={ap:.3f})")
        macro_p = np.mean(stack, axis=0)
        ax.plot(recall_grid, macro_p, lw=2.8, color="black", linestyle="--", label=f"Macro Mean (mAP@50={ev['mAP50']:.4f})")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left", fontsize=7.8)

    fig.suptitle("Precision–Recall Curves at IoU = 0.50 Across All 7 Meme Classes", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confidence_sweep(
    preds1: List[Dict[str, np.ndarray]],
    preds2: List[Dict[str, np.ndarray]],
    gts: List[Dict[str, np.ndarray]],
    label1: str,
    label2: str,
    out_path: Path,
) -> Dict[str, List[Dict[str, float]]]:
    """[IN-COURSE: Step 4 Experimentation] Sweep confidence thresholds to justify IDE operating point."""
    thresholds = [0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85]
    sweep_data: Dict[str, List[Dict[str, float]]] = {}

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for ax, preds, title in [(axes[0], preds1, label1), (axes[1], preds2, label2)]:
        rows = []
        for thr in thresholds:
            st = _operating_point_stats(preds, gts, conf_thresh=thr)
            rows.append({"conf": thr, "precision": st["precision"], "recall": st["recall"], "f1": st["f1"], "neg_fpr": st["negative_frame_fpr"]})
        sweep_data[title] = rows

        xs = [r["conf"] for r in rows]
        ax.plot(xs, [r["precision"] for r in rows], marker="o", lw=2, label="Precision", color="#2563eb")
        ax.plot(xs, [r["recall"] for r in rows], marker="s", lw=2, label="Recall", color="#10b981")
        ax.plot(xs, [r["f1"] for r in rows], marker="^", lw=2.2, label="F1 Score", color="#7c3aed")
        ax.plot(xs, [r["neg_fpr"] for r in rows], marker="x", lw=2, linestyle="--", label="Empty-Frame FPR", color="#dc2626")
        ax.axvline(0.65, color="#475569", linestyle=":", lw=1.4, label="IDE Trigger Threshold (0.65)")
        ax.set_ylim(-0.03, 1.06)
        ax.set_xlabel("Confidence Threshold")
        ax.set_ylabel("Score / Rate")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="center left", fontsize=8)

    fig.suptitle("Confidence Threshold Sweep: Balancing Recall vs. Accidental IDE Triggers", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return sweep_data


def plot_condition_breakdown(
    slices1: Dict[str, Dict[str, object]],
    slices2: Dict[str, Dict[str, object]],
    label1: str,
    label2: str,
    out_path: Path,
) -> None:
    """[IN-COURSE: Step 5 Condition Analysis] Compare F1 across paper/phone, occluded/clean, single/multi."""
    if not slices1 or not slices2:
        return
    conds = [c for c in slices1.keys() if c in slices2]
    x = np.arange(len(conds))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    b1 = ax.bar(x - w / 2, [slices1[c]["f1"] for c in conds], w, label=label1, color="#2563eb")
    b2 = ax.bar(x + w / 2, [slices2[c]["f1"] for c in conds], w, label=label2, color="#ea580c")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={slices1[c]['n_images']})" for c in conds], fontsize=9)
    ax.set_ylabel("F1 Score (conf >= 0.50)")
    ax.set_title("Condition-Sliced Detection Robustness (Step 5 Analysis)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_failure_cases(
    img_paths: List[Path],
    gts: List[Dict[str, np.ndarray]],
    preds1: List[Dict[str, np.ndarray]],
    preds2: List[Dict[str, np.ndarray]],
    label1: str,
    label2: str,
    out_path: Path,
    conf_thresh: float = 0.50,
    max_rows: int = 4,
) -> None:
    """[IN-COURSE: Individual Project.pdf p.5] Automatically surface top failure frames (FPs/FNs)."""
    error_scores: List[Tuple[int, int, str]] = []
    for idx in range(len(img_paths)):
        st1 = _operating_point_stats([preds1[idx]], [gts[idx]], conf_thresh=conf_thresh)
        st2 = _operating_point_stats([preds2[idx]], [gts[idx]], conf_thresh=conf_thresh)
        err = (st1["fp"] + st1["fn"]) + (st2["fp"] + st2["fn"])
        if err > 0:
            tag = f"S1(FP={st1['fp']},FN={st1['fn']}) | S2(FP={st2['fp']},FN={st2['fn']})"
            error_scores.append((err, idx, tag))

    if not error_scores:
        return
    error_scores.sort(key=lambda r: r[0], reverse=True)
    chosen = error_scores[:max_rows]

    fig, axes = plt.subplots(len(chosen), 3, figsize=(13.5, 4.1 * len(chosen)), squeeze=False)
    for col, t in enumerate(["Ground Truth", f"{label1} (conf >= {conf_thresh})", f"{label2} (conf >= {conf_thresh})"]):
        axes[0, col].set_title(t, fontsize=11, fontweight="bold", pad=8)

    for row, (_err, idx, tag) in enumerate(chosen):
        rgb = cv2.cvtColor(cv2.imread(str(img_paths[idx])), cv2.COLOR_BGR2RGB)
        for col, (ann, color, has_scores) in enumerate(
            [(gts[idx], "#10b981", False), (preds1[idx], "#2563eb", True), (preds2[idx], "#ea580c", True)]
        ):
            ax = axes[row, col]
            ax.imshow(rgb)
            if col == 0:
                ax.set_ylabel(f"{img_paths[idx].stem}\n{tag}", fontsize=8.5, fontweight="bold")
            boxes, labels = ann["boxes"], ann["labels"]
            scores = ann.get("scores", np.ones(len(boxes)))
            drawn = 0
            for b, lbl, sc in zip(boxes, labels, scores):
                if has_scores and sc < conf_thresh:
                    continue
                x1, y1, x2, y2 = b
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=2.2))
                txt = f"{DISPLAY_NAMES[int(lbl)]} ({sc:.2f})" if has_scores else DISPLAY_NAMES[int(lbl)]
                ax.text(
                    x1 + 3, max(14, y1 - 5), txt, color="white", fontsize=7.5, fontweight="bold",
                    bbox=dict(facecolor=color, alpha=0.88, pad=1.5, edgecolor="none"),
                )
                drawn += 1
            if drawn == 0:
                ax.text(
                    12, 26, "No detections", color="white", fontsize=8.5, fontweight="bold",
                    bbox=dict(facecolor="#374151", alpha=0.8, pad=2.5, edgecolor="none"),
                )
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Failure-Case Error Gallery (Highest-Error Frames Across Both Models)", fontsize=13.5, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_overview(report: Dict[str, object], out_path: Path) -> None:
    """Plot accuracy metrics and efficiency (FPS & model size) side by side."""
    m1 = report["solution1_yolo"]["eval"]
    m2 = report["solution2_fasterrcnn"]["eval"]
    t1 = report["solution1_yolo"]["train"]
    t2 = report["solution2_fasterrcnn"]["train"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    metric_keys = ["mAP50", "mAP50_95", "precision", "recall", "f1", "mean_iou"]
    metric_labels = ["mAP@50", "mAP@50:95", "Precision\n(@0.5)", "Recall\n(@0.5)", "F1\n(@0.5)", "Mean IoU\n(TPs)"]
    v1 = [m1[k] for k in metric_keys]
    v2 = [m2[k] for k in metric_keys]

    x = np.arange(len(metric_keys))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, v1, w, label=f"Sol 1: {t1.get('base_weights', 'YOLOv11')}", color="#2563eb")
    b2 = axes[0].bar(x + w / 2, v2, w, label=f"Sol 2: Faster R-CNN R50 {t2.get('variant', 'v1')}", color="#ea580c")
    axes[0].set_ylim(0, 1.12)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metric_labels, fontsize=9)
    axes[0].set_ylabel("Score (0.0 – 1.0)")
    axes[0].set_title(f"Detection Quality on Hard Test Set ({report['test_images']} Frames)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    eff_labels = ["Throughput\n(FPS, higher=better)", "Latency\n(ms/frame, lower=better)", "Model Size\n(MB, lower=better)"]
    e1 = [m1["fps"], m1["latency_mean_ms"], t1["model_size_mb"]]
    e2 = [m2["fps"], m2["latency_mean_ms"], t2["model_size_mb"]]

    x2 = np.arange(len(eff_labels))
    b3 = axes[1].bar(x2 - w / 2, e1, w, label=f"Sol 1: {t1.get('base_weights', 'YOLOv11')}", color="#2563eb")
    b4 = axes[1].bar(x2 + w / 2, e2, w, label=f"Sol 2: Faster R-CNN R50", color="#ea580c")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(eff_labels, fontsize=9)
    axes[1].set_ylabel("Value (log scale)")
    axes[1].set_yscale("log")
    axes[1].set_title(f"Speed & Footprint Trade-off ({report['device']})", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3, which="both")
    axes[1].legend()
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h * 1.08, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle("MGSC 673 Benchmark: Single-Stage YOLOv11 vs. Two-Stage Faster R-CNN", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_ap(report: Dict[str, object], out_path: Path) -> None:
    """Plot per-class AP@50 across all 7 memes in Memes/."""
    ap1 = report["solution1_yolo"]["eval"]["per_class_AP50"]
    ap2 = report["solution2_fasterrcnn"]["eval"]["per_class_AP50"]

    x = np.arange(NUM_CLASSES)
    w = 0.36
    fig, ax = plt.subplots(figsize=(12, 4.8))
    b1 = ax.bar(x - w / 2, [ap1[s] for s in CLASS_NAMES], w, label="Sol 1: YOLOv11", color="#2563eb")
    b2 = ax.bar(x + w / 2, [ap2[s] for s in CLASS_NAMES], w, label="Sol 2: Faster R-CNN ResNet-50", color="#ea580c")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(DISPLAY_NAMES, rotation=15, ha="right", fontsize=9.5)
    ax.set_ylabel("AP@50")
    ax.set_title("Per-Class AP@50 Breakdown Across the 7 Meme Templates", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_qualitative_comparison(
    img_paths: List[Path],
    gts: List[Dict[str, np.ndarray]],
    preds_yolo: List[Dict[str, np.ndarray]],
    preds_frcnn: List[Dict[str, np.ndarray]],
    out_path: Path,
    conf_thresh: float = 0.50,
) -> None:
    """Render side-by-side predictions of Solution 1 vs. Solution 2 on 4 representative test frames."""
    single_idx = next((i for i, g in enumerate(gts) if len(g["boxes"]) == 1), 0)
    multi_idx = next((i for i, g in enumerate(gts) if len(g["boxes"]) >= 2), 1)
    small_idx = min(
        (i for i, g in enumerate(gts) if len(g["boxes"]) >= 1),
        key=lambda i: float(np.min((gts[i]["boxes"][:, 2] - gts[i]["boxes"][:, 0]) * (gts[i]["boxes"][:, 3] - gts[i]["boxes"][:, 1]))),
    )
    neg_idx = next((i for i, g in enumerate(gts) if len(g["boxes"]) == 0), len(gts) - 1)
    chosen = [
        (single_idx, "Tilted Single Meme"),
        (multi_idx, "Multi-Meme + Occlusion"),
        (small_idx, "Smallest Meme in Clutter"),
        (neg_idx, "Hard Negative (0 Memes)"),
    ]

    fig, axes = plt.subplots(4, 3, figsize=(13.5, 16.5))
    col_titles = ["Ground Truth", f"Solution 1: YOLOv11 (conf >= {conf_thresh})", f"Solution 2: Faster R-CNN (conf >= {conf_thresh})"]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=11.5, fontweight="bold", pad=8)

    for row, (idx, desc) in enumerate(chosen):
        rgb = cv2.cvtColor(cv2.imread(str(img_paths[idx])), cv2.COLOR_BGR2RGB)
        for col, (ann, color, has_scores) in enumerate(
            [(gts[idx], "#10b981", False), (preds_yolo[idx], "#2563eb", True), (preds_frcnn[idx], "#ea580c", True)]
        ):
            ax = axes[row, col]
            ax.imshow(rgb)
            if col == 0:
                ax.set_ylabel(f"{desc}\n({img_paths[idx].stem})", fontsize=9.5, fontweight="bold")
            boxes, labels = ann["boxes"], ann["labels"]
            scores = ann.get("scores", np.ones(len(boxes)))
            drawn = 0
            for b, lbl, sc in zip(boxes, labels, scores):
                if has_scores and sc < conf_thresh:
                    continue
                x1, y1, x2, y2 = b
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=2.2))
                tag = f"{DISPLAY_NAMES[int(lbl)]} ({sc:.2f})" if has_scores else DISPLAY_NAMES[int(lbl)]
                ax.text(
                    x1 + 3, max(14, y1 - 5), tag, color="white", fontsize=7.5, fontweight="bold",
                    bbox=dict(facecolor=color, alpha=0.88, pad=1.5, edgecolor="none"),
                )
                drawn += 1
            if drawn == 0:
                ax.text(
                    12, 26, "No detections", color="white", fontsize=8.5, fontweight="bold",
                    bbox=dict(facecolor="#374151", alpha=0.8, pad=2.5, edgecolor="none"),
                )
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Qualitative Side-by-Side Predictions on Held-Out Hard Test Frames", fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def run_primary_benchmark(
    data_dir: Path = DATA_DIR,
    s1_json: Path = RESULTS_DIR / "solution1_yolo_train.json",
    s2_json: Path = RESULTS_DIR / "solution2_fasterrcnn_train.json",
    conf: float = 0.50,
    split: str = "test",
) -> Dict[str, object]:
    """Run complete head-to-head benchmark + all diagnostic figures."""
    s1_train = json.loads(s1_json.read_text(encoding="utf-8"))
    s2_train = json.loads(s2_json.read_text(encoding="utf-8"))

    device = get_device()
    img_paths, gts = load_ground_truth(data_dir, split=split)
    print(f"Benchmarking on {len(img_paths)} held-out '{split}' frames ({device_summary(device)})...")

    w1 = resolve_project_path(str(s1_train["best_weights"]))
    w2 = resolve_project_path(str(s2_train["best_weights"]))
    frcnn_variant = str(s2_train.get("variant", "v1"))

    preds_yolo, lat_yolo = predict_yolo(w1, img_paths, device=device, conf=0.01)
    eval_yolo = evaluate_predictions(preds_yolo, gts, lat_yolo, conf_thresh=conf)

    preds_frcnn, lat_frcnn = predict_fasterrcnn(w2, img_paths, device=device, conf=0.01, variant=frcnn_variant)
    eval_frcnn = evaluate_predictions(preds_frcnn, gts, lat_frcnn, conf_thresh=conf)

    meta_path = data_dir / f"metadata_{split}.json"
    slices_yolo = evaluate_condition_slices(img_paths, preds_yolo, gts, meta_path, conf_thresh=conf)
    slices_frcnn = evaluate_condition_slices(img_paths, preds_frcnn, gts, meta_path, conf_thresh=conf)

    label1 = f"Sol 1: {s1_train.get('base_weights', 'YOLOv11')}"
    label2 = f"Sol 2: Faster R-CNN R50 {frcnn_variant}"

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    sweep = plot_confidence_sweep(preds_yolo, preds_frcnn, gts, label1, label2, FIGURES_DIR / "confidence_sweep.png")

    report = {
        "device": device_summary(device),
        "split": split,
        "test_images": len(img_paths),
        "test_instances": int(sum(len(g["boxes"]) for g in gts)),
        "solution1_yolo": {
            "train": {k: v for k, v in s1_train.items() if k != "history"},
            "eval": {k: v for k, v in eval_yolo.items() if k != "pr_curves_50"},
            "condition_slices": slices_yolo,
        },
        "solution2_fasterrcnn": {
            "train": {k: v for k, v in s2_train.items() if k != "history"},
            "eval": {k: v for k, v in eval_frcnn.items() if k != "pr_curves_50"},
            "condition_slices": slices_frcnn,
        },
        "confidence_sweep": sweep,
    }

    (RESULTS_DIR / "benchmark_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    plot_architecture_diagrams(FIGURES_DIR / "architecture_diagrams.png")
    plot_training_curves(s1_train, s2_train, FIGURES_DIR / "training_curves.png")
    plot_benchmark_overview(report, FIGURES_DIR / "benchmark_overview.png")
    plot_per_class_ap(report, FIGURES_DIR / "per_class_ap.png")
    plot_confusion_matrices(eval_yolo, eval_frcnn, label1, label2, FIGURES_DIR / "confusion_matrices.png")
    plot_pr_curves(eval_yolo, eval_frcnn, label1, label2, FIGURES_DIR / "pr_curves.png")
    plot_failure_cases(img_paths, gts, preds_yolo, preds_frcnn, label1, label2, FIGURES_DIR / "failure_cases.png", conf_thresh=conf)
    plot_condition_breakdown(slices_yolo, slices_frcnn, label1, label2, FIGURES_DIR / "condition_breakdown.png")
    plot_qualitative_comparison(img_paths, gts, preds_yolo, preds_frcnn, FIGURES_DIR / "qualitative_comparison.png", conf_thresh=conf)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Solution 1 (YOLOv11) vs Solution 2 (Faster R-CNN).")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--s1-json", type=Path, default=RESULTS_DIR / "solution1_yolo_train.json")
    parser.add_argument("--s2-json", type=Path, default=RESULTS_DIR / "solution2_fasterrcnn_train.json")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--conf", type=float, default=0.50)
    args = parser.parse_args()

    report = run_primary_benchmark(
        data_dir=args.data,
        s1_json=args.s1_json,
        s2_json=args.s2_json,
        conf=args.conf,
        split=args.split,
    )
    print("\n=== BENCHMARK SUMMARY ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
