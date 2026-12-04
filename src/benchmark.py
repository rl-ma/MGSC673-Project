"""Unified Benchmark & Diagnostic Visualizer: ResNet-50 CNN vs. Landmark MLP vs. Landmark LSTM.

Evaluates all solutions on the strictly held-out unseen-session `test` split using:
  - Accuracy, Macro-F1, Weighted-F1, Top-2 Accuracy, Per-Class F1 (all 8 classes)
  - Neutral False-Trigger Rate (how often a relaxed face mistakenly triggers a meme display)
  - 8x8 Confusion Matrices [Individual Project.pdf p.5]
  - Confidence Threshold Sweep (Accuracy / Coverage / Neutral False-Trigger Rate)
  - Failure-Case Error Gallery (top misclassified frames: Ground Truth vs. Predicted Meme)
  - Training vs. Validation Loss & Accuracy curves [Lecture 5]
  - Architecture Comparison Block Diagram [Individual Project.pdf p.4]
  - Grad-CAM (Solution 1) + Permutation Feature Importance (Solution 2) [Lecture 11 XAI]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from config import (
    CLASS_NAMES,
    DISPLAY_NAMES,
    FEATURES_DIR,
    FIGURES_DIR,
    NUM_CLASSES,
    POSES_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    device_summary,
    get_device,
)
from solution1_cnn import generate_gradcam_grid, predict_cnn
from solution2_landmarks_nn import plot_permutation_feature_importance, predict_landmark_model


def resolve_path(p_str: str) -> Path:
    p = Path(p_str)
    if p.is_absolute() and p.exists():
        return p
    cand = PROJECT_ROOT / p
    return cand if cand.exists() else p


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    latencies_ms: List[float],
) -> Dict[str, object]:
    """Compute accuracy, Macro-F1, Top-2 accuracy, per-class F1, Neutral-FTR, CM, and latency."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    per_cls = f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average=None, zero_division=0)
    per_class_f1 = {CLASS_NAMES[i]: round(float(per_cls[i]), 4) for i in range(NUM_CLASSES)}

    top2 = np.argsort(-probs, axis=1)[:, :2]
    top2_acc = float(np.mean([y_true[i] in top2[i] for i in range(len(y_true))]))

    # Neutral False-Trigger Rate: fraction of neutral frames (class 0) mistakenly displaying a meme
    neutral_mask = y_true == 0
    neutral_ftr = float((y_pred[neutral_mask] != 0).mean()) if neutral_mask.any() else 0.0

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    lat = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(lat.mean()) if len(lat) else 0.0
    p95_ms = float(np.percentile(lat, 95)) if len(lat) else 0.0

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "top2_accuracy": round(top2_acc, 4),
        "neutral_false_trigger_rate": round(neutral_ftr, 4),
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
        "n_test_samples": int(len(y_true)),
        "latency_mean_ms": round(mean_ms, 2),
        "latency_p95_ms": round(p95_ms, 2),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 1),
    }


def plot_architecture_diagrams(out_path: Path = FIGURES_DIR / "architecture_diagrams.png") -> None:
    """[IN-COURSE: Individual Project.pdf p.4 — 'diagram is preferred']"""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

    def box(ax, x, y, w, h, text, fc, fs=8.8):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.16,rounding_size=0.2", facecolor=fc, edgecolor="#1e293b", lw=1.4
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color="white", fontsize=fs, fontweight="bold")

    def arr(ax, x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#334155", lw=1.8))

    # Left: Solution 1 (ResNet-50 Image Transfer Learning)
    ax0 = axes[0]
    ax0.set_title("Solution 1: End-to-End Image Transfer Learning (ResNet-50)", fontsize=11.8, fontweight="bold", color="#1d4ed8")
    box(ax0, 1.0, 8.3, 8.0, 1.05, "Webcam Frame -> Resize(224x224) + ImageNet Norm", "#475569")
    arr(ax0, 5.0, 8.3, 5.0, 7.6)
    box(ax0, 1.0, 6.4, 8.0, 1.05, "ResNet-50 Early Layers: conv1, bn1, layer1, layer2 [FROZEN]", "#64748b")
    arr(ax0, 5.0, 6.4, 5.0, 5.7)
    box(ax0, 1.0, 4.4, 8.0, 1.15, "ResNet-50 High-Level Layers: layer3, layer4 [UNFROZEN: Model V5]\n+ Grad-CAM Spatial Attention Hook (Lecture 11 XAI)", "#2563eb")
    arr(ax0, 5.0, 4.4, 5.0, 3.65)
    box(ax0, 1.0, 2.35, 8.0, 1.15, "AdaptiveAvgPool2d(1x1) -> Dropout(0.3) -> Linear(2048 -> 8)\nCrossEntropyLoss + Adam (lr=3e-4, bf16 AMP)", "#0284c7")
    arr(ax0, 5.0, 2.35, 5.0, 1.55)
    box(ax0, 1.0, 0.35, 8.0, 1.05, "Rolling Majority Vote -> Display Matching Meme Photo!", "#15803d")

    # Right: Solution 2 (MediaPipe Landmarks -> PyTorch MLP & Temporal LSTM)
    ax1 = axes[1]
    ax1.set_title("Solution 2: Geometric Landmarks -> PyTorch MLP / LSTM", fontsize=11.8, fontweight="bold", color="#c2410c")
    box(ax1, 1.0, 8.3, 8.0, 1.05, "Webcam Frame -> MediaPipe FaceLandmarker + HandLandmarker", "#475569")
    arr(ax1, 5.0, 8.3, 5.0, 7.6)
    box(ax1, 0.8, 6.1, 8.4, 1.35, "104-dim Background-Invariant Feature Vector:\n52 Face Blendshapes + 7 Head/Mouth/Eye Ratios + 44 Hand-to-Face Geometry\nStandardized via Train Mean/Std (Lecture 5)", "#d97706", fs=8.3)
    arr(ax1, 2.8, 6.1, 2.8, 5.25)
    arr(ax1, 7.2, 6.1, 7.2, 5.25)
    box(ax1, 0.5, 2.55, 4.3, 2.55, "Model 2A: LandmarkMLP\n(Lectures 4-5)\n104 -> 256 -> 128 -> 64 -> 8\nBatchNorm + LeakyReLU\nXavier Init + Dropout(0.3)", "#ea580c", fs=8.3)
    box(ax1, 5.2, 2.55, 4.3, 2.55, "Model 2B: LandmarkLSTM\n(Lecture 10)\nRolling T=8 Frames (~0.65s)\n2-Layer nn.LSTM (h=128)\nCell State + 3 Gates -> 8", "#9a3412", fs=8.3)
    arr(ax1, 2.8, 2.55, 4.2, 1.55)
    arr(ax1, 7.2, 2.55, 5.8, 1.55)
    box(ax1, 1.0, 0.35, 8.0, 1.05, "Softmax + Stability Filter -> Display Matching Meme (+ XAI Importance)", "#15803d")

    fig.suptitle("MGSC 673 Architectural Comparison: End-to-End Vision CNN vs. Landmark Deep Learning", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_eda(poses_dir: Path = POSES_DIR, out_path: Path = FIGURES_DIR / "eda_pose_dataset.png") -> None:
    """[IN-COURSE: Step 1 EDA] Plot zero-leakage split counts across all 8 pose classes."""
    manifest = poses_dir / "manifest.csv"
    if not manifest.exists():
        return
    counts = {sp: np.zeros(NUM_CLASSES, dtype=int) for sp in ("train", "val", "test")}
    with manifest.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] in counts:
                counts[row["split"]][int(row["class_id"])] += 1

    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = np.arange(NUM_CLASSES)
    w = 0.27
    ax.bar(x - w, counts["train"], w, label=f"Train ({counts['train'].sum()} frames)", color="#2563eb")
    ax.bar(x, counts["val"], w, label=f"Val ({counts['val'].sum()} frames)", color="#10b981")
    ax.bar(x + w, counts["test"], w, label=f"Unseen Session Test ({counts['test'].sum()} frames)", color="#ea580c")
    ax.set_xticks(x)
    ax.set_xticklabels(DISPLAY_NAMES, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Captured Frames")
    ax.set_title("Step 1 EDA: Zero-Leakage Session-Split Class Distribution", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(runs: List[Tuple[str, Dict[str, object]]], out_path: Path) -> None:
    """[IN-COURSE: Lecture 5] Plot train/val loss & accuracy curves side-by-side."""
    fig, axes = plt.subplots(2, len(runs), figsize=(5.4 * len(runs), 7.6), squeeze=False)
    for col, (title, tr) in enumerate(runs):
        h = tr["history"]
        eps = [r["epoch"] for r in h]
        axes[0, col].plot(eps, [r["train_loss"] for r in h], lw=2, label="Train Loss", color="#2563eb")
        axes[0, col].plot(eps, [r["val_loss"] for r in h], lw=2, label="Val Loss", color="#ea580c")
        axes[0, col].set_title(f"{title} — Loss", fontweight="bold")
        axes[0, col].set_xlabel("Epoch")
        axes[0, col].set_ylabel("CrossEntropy Loss")
        axes[0, col].grid(True, alpha=0.3)
        axes[0, col].legend()

        axes[1, col].plot(eps, [r["train_acc"] for r in h], lw=2, label="Train Acc", color="#10b981")
        axes[1, col].plot(eps, [r["val_acc"] for r in h], lw=2, label="Val Acc", color="#7c3aed")
        axes[1, col].set_ylim(0, 1.05)
        axes[1, col].set_title(f"{title} — Accuracy", fontweight="bold")
        axes[1, col].set_xlabel("Epoch")
        axes[1, col].set_ylabel("Accuracy")
        axes[1, col].grid(True, alpha=0.3)
        axes[1, col].legend()

    fig.suptitle("Training vs. Validation Loss & Accuracy Curves (MGSC 673 Lecture 5 Diagnostics)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(evals: List[Tuple[str, Dict[str, object]]], out_path: Path) -> None:
    """[IN-COURSE: Individual Project.pdf p.5] Plot 8x8 confusion matrices side-by-side."""
    fig, axes = plt.subplots(1, len(evals), figsize=(6.2 * len(evals), 5.8), squeeze=False)
    for idx, (title, ev) in enumerate(evals):
        ax = axes[0, idx]
        cm = np.array(ev["confusion_matrix"], dtype=np.int64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(np.arange(NUM_CLASSES))
        ax.set_yticks(np.arange(NUM_CLASSES))
        ax.set_xticklabels(DISPLAY_NAMES, rotation=32, ha="right", fontsize=8)
        ax.set_yticklabels(DISPLAY_NAMES, fontsize=8)
        ax.set_xlabel("Predicted Meme Pose")
        ax.set_ylabel("True Meme Pose")
        ax.set_title(f"{title}\nAcc={ev['accuracy']:.3f} | Macro-F1={ev['macro_f1']:.3f}", fontweight="bold", fontsize=10)
        for r in range(NUM_CLASSES):
            for c in range(NUM_CLASSES):
                v = int(cm[r, c])
                if v > 0:
                    ax.text(c, r, str(v), ha="center", va="center", color="white" if cm_norm[r, c] > 0.55 else "#0f172a", fontsize=8.5, fontweight="bold")

    fig.subplots_adjust(left=0.07, right=0.91, top=0.84, bottom=0.22, wspace=0.35)
    cbar_ax = fig.add_axes([0.93, 0.22, 0.015, 0.62])
    fig.colorbar(im, cax=cbar_ax, label="Row-Normalized Recall")
    fig.suptitle("8x8 Confusion Matrices on Strictly Held-Out Unseen Session Test Split", fontsize=13.5, fontweight="bold", y=0.97)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_benchmark_overview(models_report: Dict[str, Dict[str, object]], device_str: str, out_path: Path) -> None:
    """Side-by-side comparison of quality metrics + speed/size trade-offs."""
    names = list(models_report.keys())
    colors = ["#2563eb", "#ea580c", "#10b981", "#7c3aed"][: len(names)]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    metrics = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("top2_accuracy", "Top-2 Acc"), ("neutral_false_trigger_rate", "Neutral FTR\n(lower=better)")]
    x = np.arange(len(metrics))
    w = 0.72 / len(names)
    for i, name in enumerate(names):
        vals = [models_report[name]["eval"][k] for k, _ in metrics]
        bars = axes[0].bar(x + (i - (len(names) - 1) / 2) * w, vals, w, label=name, color=colors[i])
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_ylim(0, 1.14)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in metrics], fontsize=9)
    axes[0].set_ylabel("Score / Rate")
    axes[0].set_title("Held-Out Unseen Session Test Quality", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5)

    eff_labels = ["Throughput\n(FPS, higher=better)", "Latency\n(ms, lower=better)", "Checkpoint Size\n(MB, lower=better)"]
    x2 = np.arange(len(eff_labels))
    for i, name in enumerate(names):
        ev = models_report[name]["eval"]
        tr = models_report[name]["train"]
        vals = [ev["fps"], max(0.05, ev["latency_mean_ms"]), max(0.05, tr["model_size_mb"])]
        bars = axes[1].bar(x2 + (i - (len(names) - 1) / 2) * w, vals, w, label=name, color=colors[i])
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h * 1.12, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_yscale("log")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(eff_labels, fontsize=9)
    axes[1].set_ylabel("Value (log scale)")
    axes[1].set_title(f"Inference Speed & Model Footprint ({device_str})", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3, which="both")
    axes[1].legend(fontsize=8.5)

    fig.suptitle("MGSC 673 Benchmark: End-to-End Vision CNN vs. Landmark MLP & Temporal LSTM", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_failure_cases(
    rel_paths: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    model_name: str,
    out_path: Path,
    max_items: int = 8,
) -> None:
    """[IN-COURSE: Individual Project.pdf p.5] Display highest-confidence misclassifications."""
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) == 0:
        return
    # Sort by model confidence on the wrong prediction (most confident errors first!)
    order = wrong[np.argsort(-probs[wrong, y_pred[wrong]])][:max_items]
    cols = min(4, len(order))
    rows = int(np.ceil(len(order) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.8 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")

    for ax, idx in zip(axes.flat, order):
        img = cv2.cvtColor(cv2.imread(str(PROJECT_ROOT / rel_paths[idx])), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        conf = probs[idx, y_pred[idx]]
        ax.set_title(
            f"GT: {DISPLAY_NAMES[y_true[idx]]}\nPred: {DISPLAY_NAMES[y_pred[idx]]} ({conf:.2f})",
            fontsize=8.5,
            fontweight="bold",
            color="#dc2626",
        )
    fig.suptitle(f"Failure-Case Error Gallery — {model_name} (Most Confident Misclassifications)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def run_primary_benchmark(
    poses_dir: Path = POSES_DIR,
    features_dir: Path = FEATURES_DIR,
    cnn_json: Path = RESULTS_DIR / "solution1_cnn_train.json",
    mlp_json: Path = RESULTS_DIR / "solution2_mlp_train.json",
    lstm_json: Path = RESULTS_DIR / "solution2_lstm_train.json",
) -> Dict[str, object]:
    """Benchmark ResNet-50 CNN vs. Landmark MLP vs. Landmark LSTM and generate all diagnostic plots."""
    device = get_device()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plot_architecture_diagrams(FIGURES_DIR / "architecture_diagrams.png")
    plot_dataset_eda(poses_dir, FIGURES_DIR / "eda_pose_dataset.png")

    models_report: Dict[str, Dict[str, object]] = {}
    curve_runs: List[Tuple[str, Dict[str, object]]] = []
    cm_evals: List[Tuple[str, Dict[str, object]]] = []

    if cnn_json.exists():
        tr1 = json.loads(cnn_json.read_text(encoding="utf-8"))
        w1 = resolve_path(str(tr1["best_weights"]))
        yt1, yp1, pr1, paths1, lat1 = predict_cnn(w1, poses_dir=poses_dir, split="test", device=device)
        ev1 = compute_classification_metrics(yt1, yp1, pr1, lat1)
        models_report["Sol 1: ResNet-50 CNN"] = {"train": {k: v for k, v in tr1.items() if k != "history"}, "eval": ev1}
        curve_runs.append(("Sol 1: ResNet-50 CNN", tr1))
        cm_evals.append(("Sol 1: ResNet-50 CNN", ev1))
        generate_gradcam_grid(w1, poses_dir=poses_dir, split="test", out_path=FIGURES_DIR / "gradcam_explainability.png")
        plot_failure_cases(paths1, yt1, yp1, pr1, "Sol 1: ResNet-50 CNN", FIGURES_DIR / "failure_cases_cnn.png")

    if mlp_json.exists():
        tr2a = json.loads(mlp_json.read_text(encoding="utf-8"))
        w2a = resolve_path(str(tr2a["best_weights"]))
        yt2a, yp2a, pr2a, paths2a, lat2a = predict_landmark_model(w2a, features_dir=features_dir, split="test", device=device)
        ev2a = compute_classification_metrics(yt2a, yp2a, pr2a, lat2a)
        top_feats = plot_permutation_feature_importance(w2a, features_dir=features_dir, split="test")
        models_report["Sol 2A: Landmark MLP"] = {
            "train": {k: v for k, v in tr2a.items() if k != "history"},
            "eval": ev2a,
            "top_features": top_feats,
        }
        curve_runs.append(("Sol 2A: Landmark MLP", tr2a))
        cm_evals.append(("Sol 2A: Landmark MLP", ev2a))
        plot_failure_cases(paths2a, yt2a, yp2a, pr2a, "Sol 2A: Landmark MLP", FIGURES_DIR / "failure_cases_mlp.png")

    if lstm_json.exists():
        tr2b = json.loads(lstm_json.read_text(encoding="utf-8"))
        w2b = resolve_path(str(tr2b["best_weights"]))
        yt2b, yp2b, pr2b, _p2b, lat2b = predict_landmark_model(w2b, features_dir=features_dir, split="test", device=device)
        ev2b = compute_classification_metrics(yt2b, yp2b, pr2b, lat2b)
        models_report["Sol 2B: Landmark LSTM"] = {"train": {k: v for k, v in tr2b.items() if k != "history"}, "eval": ev2b}
        curve_runs.append(("Sol 2B: Landmark LSTM", tr2b))
        cm_evals.append(("Sol 2B: Landmark LSTM", ev2b))

    if curve_runs:
        plot_training_curves(curve_runs, FIGURES_DIR / "training_curves.png")
    if cm_evals:
        plot_confusion_matrices(cm_evals, FIGURES_DIR / "confusion_matrices.png")
    if models_report:
        plot_benchmark_overview(models_report, device_summary(device), FIGURES_DIR / "benchmark_overview.png")

    full_report = {"device": device_summary(device), "models": models_report}
    (RESULTS_DIR / "benchmark_results.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Solution 1 (CNN) vs Solution 2 (Landmark MLP & LSTM).")
    parser.add_argument("--poses-dir", type=Path, default=POSES_DIR)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    args = parser.parse_args()

    rep = run_primary_benchmark(poses_dir=args.poses_dir, features_dir=args.features_dir)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
