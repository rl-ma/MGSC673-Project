"""Full MGSC 673 A100 Experiment & Ablation Suite for Meme Mirror (Pose -> Display Meme).

Runs all 5 rubric-aligned experiments on an NVIDIA A100 GPU (~5-12 minutes total!):
  - Stage 0: Extract MediaPipe 104-dim Face Blendshapes + Hand-to-Face landmarks (cached).
  - Exp 1 (Core 3-Paradigm Comparison — Lectures 4-5, 8, 10):
      ResNet-50 (V5) vs. ResNet-18 (V5) vs. Landmark MLP vs. Landmark LSTM (T=8).
  - Exp 2 (Transfer Learning & Freezing — Transfer_Learning2.ipynb Models V2-V5):
      ResNet-50 V4_scratch vs. V2_frozen vs. V5_partial vs. V3_full.
  - Exp 3 (Data Augmentation Ablation — Proposal promise):
      ResNet-50 V5 with none vs. photo_only vs. geo_only vs. full augmentations.
  - Exp 4 (Hyperparameter & Temporal Window Study — Lectures 5-6, 10):
      Landmark MLP LR {1e-4, 1e-3, 1e-2} + LSTM sequence window T in {4, 8, 12}.
  - Exp 5 (Multi-Seed Stability — Seeds 42, 123, 2026):
      Mean +/- std on ResNet-50 V5 and Landmark MLP.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

from benchmark import compute_classification_metrics, resolve_path, run_primary_benchmark
from config import (
    FEATURES_DIR,
    FIGURES_DIR,
    POSES_DIR,
    RESULTS_DIR,
    device_summary,
    get_device,
)
from landmark_features import extract_dataset_features
from solution1_cnn import predict_cnn, train_cnn
from solution2_landmarks_nn import predict_landmark_model, train_landmark_model


def _eval_cnn(summary: Dict[str, object], poses_dir: Path) -> Dict[str, object]:
    yt, yp, pr, _p, lat = predict_cnn(resolve_path(str(summary["best_weights"])), poses_dir=poses_dir, split="test")
    ev = compute_classification_metrics(yt, yp, pr, lat)
    return {
        "accuracy": ev["accuracy"],
        "macro_f1": ev["macro_f1"],
        "top2_accuracy": ev["top2_accuracy"],
        "neutral_ftr": ev["neutral_false_trigger_rate"],
        "fps": ev["fps"],
        "size_mb": summary["model_size_mb"],
        "train_seconds": summary["train_seconds"],
    }


def _eval_lm(summary: Dict[str, object], features_dir: Path) -> Dict[str, object]:
    yt, yp, pr, _p, lat = predict_landmark_model(resolve_path(str(summary["best_weights"])), features_dir=features_dir, split="test")
    ev = compute_classification_metrics(yt, yp, pr, lat)
    return {
        "accuracy": ev["accuracy"],
        "macro_f1": ev["macro_f1"],
        "top2_accuracy": ev["top2_accuracy"],
        "neutral_ftr": ev["neutral_false_trigger_rate"],
        "fps": ev["fps"],
        "size_mb": summary["model_size_mb"],
        "train_seconds": summary["train_seconds"],
    }


def plot_ablation_dashboard(suite: Dict[str, object], out_path: Path) -> None:
    """Render a 2x2 summary figure across Experiments 1-4."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    panels = [
        (axes[0, 0], suite["exp1_architecture"], "Exp 1: Core Paradigm Comparison (CNN vs. MLP vs. LSTM)", "#2563eb", "#0ea5e9"),
        (axes[0, 1], suite["exp2_transfer_learning"], "Exp 2: ResNet-50 Transfer Learning V2-V5 (Lecture 8)", "#10b981", "#059669"),
        (axes[1, 0], suite["exp3_augmentation"], "Exp 3: Webcam Data Augmentation Ablation (Proposal)", "#f59e0b", "#d97706"),
        (axes[1, 1], suite["exp4_hyperparams"], "Exp 4: LR & LSTM Window Sensitivity (Lectures 5, 10)", "#7c3aed", "#a855f7"),
    ]
    for ax, data, title, c1, c2 in panels:
        names = list(data.keys())
        x = np.arange(len(names))
        w = 0.35
        b1 = ax.bar(x - w / 2, [data[k]["accuracy"] for k in names], w, label="Test Accuracy", color=c1)
        b2 = ax.bar(x + w / 2, [data[k]["macro_f1"] for k in names], w, label="Macro-F1", color=c2)
        ax.set_ylim(0, 1.15)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=16, ha="right", fontsize=8.5)
        ax.set_ylabel("Score")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle(f"MGSC 673 Meme Mirror — A100 Experiment & Ablation Dashboard ({suite['device']})", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_suite(
    poses_dir: Path = POSES_DIR,
    features_dir: Path = FEATURES_DIR,
    cnn_epochs: int = 20,
    lm_epochs: int = 50,
    cnn_batch: int = 32,
    force_reextract: bool = False,
) -> Dict[str, object]:
    """Run all 5 MGSC 673 experiments on the collected webcam pose dataset."""
    device = get_device()
    runs_json = RESULTS_DIR / "a100_runs"
    runs_json.mkdir(parents=True, exist_ok=True)

    # Stage 0: Extract MediaPipe 104-dim landmark features if needed
    if force_reextract or not (features_dir / "features_train.npz").exists():
        print("\n=== STAGE 0: Extracting MediaPipe Face Blendshapes & Hand Landmarks ===")
        extract_dataset_features(poses_dir=poses_dir, out_dir=features_dir)

    # Exp 1: Core Paradigm Comparison
    print("\n=== EXP 1: Core Paradigm Comparison (ResNet-50 vs. ResNet-18 vs. Landmark MLP vs. LSTM) ===")
    s_r50 = train_cnn(poses_dir, "resnet50", "V5_partial", "full", epochs=cnn_epochs, batch_size=cnn_batch, lr=3e-4, run_name="exp1_resnet50_V5", out_json=RESULTS_DIR / "solution1_cnn_train.json")
    s_r18 = train_cnn(poses_dir, "resnet18", "V5_partial", "full", epochs=cnn_epochs, batch_size=cnn_batch, lr=3e-4, run_name="exp1_resnet18_V5", out_json=runs_json / "exp1_resnet18_V5.json")
    s_mlp = train_landmark_model(features_dir, arch="mlp", epochs=lm_epochs, batch_size=64, lr=1e-3, run_name="exp1_landmarks_mlp", out_json=RESULTS_DIR / "solution2_mlp_train.json")
    s_lstm = train_landmark_model(features_dir, arch="lstm", seq_len=8, epochs=lm_epochs, batch_size=64, lr=1e-3, run_name="exp1_landmarks_lstm_T8", out_json=RESULTS_DIR / "solution2_lstm_train.json")

    exp1 = {
        "ResNet-50 (V5)": _eval_cnn(s_r50, poses_dir),
        "ResNet-18 (V5)": _eval_cnn(s_r18, poses_dir),
        "Landmark MLP": _eval_lm(s_mlp, features_dir),
        "Landmark LSTM (T=8)": _eval_lm(s_lstm, features_dir),
    }

    # Exp 2: MGSC 673 Transfer_Learning2.ipynb Models V2-V5 Ablation
    print("\n=== EXP 2: Transfer Learning & Layer-Freezing Ablation (Models V2-V5) ===")
    s_v4 = train_cnn(poses_dir, "resnet50", "V4_scratch", "full", epochs=cnn_epochs, batch_size=cnn_batch, lr=3e-4, run_name="exp2_V4_scratch", out_json=runs_json / "exp2_V4_scratch.json")
    s_v2 = train_cnn(poses_dir, "resnet50", "V2_frozen", "full", epochs=cnn_epochs, batch_size=cnn_batch, lr=1e-3, run_name="exp2_V2_frozen", out_json=runs_json / "exp2_V2_frozen.json")
    s_v3 = train_cnn(poses_dir, "resnet50", "V3_full", "full", epochs=cnn_epochs, batch_size=cnn_batch, lr=1e-4, run_name="exp2_V3_full", out_json=runs_json / "exp2_V3_full.json")

    exp2 = {
        "V4 Scratch": _eval_cnn(s_v4, poses_dir),
        "V2 Frozen (FeatExt)": _eval_cnn(s_v2, poses_dir),
        "V5 Partial (L3-L4)": exp1["ResNet-50 (V5)"],
        "V3 Full Fine-Tune": _eval_cnn(s_v3, poses_dir),
    }

    # Exp 3: Webcam Data Augmentation Ablation (Promised in Proposal!)
    print("\n=== EXP 3: Data Augmentation Ablation ===")
    s_an = train_cnn(poses_dir, "resnet50", "V5_partial", "none", epochs=cnn_epochs, batch_size=cnn_batch, lr=3e-4, run_name="exp3_aug_none", out_json=runs_json / "exp3_aug_none.json")
    s_ap = train_cnn(poses_dir, "resnet50", "V5_partial", "photo_only", epochs=cnn_epochs, batch_size=cnn_batch, lr=3e-4, run_name="exp3_aug_photo", out_json=runs_json / "exp3_aug_photo.json")
    s_ag = train_cnn(poses_dir, "resnet50", "V5_partial", "geo_only", epochs=cnn_epochs, batch_size=cnn_batch, lr=3e-4, run_name="exp3_aug_geo", out_json=runs_json / "exp3_aug_geo.json")

    exp3 = {
        "No Aug": _eval_cnn(s_an, poses_dir),
        "Photo Only": _eval_cnn(s_ap, poses_dir),
        "Geo Only": _eval_cnn(s_ag, poses_dir),
        "Full Webcam Aug": exp1["ResNet-50 (V5)"],
    }

    # Exp 4: Hyperparameter & Temporal Window Sensitivity
    print("\n=== EXP 4: LR & LSTM Temporal Window Sensitivity ===")
    s_lr_low = train_landmark_model(features_dir, arch="mlp", epochs=lm_epochs, lr=1e-4, run_name="exp4_mlp_lr1e4", out_json=runs_json / "exp4_mlp_lr1e4.json")
    s_lr_high = train_landmark_model(features_dir, arch="mlp", epochs=lm_epochs, lr=1e-2, run_name="exp4_mlp_lr1e2", out_json=runs_json / "exp4_mlp_lr1e2.json")
    s_t4 = train_landmark_model(features_dir, arch="lstm", seq_len=4, epochs=lm_epochs, lr=1e-3, run_name="exp4_lstm_T4", out_json=runs_json / "exp4_lstm_T4.json")
    s_t12 = train_landmark_model(features_dir, arch="lstm", seq_len=12, epochs=lm_epochs, lr=1e-3, run_name="exp4_lstm_T12", out_json=runs_json / "exp4_lstm_T12.json")

    exp4 = {
        "MLP lr=1e-4": _eval_lm(s_lr_low, features_dir),
        "MLP lr=1e-3": exp1["Landmark MLP"],
        "MLP lr=1e-2": _eval_lm(s_lr_high, features_dir),
        "LSTM T=4": _eval_lm(s_t4, features_dir),
        "LSTM T=8": exp1["Landmark LSTM (T=8)"],
        "LSTM T=12": _eval_lm(s_t12, features_dir),
    }

    # Exp 5: Multi-Seed Stability (Seeds 42, 123, 2026)
    print("\n=== EXP 5: Multi-Seed Stability (Seeds 42, 123, 2026) ===")
    cnn_seeds = [exp1["ResNet-50 (V5)"]]
    mlp_seeds = [exp1["Landmark MLP"]]
    for sd in (123, 2026):
        sc = train_cnn(poses_dir, "resnet50", "V5_partial", "full", epochs=cnn_epochs, batch_size=cnn_batch, lr=3e-4, seed=sd, run_name=f"exp5_r50_s{sd}", out_json=runs_json / f"exp5_r50_s{sd}.json")
        sm = train_landmark_model(features_dir, arch="mlp", epochs=lm_epochs, seed=sd, run_name=f"exp5_mlp_s{sd}", out_json=runs_json / f"exp5_mlp_s{sd}.json")
        cnn_seeds.append(_eval_cnn(sc, poses_dir))
        mlp_seeds.append(_eval_lm(sm, features_dir))

    exp5 = {
        "seeds": [42, 123, 2026],
        "resnet50_V5": {
            k: {"mean": round(float(np.mean([r[k] for r in cnn_seeds])), 4), "std": round(float(np.std([r[k] for r in cnn_seeds])), 4)}
            for k in ("accuracy", "macro_f1", "neutral_ftr")
        },
        "landmark_mlp": {
            k: {"mean": round(float(np.mean([r[k] for r in mlp_seeds])), 4), "std": round(float(np.std([r[k] for r in mlp_seeds])), 4)}
            for k in ("accuracy", "macro_f1", "neutral_ftr")
        },
    }

    suite = {
        "device": device_summary(device),
        "exp1_architecture": exp1,
        "exp2_transfer_learning": exp2,
        "exp3_augmentation": exp3,
        "exp4_hyperparams": exp4,
        "exp5_multiseed": exp5,
    }
    (RESULTS_DIR / "a100_suite_results.json").write_text(json.dumps(suite, indent=2), encoding="utf-8")
    plot_ablation_dashboard(suite, FIGURES_DIR / "a100_ablation_dashboard.png")

    # Regenerate full primary benchmark + confusion matrices + Grad-CAM + feature importance + failure gallery
    run_primary_benchmark(poses_dir=poses_dir, features_dir=features_dir)
    print("\n=== A100 SUITE COMPLETE ===")
    return suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full MGSC 673 A100 Meme Mirror experiment suite.")
    parser.add_argument("--poses-dir", type=Path, default=POSES_DIR)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--cnn-epochs", type=int, default=20)
    parser.add_argument("--lm-epochs", type=int, default=50)
    parser.add_argument("--cnn-batch", type=int, default=32)
    parser.add_argument("--force-reextract", action="store_true")
    args = parser.parse_args()

    run_suite(
        poses_dir=args.poses_dir,
        features_dir=args.features_dir,
        cnn_epochs=args.cnn_epochs,
        lm_epochs=args.lm_epochs,
        cnn_batch=args.cnn_batch,
        force_reextract=args.force_reextract,
    )


if __name__ == "__main__":
    main()
