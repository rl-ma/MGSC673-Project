"""Full MGSC 673 A100 Experiment Suite Runner (Resumable & Multi-Ablation).

Designed for NVIDIA A100 GPU (Google Colab A100 or Linux CUDA server), running the
complete set of course-aligned experiments in ~15-25 minutes total:
  - Data Prep: 2,000 train / 400 val / 400 hard test with real COCO val2017 backgrounds
               (or procedural fallback if offline) + augmentation ablation train splits.
  - Exp 1 (Architecture & Scale — Lecture 9): YOLOv11n vs. YOLOv11s vs. Faster R-CNN R50 FPN v2.
  - Exp 2 (Transfer Learning & Freezing — Transfer_Learning2.ipynb V2-V5):
      * YOLOv11n: From-Scratch vs. Frozen Backbone (freeze=10) vs. Full Fine-Tune
      * Faster R-CNN R50 FPN v2: trainable_backbone_layers in {0, 2, 5}
  - Exp 3 (Data Augmentation Ablation — Proposal promise): none vs. photo_only vs. geo_only vs. full.
  - Exp 4 (Hyperparameters — Lectures 5-6): Batch size {8, 32, 64} and LR {1e-4, 1e-3, 1e-2}.
  - Exp 5 (Multi-Seed Stability): 3 seeds (42, 123, 2026) reporting mean +/- std.

Usage on A100:
    python src/run_a100_suite.py --use-coco-bg
Quick local smoke test:
    python src/run_a100_suite.py --fast-smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

from benchmark import (
    evaluate_predictions,
    load_ground_truth,
    resolve_project_path,
    run_primary_benchmark,
)
from config import (
    BG_DIR,
    DATA_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    device_summary,
    get_device,
)
from solution1_yolo import predict_yolo, train_yolo
from solution2_fasterrcnn import predict_fasterrcnn, train_fasterrcnn
from synthetic_dataset import build_dataset, download_coco_val_backgrounds


def _eval_yolo_run(summary: Dict[str, object], test_paths: List[Path], test_gts: List[Dict[str, np.ndarray]], conf: float = 0.50) -> Dict[str, object]:
    device = get_device()
    w = resolve_project_path(str(summary["best_weights"]))
    preds, lats = predict_yolo(w, test_paths, device=device, conf=0.01)
    ev = evaluate_predictions(preds, test_gts, lats, conf_thresh=conf)
    return {
        "name": summary["solution"],
        "weights": summary["best_weights"],
        "train_seconds": summary["train_seconds"],
        "params": summary["total_params"],
        "size_mb": summary["model_size_mb"],
        "mAP50": ev["mAP50"],
        "mAP50_95": ev["mAP50_95"],
        "precision": ev["precision"],
        "recall": ev["recall"],
        "f1": ev["f1"],
        "mean_iou": ev["mean_iou"],
        "negative_frame_fpr": ev["negative_frame_fpr"],
        "latency_mean_ms": ev["latency_mean_ms"],
        "fps": ev["fps"],
    }


def _eval_frcnn_run(summary: Dict[str, object], test_paths: List[Path], test_gts: List[Dict[str, np.ndarray]], conf: float = 0.50) -> Dict[str, object]:
    device = get_device()
    w = resolve_project_path(str(summary["best_weights"]))
    preds, lats = predict_fasterrcnn(w, test_paths, device=device, conf=0.01, variant=str(summary.get("variant", "v2")))
    ev = evaluate_predictions(preds, test_gts, lats, conf_thresh=conf)
    return {
        "name": summary["solution"],
        "weights": summary["best_weights"],
        "train_seconds": summary["train_seconds"],
        "params": summary["total_params"],
        "size_mb": summary["model_size_mb"],
        "mAP50": ev["mAP50"],
        "mAP50_95": ev["mAP50_95"],
        "precision": ev["precision"],
        "recall": ev["recall"],
        "f1": ev["f1"],
        "mean_iou": ev["mean_iou"],
        "negative_frame_fpr": ev["negative_frame_fpr"],
        "latency_mean_ms": ev["latency_mean_ms"],
        "fps": ev["fps"],
    }


def plot_ablation_dashboard(suite: Dict[str, object], out_path: Path) -> None:
    """Plot a 2x2 summary dashboard across all 4 A100 ablation experiments."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

    # Panel 1: Exp 1 — Architecture & Scale Trade-off (mAP@50:95 vs FPS)
    ax = axes[0, 0]
    exp1 = suite["exp1_architecture"]
    names1 = list(exp1.keys())
    map50_1 = [exp1[k]["mAP50"] for k in names1]
    map95_1 = [exp1[k]["mAP50_95"] for k in names1]
    fps_1 = [exp1[k]["fps"] for k in names1]
    x = np.arange(len(names1))
    w = 0.34
    b1 = ax.bar(x - w / 2, map50_1, w, label="mAP@50", color="#2563eb")
    b2 = ax.bar(x + w / 2, map95_1, w, label="mAP@50:95", color="#0ea5e9")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n({fps:.0f} FPS)" for n, fps in zip(names1, fps_1)], fontsize=8.5)
    ax.set_ylabel("mAP")
    ax.set_title("Exp 1: Architecture & Scale Comparison (Lecture 9)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8)

    # Panel 2: Exp 2 — Transfer Learning & Freezing (Transfer_Learning2.ipynb V2-V5)
    ax = axes[0, 1]
    exp2 = suite["exp2_transfer_freezing"]
    names2 = list(exp2.keys())
    x2 = np.arange(len(names2))
    b1 = ax.bar(x2 - w / 2, [exp2[k]["mAP50"] for k in names2], w, label="mAP@50", color="#10b981")
    b2 = ax.bar(x2 + w / 2, [exp2[k]["mAP50_95"] for k in names2], w, label="mAP@50:95", color="#059669")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x2)
    ax.set_xticklabels(names2, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("mAP")
    ax.set_title("Exp 2: Transfer Learning & Layer Freezing (Lecture 8)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    # Panel 3: Exp 3 — Data Augmentation Ablation (Promised in Proposal!)
    ax = axes[1, 0]
    exp3 = suite["exp3_augmentation"]
    names3 = list(exp3.keys())
    x3 = np.arange(len(names3))
    b1 = ax.bar(x3 - w / 2, [exp3[k]["mAP50"] for k in names3], w, label="mAP@50", color="#f59e0b")
    b2 = ax.bar(x3 + w / 2, [exp3[k]["mAP50_95"] for k in names3], w, label="mAP@50:95", color="#d97706")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x3)
    ax.set_xticklabels(names3, fontsize=9)
    ax.set_ylabel("mAP on Hard Test Set")
    ax.set_title("Exp 3: Data Augmentation Ablation (Proposal Study)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    # Panel 4: Exp 4 — Batch Size & LR Sensitivity (Lectures 5-6)
    ax = axes[1, 1]
    exp4 = suite["exp4_hyperparams"]
    names4 = list(exp4.keys())
    x4 = np.arange(len(names4))
    b1 = ax.bar(x4 - w / 2, [exp4[k]["mAP50"] for k in names4], w, label="mAP@50", color="#7c3aed")
    b2 = ax.bar(x4 + w / 2, [exp4[k]["mAP50_95"] for k in names4], w, label="mAP@50:95", color="#a855f7")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x4)
    ax.set_xticklabels(names4, rotation=18, ha="right", fontsize=8.2)
    ax.set_ylabel("mAP on Hard Test Set")
    ax.set_title("Exp 4: Batch Size & Learning Rate Sensitivity (Lectures 5-6)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle(f"MGSC 673 A100 Experiment & Ablation Dashboard ({suite['device']})", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_suite(
    use_coco_bg: bool = False,
    bg_dir: Path | None = None,
    n_train: int = 2000,
    n_val: int = 400,
    n_test: int = 400,
    yolo_epochs: int = 35,
    frcnn_epochs: int = 12,
    yolo_batch: int = 32,
    frcnn_batch: int = 16,
    include_rtdetr: bool = False,
    fast_smoke: bool = False,
) -> Dict[str, object]:
    """Run all 5 MGSC 673 experiments and generate unified JSON + figures."""
    device = get_device()
    if fast_smoke:
        n_train, n_val, n_test = 28, 10, 14
        yolo_epochs, frcnn_epochs = 2, 1
        yolo_batch, frcnn_batch = 8, 4

    resolved_bg = download_coco_val_backgrounds(BG_DIR) if use_coco_bg else bg_dir

    print("\n=== STAGE 0: Building Main Dataset & Augmentation Ablation Splits ===")
    main_dir = DATA_DIR
    build_dataset(
        out_dir=main_dir,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        aug_mode="full",
        bg_dir=resolved_bg,
        export_obb=True,
        save_figures=True,
    )

    ablation_dirs: Dict[str, Path] = {}
    for aug_mode in ("none", "photo_only", "geo_only"):
        adir = main_dir.parent / f"ablation_{aug_mode}"
        build_dataset(
            out_dir=adir,
            n_train=n_train,
            n_val=n_val,
            n_test=min(40, n_test),  # Evaluation always uses main_dir's held-out hard test split!
            aug_mode=aug_mode,
            bg_dir=resolved_bg,
            save_figures=False,
        )
        ablation_dirs[aug_mode] = adir

    test_paths, test_gts = load_ground_truth(main_dir, split="test")
    main_yaml = main_dir / "data.yaml"
    suite_json_dir = RESULTS_DIR / "a100_runs"
    suite_json_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # EXP 1: Architecture & Scale Trade-off (YOLOv11n vs YOLOv11s vs Faster R-CNN v2)
    # ------------------------------------------------------------------
    print("\n=== EXP 1: Architecture & Scale Trade-off ===")
    s_y11n = train_yolo(main_yaml, "yolo11n.pt", epochs=yolo_epochs, batch_size=yolo_batch, lr0=1e-3, run_name="exp1_yolo11n", out_json=suite_json_dir / "exp1_yolo11n.json")
    s_y11s = train_yolo(main_yaml, "yolo11s.pt", epochs=yolo_epochs, batch_size=yolo_batch, lr0=1e-3, run_name="exp1_yolo11s", out_json=RESULTS_DIR / "solution1_yolo_train.json")
    s_frcnn_l2 = train_fasterrcnn(main_dir, epochs=frcnn_epochs, batch_size=frcnn_batch, lr=2e-4, trainable_backbone_layers=2, variant="v2", run_name="exp1_frcnn_r50v2_L2", out_json=RESULTS_DIR / "solution2_fasterrcnn_train.json")

    exp1 = {
        "YOLOv11n": _eval_yolo_run(s_y11n, test_paths, test_gts),
        "YOLOv11s (Lab)": _eval_yolo_run(s_y11s, test_paths, test_gts),
        "Faster R-CNN v2": _eval_frcnn_run(s_frcnn_l2, test_paths, test_gts),
    }
    if include_rtdetr:
        s_rtdetr = train_yolo(main_yaml, "rtdetr-l.pt", epochs=yolo_epochs, batch_size=max(8, yolo_batch // 2), lr0=2e-4, run_name="exp1_rtdetr_l", out_json=suite_json_dir / "exp1_rtdetr_l.json")
        exp1["RT-DETR-L"] = _eval_yolo_run(s_rtdetr, test_paths, test_gts)

    # ------------------------------------------------------------------
    # EXP 2: Transfer Learning & Layer-Freezing Ablation (Transfer_Learning2.ipynb)
    # ------------------------------------------------------------------
    print("\n=== EXP 2: Transfer Learning & Layer-Freezing Ablation ===")
    s_y_scratch = train_yolo(main_yaml, "yolo11n.yaml", epochs=yolo_epochs, batch_size=yolo_batch, lr0=1e-3, run_name="exp2_yolo11n_scratch", out_json=suite_json_dir / "exp2_yolo11n_scratch.json")
    s_y_frozen = train_yolo(main_yaml, "yolo11n.pt", epochs=yolo_epochs, batch_size=yolo_batch, lr0=1e-3, freeze=10, run_name="exp2_yolo11n_freeze10", out_json=suite_json_dir / "exp2_yolo11n_freeze10.json")
    s_f_l0 = train_fasterrcnn(main_dir, epochs=frcnn_epochs, batch_size=frcnn_batch, lr=2e-4, trainable_backbone_layers=0, variant="v2", run_name="exp2_frcnn_L0_frozen", out_json=suite_json_dir / "exp2_frcnn_L0.json")
    s_f_l5 = train_fasterrcnn(main_dir, epochs=frcnn_epochs, batch_size=frcnn_batch, lr=2e-4, trainable_backbone_layers=5, variant="v2", run_name="exp2_frcnn_L5_full", out_json=suite_json_dir / "exp2_frcnn_L5.json")

    exp2 = {
        "YOLO Scratch (V4)": _eval_yolo_run(s_y_scratch, test_paths, test_gts),
        "YOLO Frozen (V2)": _eval_yolo_run(s_y_frozen, test_paths, test_gts),
        "YOLO Fine-Tune": exp1["YOLOv11n"],
        "FRCNN Frozen L0 (V2)": _eval_frcnn_run(s_f_l0, test_paths, test_gts),
        "FRCNN Partial L2 (V5)": exp1["Faster R-CNN v2"],
        "FRCNN Full L5 (V3)": _eval_frcnn_run(s_f_l5, test_paths, test_gts),
    }

    # ------------------------------------------------------------------
    # EXP 3: Data Augmentation Ablation (Explicitly Promised in Proposal!)
    # ------------------------------------------------------------------
    print("\n=== EXP 3: Data Augmentation Ablation ===")
    s_aug_none = train_yolo(ablation_dirs["none"] / "data.yaml", "yolo11s.pt", epochs=yolo_epochs, batch_size=yolo_batch, lr0=1e-3, use_yolo_aug=False, run_name="exp3_aug_none", out_json=suite_json_dir / "exp3_aug_none.json")
    s_aug_photo = train_yolo(ablation_dirs["photo_only"] / "data.yaml", "yolo11s.pt", epochs=yolo_epochs, batch_size=yolo_batch, lr0=1e-3, use_yolo_aug=False, run_name="exp3_aug_photo", out_json=suite_json_dir / "exp3_aug_photo.json")
    s_aug_geo = train_yolo(ablation_dirs["geo_only"] / "data.yaml", "yolo11s.pt", epochs=yolo_epochs, batch_size=yolo_batch, lr0=1e-3, use_yolo_aug=False, run_name="exp3_aug_geo", out_json=suite_json_dir / "exp3_aug_geo.json")

    exp3 = {
        "No Aug": _eval_yolo_run(s_aug_none, test_paths, test_gts),
        "Photo Only": _eval_yolo_run(s_aug_photo, test_paths, test_gts),
        "Geo Only": _eval_yolo_run(s_aug_geo, test_paths, test_gts),
        "Full Webcam Aug": exp1["YOLOv11s (Lab)"],
    }

    # ------------------------------------------------------------------
    # EXP 4: Batch Size & LR Sensitivity (Lectures 5-6 & Assignment 2)
    # ------------------------------------------------------------------
    print("\n=== EXP 4: Batch Size & LR Sensitivity ===")
    s_b8 = train_yolo(main_yaml, "yolo11n.pt", epochs=yolo_epochs, batch_size=8, lr0=1e-3, run_name="exp4_batch8", out_json=suite_json_dir / "exp4_batch8.json")
    s_b64 = train_yolo(main_yaml, "yolo11n.pt", epochs=yolo_epochs, batch_size=min(64, n_train), lr0=1e-3, run_name="exp4_batch64", out_json=suite_json_dir / "exp4_batch64.json")
    s_lr_low = train_yolo(main_yaml, "yolo11n.pt", epochs=yolo_epochs, batch_size=yolo_batch, lr0=1e-4, run_name="exp4_lr1e4", out_json=suite_json_dir / "exp4_lr1e4.json")
    s_lr_high = train_yolo(main_yaml, "yolo11n.pt", epochs=yolo_epochs, batch_size=yolo_batch, lr0=1e-2, run_name="exp4_lr1e2", out_json=suite_json_dir / "exp4_lr1e2.json")

    exp4 = {
        "Batch=8": _eval_yolo_run(s_b8, test_paths, test_gts),
        f"Batch={yolo_batch} (Base)": exp1["YOLOv11n"],
        f"Batch={min(64, n_train)}": _eval_yolo_run(s_b64, test_paths, test_gts),
        "LR=1e-4": _eval_yolo_run(s_lr_low, test_paths, test_gts),
        "LR=1e-2": _eval_yolo_run(s_lr_high, test_paths, test_gts),
    }

    # ------------------------------------------------------------------
    # EXP 5: Multi-Seed Stability (3 seeds on YOLOv11s)
    # ------------------------------------------------------------------
    print("\n=== EXP 5: Multi-Seed Stability (Seeds 42, 123, 2026) ===")
    seed_runs = [exp1["YOLOv11s (Lab)"]]
    for sd in (123, 2026):
        s_sd = train_yolo(main_yaml, "yolo11s.pt", epochs=yolo_epochs, batch_size=yolo_batch, lr0=1e-3, seed=sd, run_name=f"exp5_yolo11s_seed{sd}", out_json=suite_json_dir / f"exp5_seed{sd}.json")
        seed_runs.append(_eval_yolo_run(s_sd, test_paths, test_gts))

    exp5 = {
        "seeds": [42, 123, 2026],
        "runs": seed_runs,
        "summary": {
            k: {
                "mean": round(float(np.mean([r[k] for r in seed_runs])), 4),
                "std": round(float(np.std([r[k] for r in seed_runs])), 4),
            }
            for k in ("mAP50", "mAP50_95", "precision", "recall", "f1", "negative_frame_fpr")
        },
    }

    suite = {
        "device": device_summary(device),
        "dataset": {"train": n_train, "val": n_val, "test": n_test, "use_coco_bg": use_coco_bg},
        "exp1_architecture": exp1,
        "exp2_transfer_freezing": exp2,
        "exp3_augmentation": exp3,
        "exp4_hyperparams": exp4,
        "exp5_multiseed": exp5,
    }
    (RESULTS_DIR / "a100_suite_results.json").write_text(json.dumps(suite, indent=2), encoding="utf-8")
    plot_ablation_dashboard(suite, FIGURES_DIR / "a100_ablation_dashboard.png")

    # Also regenerate all primary benchmark visuals (CM, PR, sweep, failure gallery, architecture diagram)
    run_primary_benchmark(
        data_dir=main_dir,
        s1_json=RESULTS_DIR / "solution1_yolo_train.json",
        s2_json=RESULTS_DIR / "solution2_fasterrcnn_train.json",
        conf=0.50,
    )
    print("\n=== A100 EXPERIMENT SUITE COMPLETE ===")
    print(f"Saved: {RESULTS_DIR / 'a100_suite_results.json'}")
    print(f"Dashboard: {FIGURES_DIR / 'a100_ablation_dashboard.png'}")
    return suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full MGSC 673 A100 experiment & ablation suite.")
    parser.add_argument("--use-coco-bg", action="store_true", help="Download & use COCO val2017 real backgrounds.")
    parser.add_argument("--bg-dir", type=Path, default=None, help="Existing folder of real background photos.")
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--val", type=int, default=400)
    parser.add_argument("--test", type=int, default=400)
    parser.add_argument("--yolo-epochs", type=int, default=35)
    parser.add_argument("--frcnn-epochs", type=int, default=12)
    parser.add_argument("--yolo-batch", type=int, default=32)
    parser.add_argument("--frcnn-batch", type=int, default=16)
    parser.add_argument("--include-rtdetr", action="store_true", help="Also benchmark RT-DETR-L Transformer detector.")
    parser.add_argument("--fast-smoke", action="store_true", help="Tiny 2-epoch smoke test for local verification.")
    args = parser.parse_args()

    run_suite(
        use_coco_bg=args.use_coco_bg,
        bg_dir=args.bg_dir,
        n_train=args.train,
        n_val=args.val,
        n_test=args.test,
        yolo_epochs=args.yolo_epochs,
        frcnn_epochs=args.frcnn_epochs,
        yolo_batch=args.yolo_batch,
        frcnn_batch=args.frcnn_batch,
        include_rtdetr=args.include_rtdetr,
        fast_smoke=args.fast_smoke,
    )


if __name__ == "__main__":
    main()
