"""Meme Mirror Live & Offline Split-Screen Application (Webcam Pose -> Display Matching Meme!).

Displays your live webcam feed on the LEFT and automatically displays the matching meme
photo from `Memes/` on the RIGHT whenever you make one of the 7 learned face/hand poses!

Also supports:
  - `--model landmarks_mlp` (fast, background-invariant — recommended for live laptop use)
  - `--model landmarks_lstm` (temporal 8-frame gesture dynamics)
  - `--model cnn` (end-to-end ResNet-50)
  - `--enable-ide-shortcuts` (optional PyAutoGUI IDE hotkey dispatch with cooldown & FAILSAFE)
  - `--from-test-split` / `--video <clip.mp4>` (headless offline split-screen MP4 + keyframe
    strip generation so Step 5 runs reproducibly inside the submission `.ipynb`!)
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from config import (
    DEMO_DIR,
    DISPLAY_NAMES,
    FIGURES_DIR,
    NUM_CLASSES,
    POSE_CLASSES,
    POSES_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    RUNS_DIR,
    get_device,
    meme_image_path,
    to_rel_path,
)
from landmark_features import PoseLandmarkExtractor
from solution1_cnn import build_cnn_model, build_transforms
from solution2_landmarks_nn import LandmarkLSTM, LandmarkMLP


def load_meme_display_deck(panel_size: int = 480) -> Dict[int, np.ndarray]:
    """Preload all 7 meme photos (+ neutral card) as crisp square BGR panels for instant display."""
    deck: Dict[int, np.ndarray] = {}
    for cls in POSE_CLASSES:
        cid = int(cls["id"])
        p = meme_image_path(cid)
        canvas = np.full((panel_size, panel_size, 3), 24, dtype=np.uint8)
        if p is None or not p.exists():
            cv2.putText(canvas, "MAKE A MEME POSE!", (75, panel_size // 2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (230, 230, 230), 2)
            cv2.putText(canvas, "(Neutral — waiting for expression/gesture)", (48, panel_size // 2 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (150, 150, 150), 1)
            deck[cid] = canvas
            continue

        rgba = np.array(Image.open(p).convert("RGBA"))
        alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
        bg = np.full_like(rgba[:, :, :3], 245, dtype=np.float32)
        rgb = (rgba[:, :, :3].astype(np.float32) * alpha + bg * (1.0 - alpha)).astype(np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Aspect-preserving fit inside square display panel
        h, w = bgr.shape[:2]
        scale = min((panel_size - 24) / max(1, w), (panel_size - 64) / max(1, h))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        x0 = (panel_size - nw) // 2
        y0 = (panel_size - 48 - nh) // 2 + 10
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
        cv2.putText(
            canvas,
            f"MATCHED: {cls['display_name']}",
            (18, panel_size - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (80, 240, 150),
            2,
        )
        deck[cid] = canvas
    return deck


class TemporalSmoother:
    """Smooths frame-to-frame predictions so the displayed meme never flickers."""

    def __init__(self, window_size: int = 5, conf_thresh: float = 0.55) -> None:
        self.window: deque[int] = deque(maxlen=window_size)
        self.conf_thresh = conf_thresh

    def update(self, pred_cid: int, conf: float) -> int:
        chosen = pred_cid if conf >= self.conf_thresh else 0
        self.window.append(chosen)
        most_common, _count = Counter(self.window).most_common(1)[0]
        return int(most_common)


class MemePredictor:
    """Unified live predictor wrapping Solution 1 (ResNet-50) or Solution 2 (Landmark MLP/LSTM)."""

    def __init__(self, backend: str = "landmarks_mlp", weights: Optional[Path] = None) -> None:
        self.backend = backend
        self.device = get_device()
        self.extractor: Optional[PoseLandmarkExtractor] = None
        self.seq_buf: deque[np.ndarray] = deque(maxlen=8)

        if backend == "cnn":
            w = weights or (RUNS_DIR / "solution1_cnn" / "exp1_resnet50_V5" / "best_cnn.pth")
            ckpt = torch.load(w, map_location=self.device, weights_only=True)
            self.model = build_cnn_model(backbone=ckpt["backbone"], mode="V4_scratch", num_classes=NUM_CLASSES)
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.to(self.device).eval()
            self.tf = build_transforms("none", is_train=False)
        else:
            arch = "lstm" if backend == "landmarks_lstm" else "mlp"
            default_w = RUNS_DIR / "solution2_landmarks" / f"exp1_landmarks_{arch}{'_T8' if arch == 'lstm' else ''}" / f"best_{arch}.pth"
            w = weights or default_w
            ckpt = torch.load(w, map_location=self.device, weights_only=False)
            self.mean = ckpt["mean"].astype(np.float32)
            self.std = ckpt["std"].astype(np.float32)
            self.seq_len = int(ckpt["seq_len"])
            self.seq_buf = deque(maxlen=self.seq_len)
            self.model = (
                LandmarkLSTM(in_dim=int(ckpt["in_dim"]), num_classes=NUM_CLASSES)
                if arch == "lstm"
                else LandmarkMLP(in_dim=int(ckpt["in_dim"]), num_classes=NUM_CLASSES)
            )
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.to(self.device).eval()
            self.extractor = PoseLandmarkExtractor()

    def close(self) -> None:
        if self.extractor is not None:
            self.extractor.close()

    def predict_bgr(self, frame_bgr: np.ndarray) -> Tuple[int, float, Dict[str, object]]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        overlay: Dict[str, object] = {}

        with torch.no_grad():
            if self.backend == "cnn":
                x = self.tf(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
                probs = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()
            else:
                vec, overlay = self.extractor.extract_from_rgb(rgb)
                vec_n = (vec - self.mean) / self.std
                if self.backend == "landmarks_lstm":
                    self.seq_buf.append(vec_n)
                    seq = list(self.seq_buf)
                    while len(seq) < self.seq_len:
                        seq.insert(0, seq[0])
                    x = torch.from_numpy(np.stack(seq, axis=0)).unsqueeze(0).to(self.device)
                else:
                    x = torch.from_numpy(vec_n).unsqueeze(0).to(self.device)
                probs = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()

        cid = int(probs.argmax())
        return cid, float(probs[cid]), overlay


def render_split_frame(
    webcam_bgr: np.ndarray,
    meme_panel: np.ndarray,
    pred_cid: int,
    conf: float,
    fps: float,
    backend: str,
    overlay: Dict[str, object],
    draw_landmarks: bool = True,
) -> np.ndarray:
    """Compose left (live webcam + HUD) | right (matched meme photo) split-screen frame."""
    panel_h = meme_panel.shape[0]
    cam = webcam_bgr.copy()

    if draw_landmarks and overlay:
        h, w = cam.shape[:2]
        for h_pts in overlay.get("hand_pts", []):
            for pt in h_pts:
                cv2.circle(cam, (int(pt[0] * w), int(pt[1] * h)), 3, (0, 230, 255), -1)

    ch, cw = cam.shape[:2]
    cam_resized = cv2.resize(cam, (int(cw * panel_h / ch), panel_h))

    cv2.putText(
        cam_resized,
        f"{backend} | {fps:.1f} FPS",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        cam_resized,
        f"Pose: {DISPLAY_NAMES[pred_cid]} ({conf:.2f})",
        (14, panel_h - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (80, 240, 150) if pred_cid != 0 else (200, 200, 200),
        2,
    )
    return np.hstack([cam_resized, meme_panel])


def run_offline_test_showcase(
    poses_dir: Path = POSES_DIR,
    backend: str = "landmarks_mlp",
    weights: Optional[Path] = None,
    out_video: Path = DEMO_DIR / "meme_mirror_test_demo.mp4",
    out_strip: Path = FIGURES_DIR / "meme_mirror_demo_strip.png",
) -> Dict[str, object]:
    """[IN-COURSE: Step 5] Build a reproducible split-screen Webcam | Matched Meme showcase
    from the strictly held-out test split (runs headlessly on Colab/A100 or locally!).
    """
    manifest = poses_dir / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing {manifest}")

    test_rows: List[Tuple[Path, int]] = []
    with manifest.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                test_rows.append((PROJECT_ROOT / row["rel_path"], int(row["class_id"])))

    # Sample up to 12 evenly spaced frames per class for a brisk ~8-second showcase MP4
    by_cls: Dict[int, List[Path]] = {}
    for p, cid in test_rows:
        by_cls.setdefault(cid, []).append(p)

    predictor = MemePredictor(backend=backend, weights=weights)
    deck = load_meme_display_deck(panel_size=420)
    smoother = TemporalSmoother(window_size=3, conf_thresh=0.50)

    out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    strip_panels: List[Tuple[str, np.ndarray]] = []
    n_frames = 0
    correct = 0

    try:
        for cid in range(NUM_CLASSES):
            paths = by_cls.get(cid, [])
            if not paths:
                continue
            idxs = np.linspace(0, len(paths) - 1, min(12, len(paths)), dtype=int)
            smoother.window.clear()
            captured_keyframe = False
            for idx in idxs:
                bgr = cv2.imread(str(paths[idx]))
                if bgr is None:
                    continue
                t0 = time.perf_counter()
                pred_cid, conf, overlay = predictor.predict_bgr(bgr)
                fps = 1.0 / max(1e-6, time.perf_counter() - t0)
                shown_cid = smoother.update(pred_cid, conf)
                if shown_cid == cid:
                    correct += 1
                n_frames += 1

                split_frame = render_split_frame(bgr, deck[shown_cid], shown_cid, conf, fps, backend, overlay)
                if writer is None:
                    sh, sw = split_frame.shape[:2]
                    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (sw, sh))
                writer.write(split_frame)

                if not captured_keyframe and cid != 0 and idx == idxs[len(idxs) // 2]:
                    strip_panels.append((f"User: {DISPLAY_NAMES[cid]} -> Shown: {DISPLAY_NAMES[shown_cid]} ({conf:.2f})", cv2.cvtColor(split_frame, cv2.COLOR_BGR2RGB)))
                    captured_keyframe = True
    finally:
        if writer is not None:
            writer.release()
        predictor.close()

    if strip_panels:
        cols = 2
        rows = int(np.ceil(len(strip_panels) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(15, 3.6 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (title, img_rgb) in zip(axes.flat, strip_panels):
            ax.imshow(img_rgb)
            ax.set_title(title, fontsize=10, fontweight="bold")
        fig.suptitle(f"Step 5 Meme Mirror Showcase — Live Pose Input (Left) vs. Displayed Meme Photo (Right) [{backend}]", fontsize=13, fontweight="bold")
        fig.tight_layout()
        out_strip.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_strip, dpi=140, bbox_inches="tight")
        plt.close(fig)

    summary = {
        "backend": backend,
        "frames_rendered": n_frames,
        "smoothed_accuracy": round(correct / max(1, n_frames), 4),
        "output_video": to_rel_path(out_video),
        "output_strip": to_rel_path(out_strip),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "meme_mirror_demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def run_live_webcam(
    backend: str = "landmarks_mlp",
    weights: Optional[Path] = None,
    camera_idx: int = 0,
    conf_thresh: float = 0.60,
    enable_ide_shortcuts: bool = False,
    cooldown_sec: float = 3.0,
) -> None:
    """Launch live split-screen Meme Mirror (Left: Webcam | Right: Matched Meme Photo)."""
    predictor = MemePredictor(backend=backend, weights=weights)
    deck = load_meme_display_deck(panel_size=480)
    smoother = TemporalSmoother(window_size=5, conf_thresh=conf_thresh)
    last_fired: Dict[int, float] = {}

    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        predictor.close()
        raise RuntimeError(f"Could not open webcam index {camera_idx}.")

    print(f"Meme Mirror live ({backend}, ide_shortcuts={enable_ide_shortcuts}). Press 'q' to quit.")
    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            t0 = time.perf_counter()
            pred_cid, conf, overlay = predictor.predict_bgr(frame)
            fps = 1.0 / max(1e-6, time.perf_counter() - t0)
            shown_cid = smoother.update(pred_cid, conf)

            if enable_ide_shortcuts and shown_cid != 0:
                now = time.monotonic()
                if now - last_fired.get(shown_cid, -1e9) >= cooldown_sec:
                    hk = POSE_CLASSES[shown_cid]["hotkey"]
                    if hk:
                        import pyautogui
                        pyautogui.FAILSAFE = True
                        pyautogui.hotkey(*hk)
                        print(f"[IDE SHORTCUT] {DISPLAY_NAMES[shown_cid]} -> {POSE_CLASSES[shown_cid]['ide_action']}")
                        last_fired[shown_cid] = now

            split = render_split_frame(frame, deck[shown_cid], shown_cid, conf, fps, backend, overlay)
            cv2.imshow("Meme Mirror (MGSC 673)", split)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        predictor.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Meme Mirror: Webcam Pose -> Display Matching Meme Photo.")
    parser.add_argument("--model", choices=["landmarks_mlp", "landmarks_lstm", "cnn"], default="landmarks_mlp")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.60)
    parser.add_argument("--enable-ide-shortcuts", action="store_true")
    parser.add_argument("--from-test-split", action="store_true", help="Headless Step 5 demo video from held-out test split.")
    args = parser.parse_args()

    if args.from_test_split:
        run_offline_test_showcase(backend=args.model, weights=args.weights)
    else:
        run_live_webcam(
            backend=args.model,
            weights=args.weights,
            camera_idx=args.camera,
            conf_thresh=args.conf,
            enable_ide_shortcuts=args.enable_ide_shortcuts,
        )


if __name__ == "__main__":
    main()
