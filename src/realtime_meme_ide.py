"""Real-Time & Offline Video Meme-Driven IDE Prototype (Webcam / Video -> Detector -> Debounced IDE Shortcut).

Course Alignment Audit (MGSC 673):
----------------------------------
[IN-COURSE]
- Lab (`YOLO_video.ipynb`): OpenCV `cv2.VideoCapture` / `cv2.VideoWriter` frame-by-frame
  inference loop and real-time bounding-box visualization.
- Lecture 9 (Object Detection): Supports switching between Single-Stage YOLOv11
  (recommended for real-time >30 FPS) and Two-Stage Faster R-CNN ResNet-50 FPN.
- Lecture 11 (AI Safety & Human-in-the-Loop Governance): Defaults to safe `--dry-run`
  mode so unintended OS keystrokes never fire without explicit user opt-in; displays
  a visual stability progress bar and keeps `pyautogui.FAILSAFE = True`.

[OUT-OF-TEXTBOOK]
- Temporal Debounce / Stability Window (`hold_frames` consecutive high-confidence
  frames required before firing) + per-class cooldown (`cooldown_sec`), inspired by
  touchless webcam shortcut controllers (e.g., MIR39X/LazyHands).
- Headless offline video-processing mode (`--video` / `--make-synthetic-demo`) with
  JSON trigger timeline export and visual keyframe strip for reproducible `.ipynb` grading!
- OS-level hotkey dispatch via `pyautogui.hotkey(...)`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

from config import (
    DEMO_DIR,
    DISPLAY_NAMES,
    FIGURES_DIR,
    IMAGE_SIZE,
    MEME_CLASSES,
    NUM_CLASSES,
    RESULTS_DIR,
    RUNS_DIR,
    get_device,
    to_rel_path,
)
from solution2_fasterrcnn import build_fasterrcnn_model
from synthetic_dataset import (
    apply_camera_postprocess,
    load_clean_templates,
    make_procedural_background,
    render_meme_card,
    warp_and_paste_card,
)


class TemporalActionTrigger:
    """[OUT-OF-TEXTBOOK] Prevents single-frame false positives and hotkey spamming.

    A command fires ONLY when the same meme class is detected above `conf_thresh`
    for `hold_frames` consecutive frames AND at least `cooldown_sec` have elapsed
    since that meme last triggered an action.
    """

    def __init__(self, hold_frames: int = 5, cooldown_sec: float = 3.0) -> None:
        self.hold_frames = hold_frames
        self.cooldown_sec = cooldown_sec
        self.window: deque[Optional[int]] = deque(maxlen=hold_frames)
        self.last_fired: Dict[int, float] = {}

    def update(self, top_class_id: Optional[int], now: Optional[float] = None) -> Tuple[Optional[int], float]:
        """Return (triggered_class_id_or_None, stability_progress_0_to_1)."""
        ts = time.monotonic() if now is None else now

        if top_class_id is None:
            self.window.append(None)
            return None, 0.0

        # Do not accumulate stale streak frames while this class is still in cooldown
        last_t = self.last_fired.get(top_class_id, -1e9)
        if ts - last_t < self.cooldown_sec:
            self.window.clear()
            return None, 0.0

        self.window.append(top_class_id)

        streak = 0
        for cid in reversed(self.window):
            if cid == top_class_id:
                streak += 1
            else:
                break

        progress = min(1.0, streak / self.hold_frames)
        if streak >= self.hold_frames:
            self.last_fired[top_class_id] = ts
            self.window.clear()
            return top_class_id, 1.0
        return None, progress


def dispatch_ide_command(class_id: int, execute: bool = False) -> str:
    """Trigger (or dry-run log) the IDE shortcut mapped to `class_id`."""
    meta = MEME_CLASSES[class_id]
    action = str(meta["ide_action"])
    hotkey = [str(k) for k in meta["hotkey"]]
    label = f"{meta['display_name']} -> {action} ({'+'.join(hotkey)})"

    if not execute:
        print(f"[DRY-RUN] Would trigger: {label}")
        return f"DRY-RUN: {action}"

    # [OUT-OF-TEXTBOOK] Lazy import PyAutoGUI only when live OS execution is enabled.
    import pyautogui

    # [IN-COURSE: Lecture 11 AI Safety] Keep failsafe enabled: slam mouse to corner to abort!
    pyautogui.FAILSAFE = True
    pyautogui.hotkey(*hotkey)
    print(f"[EXECUTED] Triggered: {label}")
    return f"FIRED: {action}"


def create_synthetic_demo_video(
    out_path: Path = DEMO_DIR / "synthetic_webcam_demo.mp4",
    fps: int = 15,
    meme_sequence: Tuple[int, ...] = (0, 1, 4, 5),
) -> Path:
    """[OUT-OF-TEXTBOOK] Generate a realistic 10-second simulated desk webcam clip for headless Step 5 demo."""
    rng = np.random.default_rng(909)
    templates = load_clean_templates()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (IMAGE_SIZE, IMAGE_SIZE))
    base_bg = make_procedural_background(IMAGE_SIZE, rng, hard=False)

    # Sequence: 1.0s empty desk, then for each meme: 1.5s holding meme card + 0.8s empty desk
    schedule: List[Optional[int]] = [None] * fps
    for cid in meme_sequence:
        schedule.extend([cid] * int(fps * 1.5))
        schedule.extend([None] * int(fps * 0.8))

    cached_cards = {cid: render_meme_card(templates[cid], rng, aug_mode="full")[0] for cid in meme_sequence}

    for f_idx, cid in enumerate(schedule):
        frame = base_bg.copy()
        if cid is not None:
            # Gentle deterministic hand jitter across consecutive frames
            f_rng = np.random.default_rng(5000 + cid * 100 + (f_idx // 3))
            frame, _, _, _ = warp_and_paste_card(frame, cached_cards[cid], [], f_rng, hard=False, aug_mode="full")
        frame = apply_camera_postprocess(frame, rng, hard=False, aug_mode="full")
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    writer.release()
    print(f"[Demo Video] Created {len(schedule)} frames ({len(schedule)/fps:.1f}s) at {to_rel_path(out_path)}")
    return out_path


def _load_detector(backend: str, weights: Optional[Path], frcnn_variant: str = "v2"):
    device = get_device()
    if backend == "yolo":
        if weights is None:
            # Prefer A100 YOLOv11s best weights, else fallback to YOLOv11n
            cand_s = RUNS_DIR / "solution1_yolo" / "exp1_yolo11s" / "weights" / "best.pt"
            cand_n = RUNS_DIR / "solution1_yolo" / "yolo11n_memes" / "weights" / "best.pt"
            weights = cand_s if cand_s.exists() else cand_n
        yolo_model = YOLO(str(weights))
        dev_str = "0" if device.type == "cuda" else ("mps" if device.type == "mps" else "cpu")
        return device, dev_str, yolo_model, None
    else:
        if weights is None:
            cand_v2 = RUNS_DIR / "solution2_fasterrcnn" / "exp1_frcnn_r50v2_L2" / "best_fasterrcnn.pth"
            cand_v1 = RUNS_DIR / "solution2_fasterrcnn" / "best_fasterrcnn.pth"
            weights = cand_v2 if cand_v2.exists() else cand_v1
            if weights == cand_v1:
                frcnn_variant = "v1"
        frcnn_model = build_fasterrcnn_model(NUM_CLASSES, pretrained=False, variant=frcnn_variant)
        frcnn_model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        frcnn_model.to(device).eval()
        return device, device.type, None, frcnn_model


def _infer_frame(frame_bgr: np.ndarray, device, dev_str, yolo_model, frcnn_model, conf_thresh: float) -> List[Tuple[np.ndarray, float, int]]:
    detections: List[Tuple[np.ndarray, float, int]] = []
    if yolo_model is not None:
        res = yolo_model.predict(frame_bgr, imgsz=IMAGE_SIZE, conf=conf_thresh, device=dev_str, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            for b, sc, cl in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                res.boxes.cls.cpu().numpy().astype(int),
            ):
                detections.append((b, float(sc), int(cl)))
    else:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inp = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
        with torch.no_grad():
            out = frcnn_model([inp])[0]
        for b, sc, cl in zip(
            out["boxes"].cpu().numpy(),
            out["scores"].cpu().numpy(),
            out["labels"].cpu().numpy().astype(int),
        ):
            if sc >= conf_thresh and cl >= 1:
                detections.append((b, float(sc), int(cl) - 1))
    detections.sort(key=lambda d: d[1], reverse=True)
    return detections


def _annotate_frame(frame: np.ndarray, detections, backend: str, fps: float, progress: float, banner_text: str, execute: bool) -> np.ndarray:
    out = frame.copy()
    for box, sc, cid in detections:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(out, (x1, y1), (x2, y2), (16, 185, 129), 2)
        cv2.putText(
            out,
            f"{DISPLAY_NAMES[cid]} {sc:.2f}",
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (16, 185, 129),
            2,
        )
    cv2.putText(
        out,
        f"Backend: {backend.upper()} | {fps:.1f} FPS | Mode: {'LIVE' if execute else 'DRY-RUN'}",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
    )
    if progress > 0:
        bar_w = int(220 * progress)
        cv2.rectangle(out, (16, 46), (236, 64), (60, 60, 60), -1)
        cv2.rectangle(out, (16, 46), (16 + bar_w, 64), (37, 99, 235), -1)
    if banner_text:
        cv2.putText(out, banner_text, (16, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (0, 215, 255), 2)
    return out


def process_video_offline(
    video_path: Path,
    output_video: Path = DEMO_DIR / "meme_ide_annotated_demo.mp4",
    backend: str = "yolo",
    weights: Optional[Path] = None,
    conf_thresh: float = 0.65,
    hold_frames: int = 5,
    cooldown_sec: float = 2.0,
    frcnn_variant: str = "v2",
) -> Dict[str, object]:
    """[IN-COURSE: YOLO_video.ipynb] Headless video inference + debounced IDE command timeline."""
    device, dev_str, yolo_model, frcnn_model = _load_detector(backend, weights, frcnn_variant=frcnn_variant)
    trigger = TemporalActionTrigger(hold_frames=hold_frames, cooldown_sec=cooldown_sec)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video: {video_path}")

    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), vid_fps, (w, h))

    events: List[Dict[str, object]] = []
    keyframes: List[Tuple[str, np.ndarray]] = []
    frame_idx = 0
    banner_text = ""
    banner_until = -1.0
    latencies: List[float] = []

    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            vid_t = frame_idx / vid_fps
            t0 = time.perf_counter()
            detections = _infer_frame(frame, device, dev_str, yolo_model, frcnn_model, conf_thresh)
            dt = max(1e-6, time.perf_counter() - t0)
            latencies.append(dt * 1000.0)

            top_cid = detections[0][2] if detections else None
            fired_cid, progress = trigger.update(top_cid, now=vid_t)
            if fired_cid is not None:
                meta = MEME_CLASSES[fired_cid]
                banner_text = f"TRIGGERED: {meta['ide_action']} ({'+'.join(meta['hotkey'])})"
                banner_until = vid_t + 1.2
                events.append(
                    {
                        "frame": frame_idx,
                        "timestamp_sec": round(vid_t, 2),
                        "class_id": fired_cid,
                        "meme": str(meta["display_name"]),
                        "ide_action": str(meta["ide_action"]),
                        "hotkey": "+".join(str(k) for k in meta["hotkey"]),
                        "confidence": round(detections[0][1], 3) if detections else 0.0,
                    }
                )

            active_banner = banner_text if vid_t <= banner_until else ""
            annotated = _annotate_frame(frame, detections, backend, 1.0 / dt, progress, active_banner, execute=False)
            writer.write(annotated)

            if fired_cid is not None and len(keyframes) < 4:
                keyframes.append(
                    (
                        f"t={vid_t:.1f}s | {MEME_CLASSES[fired_cid]['display_name']}\n-> {MEME_CLASSES[fired_cid]['ide_action']}",
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    )
                )
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    # Save keyframe strip for notebook & report embedding
    if keyframes:
        fig, axes = plt.subplots(1, len(keyframes), figsize=(4.2 * len(keyframes), 4.4))
        if len(keyframes) == 1:
            axes = [axes]
        for ax, (title, img_rgb) in zip(axes, keyframes):
            ax.imshow(img_rgb)
            ax.set_title(title, fontsize=9.5, fontweight="bold")
            ax.axis("off")
        fig.suptitle(f"Step 5 Meme-Driven IDE Video Demo — Triggered Commands ({backend.upper()})", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES_DIR / "demo_video_timeline.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

    summary = {
        "input_video": to_rel_path(video_path),
        "output_video": to_rel_path(output_video),
        "backend": backend,
        "frames_processed": frame_idx,
        "mean_inference_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "mean_fps": round(1000.0 / max(1e-6, float(np.mean(latencies))), 1) if latencies else 0.0,
        "hold_frames": hold_frames,
        "cooldown_sec": cooldown_sec,
        "conf_thresh": conf_thresh,
        "triggered_events": events,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "demo_trigger_events.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def run_webcam_loop(
    backend: str = "yolo",
    weights: Optional[Path] = None,
    camera_idx: int = 0,
    conf_thresh: float = 0.65,
    hold_frames: int = 5,
    cooldown_sec: float = 3.0,
    execute: bool = False,
) -> None:
    """Open live webcam feed, detect meme cards, and dispatch debounced IDE shortcuts."""
    device, dev_str, yolo_model, frcnn_model = _load_detector(backend, weights)
    trigger = TemporalActionTrigger(hold_frames=hold_frames, cooldown_sec=cooldown_sec)
    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam index {camera_idx}.")

    banner_text = ""
    banner_until = 0.0
    print(f"Meme-Driven IDE running ({backend} on {dev_str}, execute={execute}). Press 'q' to quit.")

    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            detections = _infer_frame(frame, device, dev_str, yolo_model, frcnn_model, conf_thresh)
            fps = 1.0 / max(1e-6, time.perf_counter() - t0)

            top_cid = detections[0][2] if detections else None
            fired_cid, progress = trigger.update(top_cid)
            if fired_cid is not None:
                banner_text = dispatch_ide_command(fired_cid, execute=execute)
                banner_until = time.monotonic() + 2.0

            active_banner = banner_text if time.monotonic() < banner_until else ""
            annotated = _annotate_frame(frame, detections, backend, fps, progress, active_banner, execute=execute)
            cv2.imshow("Meme-Driven IDE (MGSC 673)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time & offline video Meme-Driven IDE prototype.")
    parser.add_argument("--model", choices=["yolo", "fasterrcnn"], default="yolo")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video", type=Path, default=None, help="Run headless offline inference on an MP4 video.")
    parser.add_argument("--output-video", type=Path, default=DEMO_DIR / "meme_ide_annotated_demo.mp4")
    parser.add_argument("--make-synthetic-demo", action="store_true", help="Generate a simulated desk demo MP4 and run inference.")
    parser.add_argument("--conf", type=float, default=0.65)
    parser.add_argument("--hold-frames", type=int, default=5)
    parser.add_argument("--cooldown", type=float, default=3.0)
    parser.add_argument("--execute", action="store_true", help="Fire live OS shortcuts via PyAutoGUI (default: dry-run).")
    args = parser.parse_args()

    if args.make_synthetic_demo:
        vid = create_synthetic_demo_video()
        process_video_offline(vid, args.output_video, backend=args.model, weights=args.weights, conf_thresh=args.conf, hold_frames=args.hold_frames, cooldown_sec=args.cooldown)
    elif args.video is not None:
        process_video_offline(args.video, args.output_video, backend=args.model, weights=args.weights, conf_thresh=args.conf, hold_frames=args.hold_frames, cooldown_sec=args.cooldown)
    else:
        run_webcam_loop(
            backend=args.model,
            weights=args.weights,
            camera_idx=args.camera,
            conf_thresh=args.conf,
            hold_frames=args.hold_frames,
            cooldown_sec=args.cooldown,
            execute=args.execute,
        )


if __name__ == "__main__":
    main()
