"""Interactive Laptop-Webcam Pose Dataset Collector (Zero-Leakage Multi-Session Splits).

Run locally on your laptop (~2-3 minutes total) to capture real labeled webcam frames
of you performing all 8 poses (neutral + the 7 memes in Memes/).

Why 3 separate sessions per pose?
---------------------------------
Randomly splitting consecutive video frames into train/test causes severe temporal data
leakage (adjacent frames 0.05s apart look nearly identical). Instead, this script records
3 independent takes per pose with slight changes in head angle, distance, and posture:
  - session_01 -> train
  - session_02 -> train (first 65%) / val (last 35%, separated by a 10-frame buffer)
  - session_03 -> strictly held-out test set (unseen take/angle/lighting!)

Controls while running:
  - SPACE: Start 3-second countdown and record the current pose take
  - R:     Redo the current take if you blinked or missed the pose
  - S:     Skip current take
  - Q:     Quit cleanly (already-saved takes remain in data/poses/)
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image

from config import MEMES_DIR, POSE_CLASSES, POSES_DIR, meme_image_path, to_rel_path


def load_meme_preview(class_id: int, height: int = 360) -> np.ndarray:
    """Load the reference meme photo (BGR) scaled to match webcam height for side-by-side guidance."""
    p = meme_image_path(class_id)
    if p is None or not p.exists():
        panel = np.full((height, height, 3), 30, dtype=np.uint8)
        cv2.putText(panel, "NEUTRAL POSE", (55, height // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2)
        cv2.putText(panel, "(Relaxed coding)", (65, height // 2 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (150, 150, 150), 1)
        return panel

    rgba = np.array(Image.open(p).convert("RGBA"))
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    bg = np.full_like(rgba[:, :, :3], 245, dtype=np.float32)
    rgb = (rgba[:, :, :3].astype(np.float32) * alpha + bg * (1.0 - alpha)).astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    h, w = bgr.shape[:2]
    scale = height / max(1, h)
    new_w = max(120, int(w * scale))
    return cv2.resize(bgr, (new_w, height), interpolation=cv2.INTER_AREA)


def compose_guidance_window(
    webcam_bgr: np.ndarray,
    meme_bgr: np.ndarray,
    header: str,
    subheader: str,
    status_color: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Create a clean split-screen window: Live Webcam (left) | Reference Meme (right)."""
    target_h = 420
    wh, ww = webcam_bgr.shape[:2]
    cam_resized = cv2.resize(webcam_bgr, (int(ww * target_h / wh), target_h))
    mh, mw = meme_bgr.shape[:2]
    meme_resized = cv2.resize(meme_bgr, (int(mw * target_h / mh), target_h))

    combined = np.hstack([cam_resized, meme_resized])
    banner = np.full((86, combined.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(banner, header, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.80, status_color, 2)
    cv2.putText(banner, subheader, (16, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (210, 210, 210), 1)
    return np.vstack([banner, combined])


def rebuild_manifest(poses_dir: Path) -> Path:
    """Scan data/poses/{split}/{class_slug}/*.jpg and write manifest.csv with session IDs."""
    rows: List[Dict[str, object]] = []
    for split in ("train", "val", "test"):
        for cls in POSE_CLASSES:
            slug = str(cls["slug"])
            cid = int(cls["id"])
            cdir = poses_dir / split / slug
            if not cdir.exists():
                continue
            for img_p in sorted(cdir.glob("*.jpg")):
                # Filename convention: s{session_idx:02d}_f{frame_idx:04d}.jpg
                sess = img_p.stem.split("_")[0]
                rows.append(
                    {
                        "rel_path": to_rel_path(img_p),
                        "split": split,
                        "class_id": cid,
                        "class_slug": slug,
                        "session": sess,
                    }
                )
    manifest_path = poses_dir / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rel_path", "split", "class_id", "class_slug", "session"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[Manifest] Wrote {len(rows)} labeled frames to {manifest_path}")
    return manifest_path


def record_dataset(
    out_dir: Path = POSES_DIR,
    camera_idx: int = 0,
    sessions: int = 3,
    frames_per_session: int = 75,
    capture_fps: float = 12.0,
    countdown_sec: float = 2.5,
) -> None:
    """Interactively record `sessions` independent takes per pose class from the laptop webcam."""
    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera_idx}. Grant Terminal/IDE camera permission in macOS Settings.")

    session_tips = [
        "Take 1/3 (TRAIN): Sit centered, normal lighting, vary slight head tilt slowly",
        "Take 2/3 (TRAIN+VAL): Shift slightly left/right or closer/farther",
        "Take 3/3 (HELD-OUT TEST): Slight angle/lighting change to test generalization!",
    ]

    try:
        for s_idx in range(1, sessions + 1):
            tip = session_tips[min(s_idx - 1, len(session_tips) - 1)]
            print(f"\n=== SESSION {s_idx}/{sessions}: {tip} ===")

            for cls in POSE_CLASSES:
                cid = int(cls["id"])
                slug = str(cls["slug"])
                disp = str(cls["display_name"])
                prompt = str(cls["pose_prompt"])
                meme_preview = load_meme_preview(cid, height=420)

                while True:
                    # Standby preview loop waiting for SPACE / S / Q
                    action = None
                    while action is None:
                        ok, frame = cap.read()
                        if not ok:
                            continue
                        frame = cv2.flip(frame, 1)  # Mirror preview feels natural while posing!
                        win = compose_guidance_window(
                            frame,
                            meme_preview,
                            f"[Session {s_idx}/{sessions}] Pose {cid + 1}/{len(POSE_CLASSES)}: {disp}",
                            f"{prompt}  |  SPACE=Record  S=Skip  Q=Quit",
                            (0, 220, 255),
                        )
                        cv2.imshow("MGSC 673 Pose Collector", win)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord(" "):
                            action = "record"
                        elif key in (ord("s"), ord("S")):
                            action = "skip"
                        elif key in (ord("q"), ord("Q")):
                            rebuild_manifest(out_dir)
                            return

                    if action == "skip":
                        break

                    # Countdown before recording
                    t_end = time.monotonic() + countdown_sec
                    while time.monotonic() < t_end:
                        ok, frame = cap.read()
                        if not ok:
                            continue
                        frame = cv2.flip(frame, 1)
                        rem = max(0.0, t_end - time.monotonic())
                        win = compose_guidance_window(
                            frame,
                            meme_preview,
                            f"GET READY: {disp} — starting in {rem:.1f}s...",
                            tip,
                            (0, 165, 255),
                        )
                        cv2.imshow("MGSC 673 Pose Collector", win)
                        cv2.waitKey(1)

                    # Capture frames at controlled interval (~12 FPS -> ~6s per take)
                    captured: List[np.ndarray] = []
                    interval = 1.0 / capture_fps
                    last_cap = 0.0
                    while len(captured) < frames_per_session:
                        ok, frame = cap.read()
                        if not ok:
                            continue
                        frame = cv2.flip(frame, 1)
                        now = time.monotonic()
                        if now - last_cap >= interval:
                            # Save compact 480p-height RGB-clean JPEG frames (fast upload to Colab!)
                            fh, fw = frame.shape[:2]
                            save_img = cv2.resize(frame, (int(fw * 360 / fh), 360), interpolation=cv2.INTER_AREA)
                            captured.append(save_img)
                            last_cap = now

                        win = compose_guidance_window(
                            frame,
                            meme_preview,
                            f"RECORDING [{len(captured)}/{frames_per_session}]: {disp} (Session {s_idx})",
                            "Hold pose & vary micro-angles/expressions naturally...",
                            (60, 255, 110),
                        )
                        cv2.imshow("MGSC 673 Pose Collector", win)
                        if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                            rebuild_manifest(out_dir)
                            return

                    # Quick confirm/redo screen (auto-accepts on SPACE or ENTER, R to redo)
                    redo = False
                    while True:
                        win = compose_guidance_window(
                            captured[-1],
                            meme_preview,
                            f"CAPTURED {len(captured)} frames for {disp} (Session {s_idx})",
                            "Press SPACE/ENTER to Keep & Next  |  R to Redo  |  Q to Quit",
                            (100, 255, 180),
                        )
                        cv2.imshow("MGSC 673 Pose Collector", win)
                        key = cv2.waitKey(0) & 0xFF
                        if key in (ord(" "), 13):
                            break
                        if key in (ord("r"), ord("R")):
                            redo = True
                            break
                        if key in (ord("q"), ord("Q")):
                            rebuild_manifest(out_dir)
                            return

                    if redo:
                        continue

                    # Assign zero-leakage splits by session:
                    #   Session 1 -> train
                    #   Session 2 -> train (first 60%), gap (10% dropped), val (last 30%)
                    #   Session 3 -> strictly held-out test
                    n = len(captured)
                    for f_idx, img in enumerate(captured):
                        if s_idx == 1:
                            split = "train"
                        elif s_idx == 2:
                            if f_idx < int(n * 0.60):
                                split = "train"
                            elif f_idx >= int(n * 0.70):
                                split = "val"
                            else:
                                continue  # 10% temporal buffer gap prevents train/val leakage!
                        else:
                            split = "test"

                        save_dir = out_dir / split / slug
                        save_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(
                            str(save_dir / f"s{s_idx:02d}_f{f_idx:04d}.jpg"),
                            img,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 90],
                        )
                    break

        rebuild_manifest(out_dir)
        print("\nAll sessions recorded! Next step: run `python src/landmark_features.py` or upload `data/poses/` to Colab A100.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Record multi-session webcam pose dataset for Meme Mirror.")
    parser.add_argument("--out", type=Path, default=POSES_DIR)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--sessions", type=int, default=3, help="Number of independent takes per pose (3 recommended).")
    parser.add_argument("--frames", type=int, default=75, help="Frames per take (~6.2s at 12 FPS -> 225 frames/pose).")
    parser.add_argument("--fps", type=float, default=12.0)
    args = parser.parse_args()

    record_dataset(
        out_dir=args.out,
        camera_idx=args.camera,
        sessions=args.sessions,
        frames_per_session=args.frames,
        capture_fps=args.fps,
    )


if __name__ == "__main__":
    main()
