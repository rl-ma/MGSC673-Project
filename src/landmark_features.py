"""MediaPipe Face Blendshapes + Hand-to-Face Geometric Feature Extractor.

[OUT-OF-TEXTBOOK: Pretrained Landmark & Blendshape Feature Engineering]
-----------------------------------------------------------------------
Instead of feeding raw webcam pixels directly into a heavy CNN, Solution 2 extracts
a compact, background-invariant, scale-normalized 104-dimensional geometric vector
from each webcam frame using Google MediaPipe Tasks:
  - FaceLandmarker (`output_face_blendshapes=True`): 52 named facial expression
    coefficients in [0, 1] (jawOpen, eyeWide, eyeBlink, browInnerUp, mouthSmile, ...)
    plus 7 head-orientation/mouth/eye geometry scalars.
  - HandLandmarker (`num_hands=2`): 22 normalized hand-to-face features per hand
    (relative wrist/fingertip coordinates, distance to nearest temple [Roll Safe],
    distance to ear [Angry Bird Ear], hands-on-head proximity [Shocked Black Guy],
    hand-vs-face scale ratio [Eminem reaching toward camera], and finger-pointing ratio).

Because all coordinates are normalized relative to face center and inter-ocular width,
the resulting vector is invariant to room background, desk clutter, shirt color, and
distance from the webcam — making it ideal for our MGSC 673 PyTorch MLP (Lectures 4-5)
and Temporal LSTM (Lecture 10) classifiers!
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config import (
    FEATURES_DIR,
    MODELS_CACHE_DIR,
    POSES_DIR,
    PROJECT_ROOT,
    to_rel_path,
)

FACE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
HAND_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Canonical 52 ARKit-compatible MediaPipe Face Blendshape names (fixed order!)
BLENDSHAPE_NAMES: List[str] = [
    "_neutral",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
]


def get_feature_names() -> List[str]:
    """Return ordered list of all 104 named landmark features (for XAI feature importance)."""
    names = ["face_detected"] + [f"bs_{b}" for b in BLENDSHAPE_NAMES]
    names += [
        "face_width_norm",
        "face_height_norm",
        "face_yaw_proxy",
        "face_pitch_proxy",
        "face_roll_sin",
        "mouth_aspect_ratio",
        "eye_open_ratio",
    ]
    for slot in ("hand0", "hand1"):
        names.append(f"{slot}_present")
        for kp in ("wrist", "thumb_tip", "index_tip", "middle_tip", "pinky_tip"):
            names.extend([f"{slot}_{kp}_dx", f"{slot}_{kp}_dy", f"{slot}_{kp}_dz"])
        names.extend(
            [
                f"{slot}_dist_temple",
                f"{slot}_dist_ear",
                f"{slot}_dist_head_top",
                f"{slot}_above_cheek",
                f"{slot}_scale_vs_face",
                f"{slot}_index_point_ratio",
            ]
        )
    return names


FEATURE_NAMES: List[str] = get_feature_names()
NUM_FEATURES: int = len(FEATURE_NAMES)


def ensure_mediapipe_models(cache_dir: Path = MODELS_CACHE_DIR) -> Tuple[Path, Path]:
    """Download official MediaPipe .task bundles (~11.6 MB total) if not cached."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    face_path = cache_dir / "face_landmarker.task"
    hand_path = cache_dir / "hand_landmarker.task"

    if not face_path.exists():
        print(f"[MediaPipe] Downloading face_landmarker.task -> {face_path}")
        urllib.request.urlretrieve(FACE_TASK_URL, face_path)
    if not hand_path.exists():
        print(f"[MediaPipe] Downloading hand_landmarker.task -> {hand_path}")
        urllib.request.urlretrieve(HAND_TASK_URL, hand_path)
    return face_path, hand_path


def _dist2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.hypot(float(a[0] - b[0]), float(a[1] - b[1])))


class PoseLandmarkExtractor:
    """Extracts 104-dim normalized Face Blendshape + Hand-to-Face features from RGB frames."""

    def __init__(self, cache_dir: Path = MODELS_CACHE_DIR) -> None:
        face_model, hand_model = ensure_mediapipe_models(cache_dir)

        face_opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(face_model)),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
        )
        hand_opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(hand_model)),
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
        )
        self.face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_opts)
        self.hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_opts)

    def close(self) -> None:
        self.face_landmarker.close()
        self.hand_landmarker.close()

    def extract_from_rgb(self, rgb: np.ndarray) -> Tuple[np.ndarray, Dict[str, object]]:
        """Extract 104-dim float32 feature vector + raw landmark points for live overlay drawing."""
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        face_res = self.face_landmarker.detect(mp_img)
        hand_res = self.hand_landmarker.detect(mp_img)

        vec = np.zeros(NUM_FEATURES, dtype=np.float32)
        overlay: Dict[str, object] = {"face_pts": None, "hand_pts": []}

        # Default face reference frame (center of image) if face temporarily occluded by hands
        face_center = np.array([0.5, 0.5, 0.0], dtype=np.float32)
        face_scale = 0.22
        left_temple = np.array([0.38, 0.38], dtype=np.float32)
        right_temple = np.array([0.62, 0.38], dtype=np.float32)
        left_ear = np.array([0.34, 0.50], dtype=np.float32)
        right_ear = np.array([0.66, 0.50], dtype=np.float32)
        head_top = np.array([0.50, 0.25], dtype=np.float32)
        cheek_y = 0.54

        if face_res.face_landmarks:
            vec[0] = 1.0
            lms = face_res.face_landmarks[0]
            pts = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
            overlay["face_pts"] = pts[:, :2]

            # Blendshapes (52 values in [0, 1])
            if face_res.face_blendshapes:
                bs_map = {cat.category_name: float(cat.score) for cat in face_res.face_blendshapes[0]}
                for i, bname in enumerate(BLENDSHAPE_NAMES):
                    vec[1 + i] = bs_map.get(bname, 0.0)

            # Key MediaPipe 468/478 Face Mesh anchor indices
            nose = pts[1]
            left_eye_out, right_eye_out = pts[33], pts[263]
            forehead, chin = pts[10], pts[152]
            left_cheek_ear, right_cheek_ear = pts[234], pts[454]
            left_t, right_t = pts[54], pts[284]
            upper_lip, lower_lip = pts[13], pts[14]
            mouth_l, mouth_r = pts[61], pts[291]
            l_eye_top, l_eye_bot = pts[159], pts[145]
            r_eye_top, r_eye_bot = pts[386], pts[374]

            face_center = nose.copy()
            face_w = max(0.05, _dist2d(left_cheek_ear, right_cheek_ear))
            face_h = max(0.05, _dist2d(forehead, chin))
            face_scale = face_w

            left_temple, right_temple = left_t[:2], right_t[:2]
            left_ear, right_ear = left_cheek_ear[:2], right_cheek_ear[:2]
            head_top = forehead[:2]
            cheek_y = float(nose[1])

            # 7 geometric face scalars
            eye_mid = 0.5 * (left_eye_out + right_eye_out)
            yaw_proxy = float((nose[0] - eye_mid[0]) / face_w)
            pitch_proxy = float((nose[1] - eye_mid[1]) / face_h)
            roll_sin = float((right_eye_out[1] - left_eye_out[1]) / max(0.03, _dist2d(left_eye_out, right_eye_out)))
            mouth_ar = float(_dist2d(upper_lip, lower_lip) / max(0.02, _dist2d(mouth_l, mouth_r)))
            eye_open = 0.5 * (
                _dist2d(l_eye_top, l_eye_bot) / max(0.02, _dist2d(left_eye_out, pts[133]))
                + _dist2d(r_eye_top, r_eye_bot) / max(0.02, _dist2d(right_eye_out, pts[362]))
            )

            vec[53:60] = [face_w, face_h, yaw_proxy, pitch_proxy, roll_sin, mouth_ar, eye_open]

        # Extract up to 2 hands sorted left-to-right by wrist x for slot consistency
        hand_entries = []
        if hand_res.hand_landmarks:
            for h_lms in hand_res.hand_landmarks:
                h_pts = np.array([[lm.x, lm.y, lm.z] for lm in h_lms], dtype=np.float32)
                hand_entries.append((float(h_pts[0, 0]), h_pts))
        hand_entries.sort(key=lambda item: item[0])

        kp_indices = (0, 4, 8, 12, 20)  # wrist, thumb_tip, index_tip, middle_tip, pinky_tip
        for slot_idx in range(min(2, len(hand_entries))):
            h_pts = hand_entries[slot_idx][1]
            overlay["hand_pts"].append(h_pts[:, :2])

            base = 60 + slot_idx * 22
            vec[base] = 1.0  # hand_present

            # 5 key landmarks normalized relative to face center & face width
            cursor = base + 1
            for k_idx in kp_indices:
                rel = (h_pts[k_idx] - face_center) / face_scale
                vec[cursor : cursor + 3] = np.clip(rel, -5.0, 5.0)
                cursor += 3

            wrist = h_pts[0, :2]
            index_tip = h_pts[8, :2]
            middle_mcp = h_pts[9, :2]
            palm_center = 0.5 * (wrist + middle_mcp)

            dist_temple = min(_dist2d(index_tip, left_temple), _dist2d(index_tip, right_temple)) / face_scale
            dist_ear = min(_dist2d(palm_center, left_ear), _dist2d(palm_center, right_ear)) / face_scale
            dist_head_top = min(
                _dist2d(palm_center, head_top),
                _dist2d(palm_center, left_temple),
                _dist2d(palm_center, right_temple),
            ) / face_scale
            above_cheek = float((cheek_y - palm_center[1]) / face_scale)  # positive when hand raised above nose!

            hand_span = float(
                max(
                    h_pts[:, 0].max() - h_pts[:, 0].min(),
                    h_pts[:, 1].max() - h_pts[:, 1].min(),
                )
            )
            scale_vs_face = hand_span / face_scale
            palm_len = max(0.01, _dist2d(wrist, middle_mcp))
            index_point_ratio = _dist2d(wrist, index_tip) / palm_len

            vec[cursor : cursor + 6] = [
                min(5.0, dist_temple),
                min(5.0, dist_ear),
                min(5.0, dist_head_top),
                np.clip(above_cheek, -5.0, 5.0),
                min(5.0, scale_vs_face),
                min(5.0, index_point_ratio),
            ]

        return vec, overlay


def extract_dataset_features(poses_dir: Path = POSES_DIR, out_dir: Path = FEATURES_DIR) -> Dict[str, object]:
    """Batch-extract 104-dim MediaPipe features for all frames listed in data/poses/manifest.csv."""
    manifest = poses_dir / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(
            f"Missing {manifest}. Run `python src/collect_poses.py` first to record your webcam poses!"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    extractor = PoseLandmarkExtractor()

    rows_by_split: Dict[str, List[Dict[str, str]]] = {"train": [], "val": [], "test": []}
    with manifest.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = row["split"]
            if sp in rows_by_split:
                rows_by_split[sp].append(row)

    summary: Dict[str, object] = {"num_features": NUM_FEATURES, "splits": {}}
    try:
        for split, rows in rows_by_split.items():
            if not rows:
                continue
            X_list, y_list, paths_list, sess_list = [], [], [], []
            face_hits = 0
            hand_hits = 0

            for row in rows:
                img_p = PROJECT_ROOT / row["rel_path"]
                bgr = cv2.imread(str(img_p))
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                vec, _ = extractor.extract_from_rgb(rgb)
                X_list.append(vec)
                y_list.append(int(row["class_id"]))
                paths_list.append(row["rel_path"])
                sess_list.append(row["session"])
                if vec[0] > 0.5:
                    face_hits += 1
                if vec[60] > 0.5 or vec[82] > 0.5:
                    hand_hits += 1

            X = np.stack(X_list, axis=0).astype(np.float32)
            y = np.array(y_list, dtype=np.int64)
            np.savez_compressed(
                out_dir / f"features_{split}.npz",
                X=X,
                y=y,
                paths=np.array(paths_list),
                sessions=np.array(sess_list),
            )
            summary["splits"][split] = {
                "n_samples": int(len(y)),
                "face_detection_rate": round(face_hits / max(1, len(y)), 4),
                "hand_detection_rate": round(hand_hits / max(1, len(y)), 4),
            }
            print(
                f"[Features - {split:5s}] {len(y):4d} frames | "
                f"face_det={summary['splits'][split]['face_detection_rate']*100:.1f}% | "
                f"hand_det={summary['splits'][split]['hand_detection_rate']*100:.1f}%"
            )
    finally:
        extractor.close()

    (out_dir / "feature_names.json").write_text(json.dumps(FEATURE_NAMES, indent=2), encoding="utf-8")
    (out_dir / "feature_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Features] Saved to {to_rel_path(out_dir)}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MediaPipe face/hand landmark features from data/poses/.")
    parser.add_argument("--poses-dir", type=Path, default=POSES_DIR)
    parser.add_argument("--out-dir", type=Path, default=FEATURES_DIR)
    args = parser.parse_args()
    extract_dataset_features(poses_dir=args.poses_dir, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
