"""Synthetic copy-paste webcam dataset generator for Meme-Driven IDE (A100 & Laptop Ready).

[OUT-OF-TEXTBOOK: Synthetic Copy-Paste Data Generation, Real Backgrounds & OBB Export]
--------------------------------------------------------------------------------------
MGSC 673 Lectures 6-9 train models on curated public datasets (Fashion-MNIST,
CIFAR-10, Oxford-IIIT Pet, COCO-pretrained YOLO). Because our custom project
starts with 7 base meme templates in Memes/, we synthesize a realistic,
self-annotated webcam dataset inspired by:
  - geaxgx/playing-card-detection (synthetic card compositing on real DTD/COCO backgrounds)
  - Dwibedi et al., ICCV 2017 ("Cut, Paste and Learn")
  - Ghiasi et al., CVPR 2021 ("Simple Copy-Paste is a Strong Data Augmentation")

A100-Ready Capabilities:
  1. Real-world background bank (--bg-dir or --download-coco-val): composites meme
     cards onto real indoor/everyday photographs (COCO val2017 / DTD / user desk photos),
     eliminating procedural-background saturation and closing the sim-to-real gap.
  2. Controlled augmentation ablation modes (--aug-mode):
       - full:       3D tilt + rotation + scale + paper/phone frame + glare/lighting/blur + thumb occlusion
       - none:       clean upright paste (for Data Augmentation Ablation promised in proposal!)
       - photo_only: lighting/color/glare/blur/noise only (no 3D perspective/rotation/occlusion)
       - geo_only:   3D perspective/rotation/scale/occlusion only (no photometric degradation)
  3. Condition metadata logging (paper vs. phone, occluded vs. clean, single vs. multi-meme,
     background type) enabling Step 5 condition-sliced error analysis.
  4. Optional Oriented Bounding Box (OBB) 4-corner export (--export-obb) for rotated cards.
  5. Step 1 Data EDA overview plot (raw template properties, problematic-data fixes,
     class balance, and bounding-box scale/aspect-ratio distribution).
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

from config import (
    BG_DIR,
    CLASS_NAMES,
    DATA_DIR,
    DISPLAY_NAMES,
    FIGURES_DIR,
    IMAGE_SIZE,
    MEME_CLASSES,
    MEMES_DIR,
    seed_everything,
    to_rel_path,
)

COCO_VAL2017_URL = "http://images.cocodataset.org/zips/val2017.zip"


def download_coco_val_backgrounds(bg_root: Path = BG_DIR) -> Path:
    """[OUT-OF-TEXTBOOK] Download COCO val2017 (~780 MB, 5,000 real images) as realistic backgrounds."""
    coco_dir = bg_root / "val2017"
    existing = list(coco_dir.glob("*.jpg")) if coco_dir.exists() else []
    if len(existing) >= 1000:
        print(f"[Backgrounds] Found {len(existing)} cached COCO val2017 images in {coco_dir}")
        return coco_dir

    bg_root.mkdir(parents=True, exist_ok=True)
    zip_path = bg_root / "val2017.zip"
    if not zip_path.exists():
        print(f"[Backgrounds] Downloading COCO val2017 from {COCO_VAL2017_URL} ...")
        urllib.request.urlretrieve(COCO_VAL2017_URL, zip_path)
    print(f"[Backgrounds] Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(bg_root)
    zip_path.unlink(missing_ok=True)
    n_imgs = len(list(coco_dir.glob("*.jpg")))
    print(f"[Backgrounds] Ready: {n_imgs} real background photos in {coco_dir}")
    return coco_dir


def discover_background_images(bg_dir: Optional[Path]) -> List[Path]:
    """Recursively collect real background images (.jpg/.jpeg/.png/.webp) if available."""
    if bg_dir is None or not bg_dir.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = sorted(p for p in bg_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    return paths


def load_clean_templates() -> List[Dict[str, object]]:
    """Load the 7 meme templates in memory without modifying files in Memes/.

    [IN-COURSE: Step 1 Problematic Data Handling]
    - Trims ~250px solid white letterbox bars on `cat.webp` so cards don't carry giant blank borders.
    - Detects RGBA transparency on `shock.webp` so we composite it onto paper/dark-phone surfaces.
    """
    templates: List[Dict[str, object]] = []
    for cls in MEME_CLASSES:
        img_path = MEMES_DIR / str(cls["filename"])
        if not img_path.exists():
            raise FileNotFoundError(f"Missing meme template: {img_path}")

        pil_img = Image.open(img_path)
        raw_mode = pil_img.mode
        raw_size = pil_img.size  # (w, h)
        rgba = np.array(pil_img.convert("RGBA"))

        trimmed = False
        alpha = rgba[:, :, 3]
        if alpha.mean() > 250:
            rgb = rgba[:, :, :3]
            non_white = np.any(rgb < 245, axis=2)
            rows = np.where(non_white.any(axis=1))[0]
            cols = np.where(non_white.any(axis=0))[0]
            if len(rows) > 10 and len(cols) > 10:
                new_h = rows[-1] - rows[0] + 1
                new_w = cols[-1] - cols[0] + 1
                if new_h < rgba.shape[0] - 8 or new_w < rgba.shape[1] - 8:
                    rgba = rgba[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
                    trimmed = True

        templates.append(
            {
                "id": int(cls["id"]),
                "slug": str(cls["slug"]),
                "display_name": str(cls["display_name"]),
                "filename": str(cls["filename"]),
                "raw_size": raw_size,
                "raw_mode": raw_mode,
                "clean_size": (int(rgba.shape[1]), int(rgba.shape[0])),
                "trimmed_letterbox": trimmed,
                "rgba": rgba,
                "has_transparency": bool((rgba[:, :, 3] < 240).mean() > 0.05),
            }
        )
    return templates


def sample_real_background(
    bg_paths: List[Path],
    size: int,
    rng: np.random.Generator,
    hard: bool = False,
) -> Optional[np.ndarray]:
    """Load and random-crop/resize a real photograph to (size, size) RGB."""
    if not bg_paths:
        return None
    for _ in range(5):
        p = bg_paths[int(rng.integers(0, len(bg_paths)))]
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if min(h, w) < 120:
            continue

        # Random crop (70%-100% of shorter edge) so the same photo yields varied framings
        crop_side = int(min(h, w) * rng.uniform(0.70, 1.0))
        y0 = int(rng.integers(0, max(1, h - crop_side + 1)))
        x0 = int(rng.integers(0, max(1, w - crop_side + 1)))
        crop = rgb[y0 : y0 + crop_side, x0 : x0 + crop_side]
        bg = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)

        if rng.random() < 0.5:
            bg = cv2.flip(bg, 1)
        if hard and rng.random() < 0.35:
            k = int(rng.choice([3, 5]))
            bg = cv2.GaussianBlur(bg, (k, k), 0)
        return bg
    return None


def make_procedural_background(size: int, rng: np.random.Generator, hard: bool = False) -> np.ndarray:
    """[OUT-OF-TEXTBOOK] Procedural indoor/desk fallback background with hard-negative distractor cards."""
    h = w = size
    palette = rng.choice(
        [
            ([215, 208, 196], [155, 148, 138]),
            ([185, 195, 205], [105, 118, 132]),
            ([150, 115, 82], [95, 68, 46]),
            ([70, 76, 88], [32, 36, 44]),
            ([225, 225, 228], [175, 178, 185]),
            ([135, 145, 125], [75, 84, 72]),
        ]
    )
    c1 = np.clip(np.array(palette[0], dtype=np.float32) + rng.uniform(-18, 18, size=3), 10, 245)
    c2 = np.clip(np.array(palette[1], dtype=np.float32) + rng.uniform(-18, 18, size=3), 10, 245)

    angle = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = (xx / w) * math.cos(angle) + (yy / h) * math.sin(angle)
    grad = (grad - grad.min()) / (grad.max() - grad.min() + 1e-6)
    bg = c1[None, None, :] * (1.0 - grad[:, :, None]) + c2[None, None, :] * grad[:, :, None]

    small_h, small_w = rng.integers(8, 28), rng.integers(8, 28)
    tex = rng.normal(0, rng.uniform(10, 26), size=(small_h, small_w, 3)).astype(np.float32)
    tex = cv2.resize(tex, (w, h), interpolation=cv2.INTER_CUBIC)
    bg = np.clip(bg + tex, 0, 255).astype(np.uint8)

    n_shapes = int(rng.integers(3, 9 if hard else 7))
    for _ in range(n_shapes):
        shape_type = rng.choice(["rect", "circle", "line", "distractor_card"])
        color = tuple(int(v) for v in rng.integers(15, 240, size=3))
        if shape_type == "rect":
            x1, y1 = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
            x2 = int(np.clip(x1 + rng.integers(40, w // 2), 0, w))
            y2 = int(np.clip(y1 + rng.integers(40, h // 2), 0, h))
            overlay = bg.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            bg = cv2.addWeighted(overlay, float(rng.uniform(0.25, 0.75)), bg, 0.5, 0)
        elif shape_type == "circle":
            cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
            r = int(rng.integers(15, 95))
            overlay = bg.copy()
            cv2.circle(overlay, (cx, cy), r, color, -1)
            alpha = float(rng.uniform(0.15, 0.5))
            bg = cv2.addWeighted(overlay, alpha, bg, 1 - alpha, 0)
        elif shape_type == "line":
            pt1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            pt2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv2.line(bg, pt1, pt2, color, int(rng.integers(2, 8)))
        else:
            cw, ch = int(rng.integers(70, 175)), int(rng.integers(70, 175))
            x1, y1 = int(rng.integers(0, max(1, w - cw))), int(rng.integers(0, max(1, h - ch)))
            card = np.full((ch, cw, 3), color, dtype=np.uint8)
            for row_i in range(12, ch - 12, int(rng.integers(14, 24))):
                line_col = tuple(int(v) for v in rng.integers(0, 255, size=3))
                cv2.line(card, (10, row_i), (cw - int(rng.integers(10, cw // 2)), row_i), line_col, 3)
            cv2.circle(
                card,
                (int(rng.integers(15, cw - 15)), int(rng.integers(15, ch - 15))),
                int(rng.integers(8, min(cw, ch) // 4)),
                tuple(int(v) for v in rng.integers(0, 255, size=3)),
                -1,
            )
            bg[y1 : y1 + ch, x1 : x1 + cw] = card

    if rng.random() < 0.7:
        k = int(rng.choice([3, 5, 7]))
        bg = cv2.GaussianBlur(bg, (k, k), 0)
    return bg


def render_meme_card(
    template: Dict[str, object],
    rng: np.random.Generator,
    aug_mode: str = "full",
) -> Tuple[np.ndarray, str]:
    """Render a template as a printed paper card, smartphone screen, or borderless crop."""
    rgba = template["rgba"]
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0

    if bool(template["has_transparency"]):
        if aug_mode == "none":
            surf = np.array([245, 245, 245], dtype=np.float32)
        else:
            surface_choices = [
                np.array([245, 245, 242], dtype=np.float32),
                np.array([232, 228, 215], dtype=np.float32),
                np.array([28, 30, 36], dtype=np.float32),
                np.array([205, 212, 222], dtype=np.float32),
            ]
            surf = surface_choices[int(rng.integers(0, len(surface_choices)))]
        rgb = (rgb.astype(np.float32) * alpha + surf[None, None, :] * (1.0 - alpha)).astype(np.uint8)

    h, w = rgb.shape[:2]
    scale = 280.0 / max(h, w)
    rgb = cv2.resize(rgb, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)

    if aug_mode == "none":
        return rgb, "borderless"

    mode = str(rng.choice(["paper_card", "phone_screen", "borderless"], p=[0.45, 0.40, 0.15]))
    use_photo = aug_mode in ("full", "photo_only")
    if mode == "paper_card":
        pad = int(rng.integers(8, 22))
        paper_tone = tuple(int(v) for v in rng.integers(225, 250, size=3))
        rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=paper_tone)
    elif mode == "phone_screen":
        pad_x = int(rng.integers(8, 16))
        pad_y = int(rng.integers(14, 28))
        bezel = tuple(int(v) for v in rng.integers(12, 34, size=3))
        rgb = cv2.copyMakeBorder(rgb, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=bezel)
        if use_photo and rng.random() < 0.7:
            gh, gw = rgb.shape[:2]
            yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
            band = np.exp(-(((xx / gw + yy / gh) - rng.uniform(0.5, 1.5)) ** 2) / rng.uniform(0.03, 0.12))
            glare = (band[:, :, None] * rng.uniform(22, 62)).astype(np.float32)
            rgb = np.clip(rgb.astype(np.float32) + glare, 0, 255).astype(np.uint8)

    return rgb, mode


def apply_photometric_jitter(img: np.ndarray, rng: np.random.Generator, hard: bool = False) -> np.ndarray:
    """[OUT-OF-TEXTBOOK] Simulate office/desk lighting, color temperature, and motion/focus blur."""
    out = img.astype(np.float32)
    alpha_range = (0.55, 1.45) if hard else (0.70, 1.32)
    beta_range = (-40, 40) if hard else (-26, 26)
    out = out * rng.uniform(*alpha_range) + rng.uniform(*beta_range)

    temp = rng.uniform(-18, 18) if hard else rng.uniform(-10, 10)
    out[:, :, 0] += temp
    out[:, :, 2] -= temp * 0.8
    out = np.clip(out, 0, 255).astype(np.uint8)

    if rng.random() < 0.7:
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.65, 1.35), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    blur_prob = 0.45 if hard else 0.30
    if rng.random() < blur_prob:
        if rng.random() < 0.5:
            k = int(rng.choice([3, 5]))
            out = cv2.GaussianBlur(out, (k, k), 0)
        else:
            k = int(rng.choice([5, 7]))
            kernel = np.zeros((k, k), dtype=np.float32)
            if rng.random() < 0.5:
                kernel[k // 2, :] = 1.0 / k
            else:
                kernel[:, k // 2] = 1.0 / k
            out = cv2.filter2D(out, -1, kernel)
    return out


def warp_and_paste_card(
    canvas: np.ndarray,
    card_rgb: np.ndarray,
    existing_boxes: List[Tuple[int, int, int, int]],
    rng: np.random.Generator,
    hard: bool = False,
    aug_mode: str = "full",
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]], Optional[np.ndarray], bool]:
    """Composite a meme card onto canvas, returning (canvas, xyxy_box, obb_4x2_corners, occluded)."""
    h_c, w_c = canvas.shape[:2]
    use_photo = aug_mode in ("full", "photo_only")
    use_geo = aug_mode in ("full", "geo_only")

    card = apply_photometric_jitter(card_rgb, rng, hard=hard) if use_photo else card_rgb.copy()

    if use_geo:
        scale_min, scale_max = (0.16, 0.54) if hard else (0.20, 0.56)
        target_w = int(w_c * rng.uniform(scale_min, scale_max))
        aspect_jitter = float(rng.uniform(0.92, 1.08))
    else:
        target_w = int(w_c * rng.uniform(0.30, 0.42))
        aspect_jitter = 1.0

    aspect = card.shape[0] / max(1, card.shape[1])
    target_h = int(np.clip(target_w * aspect * aspect_jitter, 52, int(h_c * 0.65)))
    card = cv2.resize(card, (target_w, target_h), interpolation=cv2.INTER_AREA)

    src_pts = np.array(
        [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
        dtype=np.float32,
    )

    if use_geo:
        diag = int(math.hypot(target_w, target_h) * 1.40) + 16
        cx, cy = diag / 2.0, diag / 2.0
        max_angle = 32.0 if hard else 22.0
        angle_rad = math.radians(rng.uniform(-max_angle, max_angle))
        cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)

        centered = src_pts - np.array([[target_w / 2.0, target_h / 2.0]], dtype=np.float32)
        rot_pts = np.stack(
            [
                centered[:, 0] * cos_a - centered[:, 1] * sin_a + cx,
                centered[:, 0] * sin_a + centered[:, 1] * cos_a + cy,
            ],
            axis=1,
        ).astype(np.float32)

        jitter_frac = 0.16 if hard else 0.11
        jitter = np.column_stack(
            [
                rng.uniform(-target_w * jitter_frac, target_w * jitter_frac, size=4),
                rng.uniform(-target_h * jitter_frac, target_h * jitter_frac, size=4),
            ]
        ).astype(np.float32)
        dst_pts = rot_pts + jitter

        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(card, M, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        mask = cv2.warpPerspective(
            np.full((target_h, target_w), 255, dtype=np.uint8),
            M,
            (diag, diag),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        ys, xs = np.where(mask > 127)
        if len(xs) < 25 or len(ys) < 25:
            return canvas, None, None, False
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        warped = warped[y0:y1, x0:x1]
        mask = mask[y0:y1, x0:x1]
        local_corners = dst_pts - np.array([[x0, y0]], dtype=np.float32)
    else:
        warped = card
        mask = np.full((target_h, target_w), 255, dtype=np.uint8)
        local_corners = src_pts.copy()

    ph, pw = warped.shape[:2]
    if pw >= w_c - 12 or ph >= h_c - 12:
        return canvas, None, None, False

    placed_box = None
    for _ in range(30):
        px = int(rng.integers(6, w_c - pw - 6))
        py = int(rng.integers(6, h_c - ph - 6))
        cand = (px, py, px + pw, py + ph)
        ok = True
        for eb in existing_boxes:
            ix1, iy1 = max(cand[0], eb[0]), max(cand[1], eb[1])
            ix2, iy2 = min(cand[2], eb[2]), min(cand[3], eb[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area_c = (cand[2] - cand[0]) * (cand[3] - cand[1])
            area_e = (eb[2] - eb[0]) * (eb[3] - eb[1])
            if inter / max(1, min(area_c, area_e)) > 0.12:
                ok = False
                break
        if ok:
            placed_box = cand
            break

    if placed_box is None:
        return canvas, None, None, False

    px, py, px2, py2 = placed_box
    out = canvas.copy()
    soft_mask = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32) / 255.0

    if use_photo or use_geo:
        shadow_dx, shadow_dy = int(rng.integers(3, 9)), int(rng.integers(4, 10))
        sx1, sy1 = max(0, px + shadow_dx), max(0, py + shadow_dy)
        sx2, sy2 = min(w_c, px2 + shadow_dx), min(h_c, py2 + shadow_dy)
        if sx2 > sx1 and sy2 > sy1:
            sm_crop = soft_mask[sy1 - (py + shadow_dy) : sy2 - (py + shadow_dy), sx1 - (px + shadow_dx) : sx2 - (px + shadow_dx)]
            roi_s = out[sy1:sy2, sx1:sx2].astype(np.float32)
            roi_s *= 1.0 - 0.28 * sm_crop[:, :, None]
            out[sy1:sy2, sx1:sx2] = np.clip(roi_s, 0, 255).astype(np.uint8)

    roi = out[py:py2, px:px2].astype(np.float32)
    blended = warped.astype(np.float32) * soft_mask[:, :, None] + roi * (1.0 - soft_mask[:, :, None])
    out[py:py2, px:px2] = np.clip(blended, 0, 255).astype(np.uint8)

    occluded = False
    occ_prob = (0.35 if hard else 0.22) if use_geo else 0.0
    if rng.random() < occ_prob:
        occluded = True
        skin_tone = tuple(
            int(np.clip(v, 20, 245))
            for v in (
                rng.choice(
                    [
                        [225, 185, 155],
                        [198, 152, 118],
                        [148, 102, 74],
                        [96, 66, 48],
                    ]
                )
                + rng.integers(-12, 12, size=3)
            )
        )
        side = rng.choice(["left", "right", "bottom"])
        r_x = int(max(10, pw * rng.uniform(0.08, 0.16)))
        r_y = int(max(10, ph * rng.uniform(0.10, 0.20)))
        if side == "left":
            center = (px + int(r_x * 0.5), int(rng.uniform(py + ph * 0.25, py2 - ph * 0.25)))
        elif side == "right":
            center = (px2 - int(r_x * 0.5), int(rng.uniform(py + ph * 0.25, py2 - ph * 0.25)))
        else:
            center = (int(rng.uniform(px + pw * 0.25, px2 - pw * 0.25)), py2 - int(r_y * 0.5))
        cv2.ellipse(out, center, (r_x, r_y), float(rng.uniform(-25, 25)), 0, 360, skin_tone, -1)

    global_corners = local_corners + np.array([[px, py]], dtype=np.float32)
    global_corners[:, 0] = np.clip(global_corners[:, 0], 0, w_c - 1)
    global_corners[:, 1] = np.clip(global_corners[:, 1], 0, h_c - 1)
    return out, placed_box, global_corners, occluded


def apply_camera_postprocess(
    img: np.ndarray,
    rng: np.random.Generator,
    hard: bool = False,
    aug_mode: str = "full",
) -> np.ndarray:
    """Apply whole-frame webcam sensor noise and MJPEG compression artifacts."""
    if aug_mode not in ("full", "photo_only"):
        return img
    out = img.astype(np.float32)
    noise_sigma = rng.uniform(2.0, 9.5 if hard else 6.0)
    out = np.clip(out + rng.normal(0, noise_sigma, size=out.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.65:
        q = int(rng.integers(52 if hard else 70, 95))
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    return out


def generate_split(
    split_name: str,
    n_images: int,
    n_negative: int,
    templates: List[Dict[str, object]],
    out_dir: Path,
    seed: int,
    hard: bool = False,
    aug_mode: str = "full",
    bg_paths: Optional[List[Path]] = None,
    export_obb: bool = False,
) -> Dict[str, object]:
    """Generate one split (train, val, or test) in YOLO HBB (and optional OBB) format + condition metadata."""
    rng = np.random.default_rng(seed)
    img_dir = out_dir / "images" / split_name
    lbl_dir = out_dir / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    obb_lbl_dir = out_dir / "labels_obb" / split_name if export_obb else None
    if obb_lbl_dir is not None:
        obb_lbl_dir.mkdir(parents=True, exist_ok=True)

    for d in [img_dir, lbl_dir] + ([obb_lbl_dir] if obb_lbl_dir else []):
        for p in d.glob("*"):
            p.unlink()

    class_counts = {str(c["slug"]): 0 for c in MEME_CLASSES}
    n_positive = n_images - n_negative
    multi_count = 0
    real_bg_count = 0
    image_meta: Dict[str, Dict[str, object]] = {}

    primary_schedule = [i % len(templates) for i in range(n_positive)]
    rng.shuffle(primary_schedule)

    bg_list = bg_paths or []

    for idx in range(n_images):
        # Mix 85% real photos + 15% procedural hard-negative desk cards when real backgrounds are available
        bg = None
        bg_type = "procedural"
        if bg_list and rng.random() < 0.85:
            bg = sample_real_background(bg_list, IMAGE_SIZE, rng, hard=hard)
            if bg is not None:
                bg_type = "real_photo"
                real_bg_count += 1
        if bg is None:
            bg = make_procedural_background(IMAGE_SIZE, rng, hard=hard)

        boxes: List[Tuple[int, int, int, int]] = []
        corners_list: List[np.ndarray] = []
        labels: List[int] = []
        styles: List[str] = []
        occlusions: List[bool] = []

        if idx < n_positive:
            n_objs = 2 if rng.random() < (0.30 if hard else 0.35) else 1
            chosen_ids = [primary_schedule[idx]]
            if n_objs == 2:
                other = int(rng.integers(0, len(templates)))
                if other != chosen_ids[0]:
                    chosen_ids.append(other)

            for cid in chosen_ids:
                card, style = render_meme_card(templates[cid], rng, aug_mode=aug_mode)
                bg, box, corners, occ = warp_and_paste_card(bg, card, boxes, rng, hard=hard, aug_mode=aug_mode)
                if box is not None and corners is not None:
                    boxes.append(box)
                    corners_list.append(corners)
                    labels.append(cid)
                    styles.append(style)
                    occlusions.append(occ)
                    class_counts[str(templates[cid]["slug"])] += 1
            if len(boxes) >= 2:
                multi_count += 1

        frame = apply_camera_postprocess(bg, rng, hard=hard, aug_mode=aug_mode)
        stem = f"{split_name}_{idx:04d}"
        img_path = img_dir / f"{stem}.jpg"
        lbl_path = lbl_dir / f"{stem}.txt"

        cv2.imwrite(str(img_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        hbb_lines = []
        obb_lines = []
        for cid, (x1, y1, x2, y2), corners in zip(labels, boxes, corners_list):
            xc = ((x1 + x2) / 2.0) / IMAGE_SIZE
            yc = ((y1 + y2) / 2.0) / IMAGE_SIZE
            bw = (x2 - x1) / IMAGE_SIZE
            bh = (y2 - y1) / IMAGE_SIZE
            hbb_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            flat = (corners / IMAGE_SIZE).reshape(-1)
            coords = " ".join(f"{v:.6f}" for v in flat)
            obb_lines.append(f"{cid} {coords}")

        lbl_path.write_text("\n".join(hbb_lines) + ("\n" if hbb_lines else ""), encoding="utf-8")
        if obb_lbl_dir is not None:
            (obb_lbl_dir / f"{stem}.txt").write_text("\n".join(obb_lines) + ("\n" if obb_lines else ""), encoding="utf-8")

        image_meta[stem] = {
            "bg_type": bg_type,
            "negative": len(boxes) == 0,
            "multi_meme": len(boxes) >= 2,
            "any_occluded": any(occlusions),
            "card_styles": styles,
            "num_instances": len(boxes),
        }

    meta_path = out_dir / f"metadata_{split_name}.json"
    meta_path.write_text(json.dumps(image_meta, indent=2), encoding="utf-8")

    return {
        "split": split_name,
        "aug_mode": aug_mode,
        "total_images": n_images,
        "positive_images": n_positive,
        "negative_images": n_negative,
        "multi_meme_images": multi_count,
        "real_background_images": real_bg_count,
        "total_instances": sum(class_counts.values()),
        "class_counts": class_counts,
        "hard_domain_shift": hard,
    }


def save_eda_overview(templates: List[Dict[str, object]], out_dir: Path, stats: Dict[str, object], fig_path: Path) -> None:
    """[IN-COURSE: Step 1 EDA] Plot class distribution, box scale/aspect ratios, and problematic template audit."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 1. Class distribution across train / val / test
    x = np.arange(len(CLASS_NAMES))
    w = 0.27
    tr_c = [stats["train"]["class_counts"][s] for s in CLASS_NAMES]
    va_c = [stats["val"]["class_counts"][s] for s in CLASS_NAMES]
    te_c = [stats["test"]["class_counts"][s] for s in CLASS_NAMES]
    axes[0].bar(x - w, tr_c, w, label="Train", color="#2563eb")
    axes[0].bar(x, va_c, w, label="Val", color="#10b981")
    axes[0].bar(x + w, te_c, w, label="Hard Test", color="#ea580c")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(DISPLAY_NAMES, rotation=22, ha="right", fontsize=8)
    axes[0].set_ylabel("Annotated Instances")
    axes[0].set_title("Class Balance Across Splits", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # 2. Bounding-box relative width vs. height distribution (train vs. hard test)
    for split, color, alpha in [("train", "#2563eb", 0.35), ("test", "#ea580c", 0.65)]:
        ws, hs = [], []
        for p in sorted((out_dir / "labels" / split).glob("*.txt")):
            for line in p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    ws.append(float(parts[3]))
                    hs.append(float(parts[4]))
        axes[1].scatter(ws, hs, s=16, alpha=alpha, label=f"{split.title()} ({len(ws)} boxes)", color=color)
    axes[1].set_xlim(0, 0.85)
    axes[1].set_ylim(0, 0.85)
    axes[1].set_xlabel("Relative Box Width (w / 640)")
    axes[1].set_ylabel("Relative Box Height (h / 640)")
    axes[1].set_title("Bounding-Box Scale & Aspect Distribution", fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    # 3. Raw template audit bar (showing cat.webp letterbox crop & shock.webp transparency)
    raw_areas = [(t["raw_size"][0] * t["raw_size"][1]) / 1e6 for t in templates]
    clean_areas = [(t["clean_size"][0] * t["clean_size"][1]) / 1e6 for t in templates]
    axes[2].barh(x - 0.18, raw_areas, 0.34, label="Raw Memes/ File", color="#94a3b8")
    axes[2].barh(x + 0.18, clean_areas, 0.34, label="After Letterbox Trim", color="#0f766e")
    axes[2].set_yticks(x)
    labels_t = [
        f"{t['display_name']}{' [trimmed]' if t['trimmed_letterbox'] else ''}{' [RGBA]' if t['has_transparency'] else ''}"
        for t in templates
    ]
    axes[2].set_yticklabels(labels_t, fontsize=8)
    axes[2].set_xlabel("Megapixels (MP)")
    axes[2].set_title("Raw Template Audit & Preprocessing Fixes", fontweight="bold")
    axes[2].grid(axis="x", alpha=0.3)
    axes[2].legend(fontsize=8.5)

    fig.suptitle("Step 1 Exploratory Data Analysis (MGSC 673)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_dataset_contact_sheet(out_dir: Path, fig_path: Path) -> None:
    """Save a 2x4 preview grid of generated synthetic test scenes with ground-truth boxes."""
    img_paths = sorted((out_dir / "images" / "test").glob("*.jpg"))
    pos_imgs, neg_imgs = [], []
    for p in img_paths:
        lbl_p = out_dir / "labels" / "test" / f"{p.stem}.txt"
        txt = lbl_p.read_text(encoding="utf-8").strip()
        if txt:
            pos_imgs.append((p, txt))
        else:
            neg_imgs.append((p, txt))

    selected = pos_imgs[:6] + neg_imgs[:2]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Synthetic Webcam Test Set Samples (Ground-Truth Bounding Boxes)", fontsize=14, fontweight="bold")

    for ax, (p, txt) in zip(axes.flat, selected):
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        if not txt:
            ax.set_title(f"{p.stem} (Hard Negative)", fontsize=10, color="#c0392b")
        else:
            names = []
            for line in txt.splitlines():
                cid, xc, yc, bw, bh = map(float, line.split())
                cid = int(cid)
                x1 = (xc - bw / 2) * IMAGE_SIZE
                y1 = (yc - bh / 2) * IMAGE_SIZE
                rect = plt.Rectangle((x1, y1), bw * IMAGE_SIZE, bh * IMAGE_SIZE, fill=False, edgecolor="#00ff88", linewidth=2)
                ax.add_patch(rect)
                ax.text(
                    x1 + 4,
                    max(14, y1 - 6),
                    DISPLAY_NAMES[cid],
                    color="black",
                    fontsize=8,
                    fontweight="bold",
                    bbox=dict(facecolor="#00ff88", alpha=0.85, pad=1.5, edgecolor="none"),
                )
                names.append(CLASS_NAMES[cid])
            ax.set_title(f"{p.stem} ({len(names)} meme{'s' if len(names) > 1 else ''})", fontsize=10)
        ax.axis("off")

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_dataset(
    out_dir: Path = DATA_DIR,
    n_train: int = 350,
    n_val: int = 84,
    n_test: int = 140,
    aug_mode: str = "full",
    bg_dir: Optional[Path] = None,
    download_coco_val: bool = False,
    export_obb: bool = False,
    save_figures: bool = True,
) -> Dict[str, object]:
    """Programmatic entry point used by both CLI and the A100 suite runner."""
    seed_everything(42)
    templates = load_clean_templates()
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_bg_dir = download_coco_val_backgrounds(BG_DIR) if download_coco_val else bg_dir
    all_bgs = discover_background_images(resolved_bg_dir)

    # Disjoint background splits so test backgrounds are NEVER seen during training!
    rng_bg = np.random.default_rng(777)
    if all_bgs:
        perm = rng_bg.permutation(len(all_bgs))
        all_bgs = [all_bgs[i] for i in perm]
        n_bg = len(all_bgs)
        n_tr_bg = int(n_bg * 0.70)
        n_va_bg = int(n_bg * 0.15)
        bg_train = all_bgs[:n_tr_bg]
        bg_val = all_bgs[n_tr_bg : n_tr_bg + n_va_bg]
        bg_test = all_bgs[n_tr_bg + n_va_bg :]
    else:
        bg_train = bg_val = bg_test = []

    stats = {
        "background_source": to_rel_path(resolved_bg_dir) if all_bgs and resolved_bg_dir else "procedural_fallback",
        "real_backgrounds_available": len(all_bgs),
        "train": generate_split(
            "train",
            n_train,
            max(1, int(n_train * 0.12)),
            templates,
            out_dir,
            seed=101,
            hard=False,
            aug_mode=aug_mode,
            bg_paths=bg_train,
            export_obb=export_obb,
        ),
        "val": generate_split(
            "val",
            n_val,
            max(1, int(n_val * 0.14)),
            templates,
            out_dir,
            seed=202,
            hard=False,
            aug_mode="full",
            bg_paths=bg_val,
            export_obb=export_obb,
        ),
        "test": generate_split(
            "test",
            n_test,
            max(1, int(n_test * 0.14)),
            templates,
            out_dir,
            seed=2026,
            hard=True,
            aug_mode="full",
            bg_paths=bg_test,
            export_obb=export_obb,
        ),
    }

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }
    with (out_dir / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    with (out_dir / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    if save_figures:
        save_dataset_contact_sheet(out_dir, FIGURES_DIR / "dataset_samples.png")
        save_eda_overview(templates, out_dir, stats, FIGURES_DIR / "eda_overview.png")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic webcam meme detection dataset.")
    parser.add_argument("--train", type=int, default=350, help="Number of training images (use 2000 on A100).")
    parser.add_argument("--val", type=int, default=84, help="Number of validation images (use 400 on A100).")
    parser.add_argument("--test", type=int, default=140, help="Number of held-out hard test images (use 400 on A100).")
    parser.add_argument("--aug-mode", choices=["full", "none", "photo_only", "geo_only"], default="full")
    parser.add_argument("--bg-dir", type=Path, default=None, help="Directory of real background photos (e.g., COCO/DTD).")
    parser.add_argument("--download-coco-val", action="store_true", help="Auto-download COCO val2017 real backgrounds.")
    parser.add_argument("--export-obb", action="store_true", help="Also export 4-corner OBB labels for rotated cards.")
    parser.add_argument("--out", type=Path, default=DATA_DIR, help="Output dataset directory.")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    stats = build_dataset(
        out_dir=args.out,
        n_train=args.train,
        n_val=args.val,
        n_test=args.test,
        aug_mode=args.aug_mode,
        bg_dir=args.bg_dir,
        download_coco_val=args.download_coco_val,
        export_obb=args.export_obb,
        save_figures=not args.no_figures,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
