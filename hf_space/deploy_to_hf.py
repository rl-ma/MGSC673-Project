"""One-command uploader to publish Meme Mirror as a 100% FREE Static Hugging Face Space.

Exports `best_cnn.pth` (ResNet-50 V5) to a single self-contained `model.onnx`,
pre-trims all 7 meme photos into `memes/*.jpg`, creates a free Static Space
(`sdk: static`), and uploads everything via Hugging Face Hub (zero PRO needed,
never sleeps, runs 100% client-side in the visitor's browser via WebGPU/WASM!).

Usage:
    /Library/Frameworks/Python.framework/Versions/3.13/bin/pip3 install huggingface_hub onnx onnxscript
    /Library/Frameworks/Python.framework/Versions/3.13/bin/hf auth login
    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 hf_space/deploy_to_hf.py --repo-id <YOUR_HF_USERNAME>/meme-mirror
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from huggingface_hub import HfApi
from PIL import Image


def export_trimmed_memes(memes_src: Path, memes_dst: Path, pose_classes: list[dict]) -> None:
    memes_dst.mkdir(parents=True, exist_ok=True)
    for cls in pose_classes:
        fname = cls["filename"]
        if not fname:
            continue
        fp = memes_src / str(fname)
        rgba = np.array(Image.open(fp).convert("RGBA"))
        if rgba[:, :, 3].mean() > 250:
            non_white = np.any(rgba[:, :, :3] < 245, axis=2)
            rows = np.where(non_white.any(axis=1))[0]
            cols = np.where(non_white.any(axis=0))[0]
            if len(rows) > 10 and len(cols) > 10:
                rgba = rgba[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        a = rgba[:, :, 3:4].astype(np.float32) / 255.0
        rgb = (rgba[:, :, :3].astype(np.float32) * a + 248.0 * (1.0 - a)).astype(np.uint8)
        out_name = f"{cls['slug']}.jpg"
        Image.fromarray(rgb).save(memes_dst / out_name, format="JPEG", quality=92)


def export_single_file_onnx(weights_path: Path, out_onnx: Path, project_root: Path) -> None:
    sys.path.insert(0, str(project_root / "src"))
    from demo_web_app import load_resnet_checkpoint

    model = load_resnet_checkpoint(weights_path, torch.device("cpu"))
    dummy = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    print(f"Exporting {weights_path.name} -> {out_onnx.name} ...")
    torch.onnx.export(
        model,
        dummy,
        str(out_onnx),
        input_names=["input"],
        output_names=["logits"],
        opset_version=14,
        dynamo=False,
    )
    # Guarantee all weights are embedded in ONE single .onnx file (required for browser onnxruntime-web fetch)
    proto = onnx.load(str(out_onnx), load_external_data=True)
    onnx.save_model(proto, str(out_onnx), save_as_external_data=False)
    for sidecar in out_onnx.parent.glob(out_onnx.name + ".*"):
        sidecar.unlink(missing_ok=True)
    print(f"Verified single-file ONNX model: {out_onnx.stat().st_size / (1024 * 1024):.2f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ONNX and deploy Meme Mirror to a FREE Static Hugging Face Space.")
    parser.add_argument("--repo-id", required=True, help="Target Space repo id, e.g. yourname/meme-mirror")
    parser.add_argument("--private", action="store_true", help="Create the Space as private (default: public)")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root / "src"))
    from config import MEMES_DIR, POSE_CLASSES

    hf_dir = project_root / "hf_space"
    weights_src = project_root / "runs" / "solution1_cnn" / "exp1_resnet50_V5" / "best_cnn.pth"
    if not weights_src.exists():
        raise FileNotFoundError(f"Trained checkpoint not found: {weights_src}")

    api = HfApi()
    me = api.whoami()
    print(f"Authenticated on Hugging Face as: {me.get('name', 'unknown')}")

    api.create_repo(
        repo_id=args.repo_id,
        repo_type="space",
        space_sdk="static",
        private=args.private,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(prefix="meme_mirror_static_hf_") as tmp:
        stage = Path(tmp)
        shutil.copy2(hf_dir / "README.md", stage / "README.md")
        shutil.copy2(hf_dir / "index.html", stage / "index.html")
        export_trimmed_memes(MEMES_DIR, stage / "memes", POSE_CLASSES)
        export_single_file_onnx(weights_src, stage / "model.onnx", project_root)

        print(f"Uploading FREE Static Space bundle to https://huggingface.co/spaces/{args.repo_id} ...")
        api.upload_folder(
            folder_path=str(stage),
            repo_id=args.repo_id,
            repo_type="space",
            commit_message="Deploy 100% client-side ONNX Meme Mirror Cover Flow app (ResNet-50 V5)",
        )

    slug = args.repo_id.replace("/", "-").lower()
    print("\nDeployment complete! (100% free Static Space — never sleeps!)")
    print(f"  Space page: https://huggingface.co/spaces/{args.repo_id}")
    print(f"  Direct app: https://{slug}.hf.space")


if __name__ == "__main__":
    main()
