"""Solution 2: MediaPipe Geometric Landmarks -> PyTorch Feedforward MLP & Temporal LSTM.

Course Alignment Audit (MGSC 673):
----------------------------------
[IN-COURSE]
- Lectures 4-5 & Labs (`Feedforward_version4.ipynb`, Assignment 2):
    * `LandmarkMLP` (`nn.Module`): `104 -> 256 -> 128 -> 64 -> 8` with `LeakyReLU`
      (prevents dying ReLU), **Xavier uniform initialization** + zero biases, `Dropout(0.3)`,
      feature standardization using **training split mean/std applied identically to val/test**,
      `CrossEntropyLoss`, `optim.Adam`, and train/val loss & accuracy curves.
- Lecture 10 (Sequential Models — LSTM):
    * `LandmarkLSTM` (`nn.Module`): 2-layer `nn.LSTM` processing rolling temporal windows
      of `T=8` consecutive webcam frames (~0.65s) within each session, leveraging cell state
      and forget/input/output gates to capture gesture dynamics (e.g., raising hands up into
      Disintegrating Emoji or reaching toward the camera for Eminem Throwing).
- Lecture 11 (Explainable AI — Feature Importance Analysis):
    * Computes permutation feature importance across all 104 named facial blendshape and
      hand-to-face geometric features to explain *which physical cues* distinguish each meme!

[OUT-OF-TEXTBOOK]
- MediaPipe Face Blendshapes + Hand-to-Face feature extraction (`src/landmark_features.py`).
- Feature-space augmentation during training (Gaussian landmark jitter + random hand-slot
  dropout to simulate occasional hand-tracker flicker) + `BatchNorm1d` + `CosineAnnealingLR`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import (
    FEATURES_DIR,
    FIGURES_DIR,
    NUM_CLASSES,
    RESULTS_DIR,
    RUNS_DIR,
    device_summary,
    get_device,
    seed_everything,
    sync_device,
    to_rel_path,
)
from landmark_features import FEATURE_NAMES, NUM_FEATURES


def initialize_weights(layer: nn.Module) -> None:
    """[IN-COURSE: MGSC 673 Lecture 5 & Feedforward_version4.ipynb] Xavier uniform + zero bias."""
    if isinstance(layer, nn.Linear):
        nn.init.xavier_uniform_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


class LandmarkMLP(nn.Module):
    """[IN-COURSE: Lectures 4-5] Feedforward NN classifying 104-dim face/hand landmark vectors."""

    def __init__(self, in_dim: int = NUM_FEATURES, num_classes: int = NUM_CLASSES, dropout: float = 0.30) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, num_classes),
        )
        self.apply(initialize_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LandmarkLSTM(nn.Module):
    """[IN-COURSE: Lecture 10] Temporal LSTM classifying rolling T-frame landmark sequences."""

    def __init__(
        self,
        in_dim: int = NUM_FEATURES,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.head.apply(initialize_weights)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (batch, seq_len, in_dim) -> use final hidden representation h_T
        out, _ = self.lstm(x_seq)
        return self.head(out[:, -1, :])


def _load_split_npz(features_dir: Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = features_dir / f"features_{split}.npz"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}. Run `python src/landmark_features.py` first!")
    d = np.load(p, allow_pickle=True)
    return d["X"].astype(np.float32), d["y"].astype(np.int64), d["paths"], d["sessions"]


def _build_session_sequences(
    X: np.ndarray,
    y: np.ndarray,
    paths: np.ndarray,
    sessions: np.ndarray,
    seq_len: int = 8,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Group frames by (class_id, session) and slice rolling T-frame windows without crossing sessions."""
    X_seqs, y_seqs, p_seqs = [], [], []
    groups: Dict[Tuple[int, str], List[int]] = {}
    for idx in range(len(y)):
        key = (int(y[idx]), str(sessions[idx]))
        groups.setdefault(key, []).append(idx)

    for (cid, _sess), idxs in groups.items():
        if len(idxs) < seq_len:
            # Pad short sequences by repeating first frame
            pad = [idxs[0]] * (seq_len - len(idxs)) + idxs
            X_seqs.append(X[pad])
            y_seqs.append(cid)
            p_seqs.append(str(paths[idxs[-1]]))
            continue
        for end in range(seq_len, len(idxs) + 1):
            win = idxs[end - seq_len : end]
            X_seqs.append(X[win])
            y_seqs.append(cid)
            p_seqs.append(str(paths[win[-1]]))

    return np.stack(X_seqs, axis=0).astype(np.float32), np.array(y_seqs, dtype=np.int64), p_seqs


def _augment_landmark_batch(x: torch.Tensor, noise_std: float = 0.03, hand_drop_p: float = 0.08) -> torch.Tensor:
    """[OUT-OF-TEXTBOOK] Lightweight landmark jitter + occasional hand-slot flicker robustness."""
    out = x + torch.randn_like(x) * noise_std
    if hand_drop_p > 0:
        mask0 = (torch.rand(x.shape[0], device=x.device) < hand_drop_p).float()
        mask1 = (torch.rand(x.shape[0], device=x.device) < hand_drop_p).float()
        if x.ndim == 2:
            out[:, 60:82] *= (1.0 - mask0[:, None])
            out[:, 82:104] *= (1.0 - mask1[:, None])
        else:
            out[:, :, 60:82] *= (1.0 - mask0[:, None, None])
            out[:, :, 82:104] *= (1.0 - mask1[:, None, None])
    return out


def train_landmark_model(
    features_dir: Path = FEATURES_DIR,
    arch: str = "mlp",
    seq_len: int = 8,
    epochs: int = 45,
    batch_size: int = 64,
    lr: float = 1e-3,
    use_aug: bool = True,
    seed: int = 42,
    run_name: Optional[str] = None,
    out_json: Optional[Path] = None,
) -> Dict[str, object]:
    """Train Solution 2 (LandmarkMLP or Temporal LandmarkLSTM) with training-only standardization."""
    seed_everything(seed)
    device = get_device()
    name = run_name or f"landmarks_{arch}"

    X_tr, y_tr, p_tr, s_tr = _load_split_npz(features_dir, "train")
    X_va, y_va, p_va, s_va = _load_split_npz(features_dir, "val")

    # [IN-COURSE: Lecture 5 & Assignment 2 Q1] Standardize using TRAIN mean/std ONLY!
    mean = X_tr.mean(axis=0, keepdims=True)
    std = np.where(X_tr.std(axis=0, keepdims=True) < 1e-5, 1.0, X_tr.std(axis=0, keepdims=True))
    X_tr_n = (X_tr - mean) / std
    X_va_n = (X_va - mean) / std

    if arch == "lstm":
        X_tr_in, y_tr_in, _ = _build_session_sequences(X_tr_n, y_tr, p_tr, s_tr, seq_len=seq_len)
        X_va_in, y_va_in, _ = _build_session_sequences(X_va_n, y_va, p_va, s_va, seq_len=seq_len)
        model: nn.Module = LandmarkLSTM(in_dim=X_tr.shape[1], num_classes=NUM_CLASSES).to(device)
    else:
        X_tr_in, y_tr_in = X_tr_n, y_tr
        X_va_in, y_va_in = X_va_n, y_va
        model = LandmarkMLP(in_dim=X_tr.shape[1], num_classes=NUM_CLASSES).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_in), torch.from_numpy(y_tr_in)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=(arch == "mlp" and len(y_tr_in) > batch_size),
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va_in), torch.from_numpy(y_va_in)),
        batch_size=batch_size,
        shuffle=False,
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    run_dir = RUNS_DIR / "solution2_landmarks" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_weights = run_dir / f"best_{arch}.pth"

    history: List[Dict[str, float]] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            if use_aug:
                xb = _augment_landmark_batch(xb)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            tr_loss += float(loss.item()) * len(yb)
            tr_correct += int((logits.argmax(dim=1) == yb).sum().item())
            tr_total += len(yb)

        scheduler.step()

        model.eval()
        va_loss = 0.0
        va_correct = 0
        va_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss += float(loss.item()) * len(yb)
                va_correct += int((logits.argmax(dim=1) == yb).sum().item())
                va_total += len(yb)

        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss / max(1, tr_total), 4),
            "val_loss": round(va_loss / max(1, va_total), 4),
            "train_acc": round(tr_correct / max(1, tr_total), 4),
            "val_acc": round(va_correct / max(1, va_total), 4),
        }
        history.append(row)

        if row["val_acc"] > best_val_acc or (row["val_acc"] == best_val_acc and row["val_loss"] < best_val_loss):
            best_val_acc = row["val_acc"]
            best_val_loss = row["val_loss"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "arch": arch,
                    "in_dim": int(X_tr.shape[1]),
                    "seq_len": seq_len,
                    "mean": mean.squeeze(0),
                    "std": std.squeeze(0),
                },
                best_weights,
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"[Solution 2 - {name}] Ep {epoch:02d}/{epochs} | "
                f"tr_loss={row['train_loss']:.4f} acc={row['train_acc']:.3f} | "
                f"val_loss={row['val_loss']:.4f} acc={row['val_acc']:.3f}"
            )

    train_seconds = time.perf_counter() - t0
    total_params = sum(p.numel() for p in model.parameters())
    summary = {
        "solution": f"Solution 2: MediaPipe Landmarks + PyTorch {arch.upper()}",
        "arch": arch,
        "seq_len": seq_len if arch == "lstm" else 1,
        "use_aug": use_aug,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "device": device_summary(device),
        "best_weights": to_rel_path(best_weights),
        "train_seconds": round(train_seconds, 2),
        "total_params": int(total_params),
        "model_size_mb": round(best_weights.stat().st_size / (1024 * 1024), 3),
        "best_val_acc": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
        "history": history,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = out_json or (RESULTS_DIR / f"solution2_{arch}_train.json")
    save_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def predict_landmark_model(
    weights_path: Path,
    features_dir: Path = FEATURES_DIR,
    split: str = "test",
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[float]]:
    """Run inference on extracted landmark features, returning (y_true, y_pred, probs, paths, latencies_ms)."""
    dev = device or get_device()
    ckpt = torch.load(weights_path, map_location=dev, weights_only=False)
    arch = ckpt["arch"]
    seq_len = int(ckpt["seq_len"])
    mean = ckpt["mean"].astype(np.float32)
    std = ckpt["std"].astype(np.float32)

    if arch == "lstm":
        model: nn.Module = LandmarkLSTM(in_dim=int(ckpt["in_dim"]), num_classes=NUM_CLASSES)
    else:
        model = LandmarkMLP(in_dim=int(ckpt["in_dim"]), num_classes=NUM_CLASSES)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev).eval()

    X, y, paths, sessions = _load_split_npz(features_dir, split)
    X_n = (X - mean[None, :]) / std[None, :]

    if arch == "lstm":
        X_in, y_true, rel_paths = _build_session_sequences(X_n, y, paths, sessions, seq_len=seq_len)
    else:
        X_in, y_true, rel_paths = X_n, y, [str(p) for p in paths]

    tensors = [torch.from_numpy(X_in[i]).unsqueeze(0) for i in range(len(X_in))]
    with torch.no_grad():
        for t in tensors[: min(5, len(tensors))]:
            _ = model(t.to(dev))
    sync_device(dev)

    probs_list: List[np.ndarray] = []
    latencies_ms: List[float] = []
    with torch.no_grad():
        for t in tensors:
            t0 = time.perf_counter()
            logits = model(t.to(dev))
            sync_device(dev)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            probs_list.append(torch.softmax(logits, dim=1).squeeze(0).cpu().numpy())

    probs = np.stack(probs_list, axis=0)
    return y_true, probs.argmax(axis=1), probs, rel_paths, latencies_ms


def plot_permutation_feature_importance(
    weights_path: Path,
    features_dir: Path = FEATURES_DIR,
    split: str = "test",
    out_path: Path = FIGURES_DIR / "landmark_feature_importance.png",
    top_k: int = 15,
) -> Dict[str, float]:
    """[IN-COURSE: MGSC 673 Lecture 11 XAI — Feature Importance Analysis]
    Measure accuracy drop when permuting each of the 104 named facial/hand features.
    """
    dev = get_device()
    ckpt = torch.load(weights_path, map_location=dev, weights_only=False)
    model = LandmarkMLP(in_dim=int(ckpt["in_dim"]), num_classes=NUM_CLASSES)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev).eval()

    X, y, _, _ = _load_split_npz(features_dir, split)
    X_n = (X - ckpt["mean"][None, :]) / ckpt["std"][None, :]
    X_t = torch.from_numpy(X_n).to(dev)

    with torch.no_grad():
        base_acc = float((model(X_t).argmax(dim=1).cpu().numpy() == y).mean())

    rng = np.random.default_rng(42)
    drops: Dict[str, float] = {}
    for f_idx, fname in enumerate(FEATURE_NAMES):
        deltas = []
        for _ in range(5):
            X_perm = X_n.copy()
            X_perm[:, f_idx] = rng.permutation(X_perm[:, f_idx])
            with torch.no_grad():
                acc = float((model(torch.from_numpy(X_perm).to(dev)).argmax(dim=1).cpu().numpy() == y).mean())
            deltas.append(base_acc - acc)
        drops[fname] = round(float(np.mean(deltas)), 4)

    ranked = sorted(drops.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    labels = [k for k, _ in reversed(ranked)]
    vals = [v * 100.0 for _, v in reversed(ranked)]
    colors = ["#2563eb" if l.startswith("hand") else "#10b981" for l in labels]
    ax.barh(labels, vals, color=colors)
    ax.set_xlabel("Test Accuracy Drop When Feature Permuted (% points)")
    ax.set_title("Solution 2 (Landmark MLP) Top-15 Feature Importances — Face Blendshapes vs. Hand Geometry (Lecture 11 XAI)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    # Legend patches
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2563eb", label="Hand-to-Face Geometry"), Patch(color="#10b981", label="Facial Blendshapes / Geometry")], loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return dict(ranked)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Solution 2: MediaPipe Landmarks + PyTorch MLP or LSTM.")
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--arch", choices=["mlp", "lstm"], default="mlp")
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = train_landmark_model(
        features_dir=args.features_dir,
        arch=args.arch,
        seq_len=args.seq_len,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        use_aug=not args.no_aug,
        seed=args.seed,
    )
    if args.arch == "mlp":
        from config import PROJECT_ROOT
        plot_permutation_feature_importance(PROJECT_ROOT / str(summary["best_weights"]), features_dir=args.features_dir)


if __name__ == "__main__":
    main()
