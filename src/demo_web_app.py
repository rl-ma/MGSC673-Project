"""Live Browser-Based Split-Screen Meme Mirror Demo App (Powered by 100%-Accurate ResNet-50 V5).

No `cv2.imshow`, no `mediapipe` required locally, no macOS camera-permission hangs!
Uses Chrome/Safari's smooth WebRTC webcam preview on the LEFT and displays the matching
meme photo from `Memes/` on the RIGHT in real time, with live probability bars,
adjustable smoothing window & confidence threshold, and Apple M4 MPS / CUDA acceleration.

Usage (run in Terminal):
    cd "/Users/r/Documents/School/McGill MMA/MGSC673-Project"
    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 src/demo_web_app.py
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List
from urllib.parse import unquote

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from config import (
    DISPLAY_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    MEMES_DIR,
    NUM_CLASSES,
    POSE_CLASSES,
    RUNS_DIR,
    device_summary,
    get_device,
)


class _Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: nn.Module | None = None) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class _PureResNet50(nn.Module):
    """Exact state_dict-compatible ResNet-50 in pure torch.nn (zero torchvision import!)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(512 * _Bottleneck.expansion, num_classes))

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * _Bottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * _Bottleneck.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * _Bottleneck.expansion),
            )
        layers = [_Bottleneck(self.inplanes, planes, stride=stride, downsample=downsample)]
        self.inplanes = planes * _Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(_Bottleneck(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x)


_MEAN = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
_STD = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)


def EVAL_TF(img: Image.Image) -> torch.Tensor:
    """Pure PIL + NumPy ImageNet preprocessing (exact match to torchvision Resize+Normalize)."""
    resized = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    arr = (arr - _MEAN) / _STD
    return torch.from_numpy(arr)


def load_resnet_checkpoint(weights_path: Path, device: torch.device) -> nn.Module:
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Trained ResNet checkpoint not found at {weights_path}. "
            "Make sure mgsc673_meme_mirror_a100_outputs.zip is unzipped in the project root!"
        )
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    model = _PureResNet50(num_classes=NUM_CLASSES)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()

    # Warmup pass so first live webcam frame is instant
    with torch.no_grad():
        _ = model(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=device))
    return model


HTML_PAGE = r"""<!doctype html>
<html lang="en" class="welcome-locked" data-type="software" data-radius="soft" data-buttons="solid">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<meta name="page-type" content="software" />
<meta name="site-kind" content="software" />
<meta name="theme-color" content="#f7f9f8" />
<title>Meme Mirror — Live webcam pose matching</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Gabarito:wght@400..700&family=Figtree:wght@400..600&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet" />
<style>
  /* Dealt via design-taste-frontend: palette teal-on-paper, type gabarito (Gabarito / Figtree + DM Mono), radius soft */
  :root {
    --p-bg: #f7f9f8;
    --p-surface: #ebf0ee;
    --p-ink: #06525c;
    --p-muted: #2f737d;
    --p-accent: #06525c;
    --p-accent-ink: #f7f9f8;
    --p-action: #06525c;
    --p-action-ink: #f7f9f8;
    --p-inv-bg: #06525c;
    --p-inv-surface: #205d66;
    --p-inv-ink: #f7f9f8;
    --p-inv-muted: #c1d0d2;
    --line: rgba(6, 82, 92, 0.14);
    --line-strong: rgba(6, 82, 92, 0.28);
    --font-display: "Gabarito", system-ui, sans-serif;
    --font-text: "Figtree", system-ui, sans-serif;
    --font-mono: "DM Mono", ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
    --r-lg: 20px;
    --r-md: 12px;
    --r-sm: 8px;
    --r-btn: 10px;
    --nav-h: 64px;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
  }

  * { box-sizing: border-box; }
  html, body { margin: 0; background: var(--p-bg); color: var(--p-ink); font-family: var(--font-text); font-size: 16px; line-height: 1.55; -webkit-font-smoothing: antialiased; }
  @media (min-width: 861px) and (min-height: 640px) {
    html.welcome-locked, body.welcome-locked { overflow: hidden; height: 100dvh; }
  }

  .wrap { max-width: 1280px; margin: 0 auto; padding-left: 48px; padding-right: 48px; }
  @media (max-width: 768px) { .wrap { padding-left: 20px; padding-right: 20px; } }

  /* Fixed opaque top nav with 1px hairline */
  header.nav {
    position: fixed; top: 0; left: 0; right: 0; height: var(--nav-h);
    background: var(--p-bg); border-bottom: 1px solid var(--line); z-index: 20;
    display: flex; align-items: center;
  }
  header.nav .wrap { width: 100%; display: flex; align-items: center; justify-content: space-between; gap: 16px; }
  .brand { display: inline-flex; align-items: center; gap: 10px; font-family: var(--font-display); font-size: 20px; font-weight: 500; letter-spacing: -0.02em; color: var(--p-ink); text-decoration: none; }
  .brand-mark { width: 22px; height: 22px; border-radius: 6px; background: var(--p-ink); display: inline-flex; align-items: center; justify-content: center; }
  .brand-mark span { width: 8px; height: 8px; border-radius: 50%; background: var(--p-bg); display: block; }
  .nav-meta { display: flex; align-items: center; gap: 12px; font-family: var(--font-mono); font-size: 13px; color: var(--p-muted); }
  .nav-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--p-ink); display: inline-block; }

  /* Buttons — single system (solid primary + hairline secondary) */
  button { font-family: var(--font-text); cursor: pointer; border: none; transition: transform 160ms var(--ease), background-color 160ms var(--ease), border-color 160ms var(--ease), color 160ms var(--ease); }
  button:focus-visible { outline: 2px solid var(--p-action); outline-offset: 3px; }
  button:active { transform: scale(0.985); }

  .btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 10px;
    border-radius: var(--r-btn); font-weight: 500; text-decoration: none; white-space: nowrap;
  }
  .btn--primary {
    background: var(--p-action); color: var(--p-action-ink);
    height: 58px; padding: 0 34px; font-size: 18px; font-weight: 600; letter-spacing: -0.01em;
  }
  .btn--primary:hover { background: #043e46; transform: translateY(-1px); }
  .btn--primary .m-arrow { transition: transform 180ms var(--ease); }
  .btn--primary:hover .m-arrow { transform: translateX(4px); }

  .btn--secondary {
    background: transparent; color: var(--p-ink); border: 1px solid var(--line-strong);
    height: 44px; padding: 0 18px; font-size: 15px; font-weight: 500;
  }
  .btn--secondary:hover { background: var(--p-surface); border-color: var(--p-ink); transform: translateY(-1px); }
  .btn--secondary.is-paused { background: var(--p-inv-bg); color: var(--p-inv-ink); border-color: var(--p-inv-bg); }

  /* Hero load entrance */
  @keyframes heroEnter {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
  }
  [data-enter] { animation: heroEnter 520ms var(--ease) both; }
  @media (prefers-reduced-motion: reduce) {
    [data-enter] { animation: none; }
    * { transition: none !important; }
  }

  main { padding-top: var(--nav-h); }

  /* ==================== WELCOME VIEW (LOCKED ONE-PAGE ON DESKTOP, SCROLLABLE ON MOBILE) ==================== */
  #welcomeView {
    display: block;
    padding-bottom: 36px;
  }
  #welcomeView .wrap {
    display: flex;
    flex-direction: column;
  }
  @media (min-width: 861px) and (min-height: 640px) {
    #welcomeView {
      height: calc(100dvh - var(--nav-h));
      overflow: hidden;
      padding-bottom: 0;
    }
    #welcomeView .wrap {
      height: 100%;
      padding-bottom: 18px;
    }
  }
  #cameraView { display: none; padding-bottom: 56px; }

  .hero-block {
    flex: 0 0 auto;
    padding: 20px 0 18px;
    border-bottom: 1px solid var(--line);
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) auto;
    align-items: center;
    gap: 24px;
  }
  @media (max-width: 860px) {
    .hero-block { grid-template-columns: 1fr; align-items: start; padding: 16px 0 14px; gap: 14px; }
    .btn--primary { width: 100%; height: 50px; font-size: 16px; }
  }
  .hero-fact { font-family: var(--font-mono); font-size: 12.5px; font-weight: 500; color: var(--p-muted); margin-bottom: 6px; }
  .hero-title {
    font-family: var(--font-display); font-weight: 500;
    font-size: clamp(30px, 3.4vw, 44px); line-height: 1.05; letter-spacing: -0.04em;
    margin: 0 0 6px; color: var(--p-ink);
  }
  .hero-lead { margin: 0; font-size: 15.5px; line-height: 1.45; color: var(--p-muted); max-width: 58ch; }
  .hero-cta-wrap { display: flex; flex-direction: column; align-items: flex-end; gap: 6px; }
  @media (max-width: 860px) { .hero-cta-wrap { align-items: stretch; } }
  .hero-note { font-size: 12.5px; color: var(--p-muted); }

  /* ==================== IPOD COVER FLOW SHOWCASE ==================== */
  .coverflow-section {
    flex: 1 1 auto;
    min-height: 0;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding-top: 8px;
  }
  .cf-icon-btn {
    height: 36px; min-width: 36px; padding: 0 11px; border-radius: var(--r-btn);
    background: var(--p-bg); color: var(--p-ink); border: 1px solid var(--line-strong);
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    font-size: 13.5px; font-weight: 500; flex-shrink: 0;
  }
  .cf-icon-btn:hover { background: var(--p-inv-bg); color: var(--p-inv-ink); border-color: var(--p-inv-bg); }
  .cf-icon-btn.is-active { background: var(--p-inv-bg); color: var(--p-inv-ink); border-color: var(--p-inv-bg); }
  .cf-pulse {
    width: 7px; height: 7px; border-radius: 50%; background: currentColor; display: inline-block;
  }

  .cf-stage {
    position: relative;
    flex: 1 1 auto;
    min-height: 200px;
    width: 100%;
    overflow: hidden;
    user-select: none;
    background: radial-gradient(ellipse 68% 42% at 50% 88%, rgba(6, 82, 92, 0.10) 0%, transparent 72%);
  }
  @media (max-width: 860px), (max-height: 639px) {
    .cf-stage { flex: 0 0 auto; height: 270px; }
    .cf-card img { max-width: 60vw; max-height: 210px; }
  }

  .cf-track {
    position: relative;
    width: 100%;
    height: 100%;
    perspective: 1150px;
  }

  .cf-card {
    position: absolute;
    left: 50%;
    top: 49%;
    padding: 0;
    margin: 0;
    border-radius: 16px;
    overflow: hidden;
    border: 2px solid rgba(6, 82, 92, 0.22);
    background: var(--p-bg);
    box-shadow: 0 22px 46px rgba(6, 82, 92, 0.22), 0 4px 12px rgba(6, 82, 92, 0.10);
    cursor: pointer;
    transform-origin: center center;
    transition: transform 540ms var(--ease), opacity 420ms var(--ease), filter 420ms var(--ease), border-color 280ms var(--ease), box-shadow 420ms var(--ease);
    will-change: transform, opacity;
  }
  .cf-card[data-clickable="true"]:hover {
    border-color: var(--p-ink);
  }
  .cf-card.is-center {
    border-color: var(--p-ink);
    box-shadow: 0 28px 60px rgba(6, 82, 92, 0.30), 0 6px 16px rgba(6, 82, 92, 0.14);
  }
  .cf-card img {
    display: block;
    width: auto;
    height: auto;
    max-width: min(350px, 72vw);
    max-height: clamp(165px, 34dvh, 285px);
    pointer-events: none;
    -webkit-user-drag: none;
  }

  .cf-readout {
    flex: 0 0 auto;
    width: 100%;
    max-width: 780px;
    margin: 2px auto 0;
    padding: 14px 18px 15px;
    background: var(--p-surface);
    border: 1px solid var(--line);
    border-radius: var(--r-lg);
  }
  .cf-readout-bar {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr) auto;
    align-items: center;
    gap: 14px;
  }
  .cf-readout-center { text-align: center; min-width: 0; }
  .cf-readout-top {
    display: flex; align-items: center; justify-content: center; gap: 10px; flex-wrap: wrap;
    margin-bottom: 4px;
  }
  .cf-index { font-family: var(--font-mono); font-size: 12.5px; color: var(--p-muted); }
  .cf-title {
    font-family: var(--font-display); font-size: 22px; font-weight: 500;
    letter-spacing: -0.025em; color: var(--p-ink); margin: 0;
  }
  .cf-cue { margin: 0; font-size: 15px; color: var(--p-muted); line-height: 1.4; }
  .cf-readout-controls {
    display: flex; align-items: center; justify-content: center; gap: 8px; margin-top: 10px;
  }

  .cf-progress {
    width: 100%; height: 3px; background: rgba(6, 82, 92, 0.12);
    border-radius: 999px; overflow: hidden; margin-top: 10px;
  }
  .cf-progress-fill {
    height: 100%; width: 0%; background: var(--p-ink); border-radius: 999px;
  }

  .cf-pills {
    flex: 0 0 auto;
    display: flex; flex-wrap: wrap; justify-content: center; gap: 7px;
    margin-top: 12px;
  }
  .cf-pill {
    height: 31px; padding: 0 11px; border-radius: 999px;
    background: transparent; color: var(--p-muted); border: 1px solid var(--line-strong);
    font-size: 13px; font-weight: 500;
    display: inline-flex; align-items: center; gap: 6px;
  }
  .cf-pill:hover { background: var(--p-surface); color: var(--p-ink); border-color: var(--p-ink); }
  .cf-pill.is-active { background: var(--p-inv-bg); color: var(--p-inv-ink); border-color: var(--p-inv-bg); }
  .cf-pill span { font-family: var(--font-mono); font-size: 11px; opacity: 0.78; }

  /* ==================== CAMERA VIEW ==================== */
  .cam-bar {
    padding: 24px 0 20px; display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 14px;
  }
  .cam-bar-left { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
  .cam-bar h2 { font-family: var(--font-display); font-size: 26px; font-weight: 500; letter-spacing: -0.03em; margin: 0; }
  .cam-telemetry { font-family: var(--font-mono); font-size: 13px; color: var(--p-muted); background: var(--p-surface); border: 1px solid var(--line); padding: 7px 12px; border-radius: var(--r-sm); }

  .stage-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; align-items: start; }
  @media (max-width: 860px) { .stage-grid { grid-template-columns: 1fr; } }

  .stage-card {
    background: var(--p-surface); border: 1px solid var(--line); border-radius: var(--r-lg);
    overflow: hidden; display: flex; flex-direction: column; transition: border-color 180ms var(--ease);
  }
  .stage-card.matched { border-color: var(--p-ink); }
  .stage-head {
    padding: 14px 18px; display: flex; align-items: center; justify-content: space-between; gap: 10px;
    border-bottom: 1px solid var(--line); font-size: 14px; font-weight: 500;
  }
  .stage-head .label { font-family: var(--font-display); font-size: 17px; color: var(--p-ink); }
  .stage-head .meta { font-family: var(--font-mono); font-size: 13px; color: var(--p-muted); }

  .stage-media { width: 100%; aspect-ratio: 4 / 3; background: var(--p-inv-bg); position: relative; overflow: hidden; }
  #memePanel .stage-media { background: var(--p-surface); }
  video { width: 100%; height: 100%; object-fit: cover; display: block; transform: scaleX(-1); }
  #memeImg { width: 100%; height: 100%; object-fit: contain; display: none; }
  #neutralStage {
    width: 100%; height: 100%; display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 28px; text-align: center; background: var(--p-inv-bg); color: var(--p-inv-ink);
  }
  #neutralStage .big { font-family: var(--font-display); font-size: 26px; font-weight: 500; letter-spacing: -0.02em; margin-bottom: 8px; }
  #neutralStage p { margin: 0; font-size: 15px; color: var(--p-inv-muted); max-width: 34ch; }

  .bars-box { padding: 14px 18px 16px; border-top: 1px solid var(--line); display: flex; flex-direction: column; gap: 7px; }
  .bar-row { display: grid; grid-template-columns: 168px 1fr 44px; align-items: center; gap: 10px; font-size: 13px; }
  .bar-name { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--p-ink); }
  .bar-track { height: 7px; background: rgba(6, 82, 92, 0.12); border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; width: 0%; background: var(--p-muted); border-radius: 999px; transition: width 70ms linear; }
  .bar-fill.top { background: var(--p-ink); }
  .bar-pct { font-family: var(--font-mono); font-size: 12.5px; text-align: right; color: var(--p-muted); }

  /* 7-meme progress strip */
  .strip-box {
    margin-top: 24px; background: var(--p-surface); border: 1px solid var(--line);
    border-radius: var(--r-lg); padding: 16px 18px;
  }
  .strip-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 12px; font-size: 14px; }
  .strip-head strong { font-family: var(--font-display); font-size: 16px; font-weight: 500; }
  .strip-head span { font-family: var(--font-mono); font-size: 13px; color: var(--p-muted); }
  .mini-strip { display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 10px; align-items: start; }
  @media (max-width: 820px) { .mini-strip { grid-template-columns: repeat(4, minmax(0, 1fr)); } }
  .mini-item {
    border: 1px solid var(--line); border-radius: var(--r-md); overflow: hidden; background: var(--p-bg);
    transition: transform 160ms var(--ease), border-color 160ms var(--ease);
  }
  .mini-item.active { border-color: var(--p-ink); transform: translateY(-2px); border-width: 2px; }
  .mini-item.unlocked .mini-head { background: var(--p-inv-bg); color: var(--p-inv-ink); }
  .mini-head {
    padding: 5px 7px; font-size: 12px; font-weight: 500; color: var(--p-ink);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; border-bottom: 1px solid var(--line);
  }
  .mini-item img { width: 100%; height: auto; display: block; }

  .controls-bar {
    margin-top: 16px; padding: 14px 18px; background: var(--p-surface); border: 1px solid var(--line);
    border-radius: var(--r-md); display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 16px;
  }
  .ctrl-group { display: flex; flex-wrap: wrap; align-items: center; gap: 22px; }
  .ctrl { display: inline-flex; align-items: center; gap: 10px; font-size: 14px; color: var(--p-ink); }
  .ctrl b { font-family: var(--font-mono); font-weight: 500; min-width: 34px; }
  input[type="range"] { accent-color: var(--p-ink); cursor: pointer; }
  canvas { display: none; }
</style>
</head>
<body class="welcome-locked">
  <header class="nav">
    <div class="wrap">
      <a class="brand" href="#top" id="brandHome">
        <span class="brand-mark" aria-hidden="true"><span></span></span>
        Meme Mirror
      </a>
      <div class="nav-meta">
        <span class="nav-dot" aria-hidden="true"></span>
        <span id="devBadge">Loading ResNet-50...</span>
      </div>
    </div>
  </header>

  <main id="top">
    <!-- ==================== WELCOME VIEW ==================== -->
    <section id="welcomeView">
      <div class="wrap">
        <div class="hero-block" data-enter>
          <div>
            <div class="hero-fact">ResNet-50 V5 · 100% unseen-session test accuracy · MGSC 673 Deep Learning</div>
            <h1 class="hero-title">Make the face, mirror the meme.</h1>
            <p class="hero-lead">
              Preview the seven target poses below, then open your webcam to match your facial expression and hand gestures in real time.
            </p>
          </div>
          <div class="hero-cta-wrap">
            <button class="btn btn--primary" id="startCameraBtn">
              Start live camera
              <svg class="m-arrow" width="18" height="18" viewBox="0 0 18 18" fill="none" aria-hidden="true">
                <path d="M3.5 9H14.5M14.5 9L9.75 4.25M14.5 9L9.75 13.75" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
              </svg>
            </button>
            <div class="hero-note">Frames processed in memory only — never saved</div>
          </div>
        </div>

        <div class="coverflow-section">
          <div class="cf-stage" id="cfStage">
            <div class="cf-track" id="cfTrack"></div>
          </div>

          <div class="cf-readout">
            <div class="cf-readout-bar">
              <button class="cf-icon-btn" id="cfPrevBtn" aria-label="Previous meme">←</button>
              <div class="cf-readout-center">
                <div class="cf-readout-top">
                  <span class="cf-index" id="cfIndex">01 / 07</span>
                  <h3 class="cf-title" id="cfTitle">Loading...</h3>
                </div>
                <p class="cf-cue" id="cfCue"></p>
              </div>
              <button class="cf-icon-btn" id="cfNextBtn" aria-label="Next meme">→</button>
            </div>
            <div class="cf-readout-controls">
              <button class="cf-icon-btn is-active" id="cfAutoBtn" aria-pressed="true">
                <span class="cf-pulse" aria-hidden="true"></span>
                <span id="cfAutoLabel">Auto shuffle: 5s</span>
              </button>
            </div>
            <div class="cf-progress" aria-hidden="true">
              <div class="cf-progress-fill" id="cfProgressFill"></div>
            </div>
          </div>

          <div class="cf-pills" id="cfPills"></div>
        </div>
      </div>
    </section>

    <!-- ==================== CAMERA VIEW ==================== -->
    <section id="cameraView">
      <div class="wrap">
        <div class="cam-bar">
          <div class="cam-bar-left">
            <button class="btn btn--secondary" id="backWelcomeBtn">← All memes</button>
            <h2>Live mirror</h2>
          </div>
          <div class="cam-telemetry" id="fpsBadge">-- FPS · -- ms</div>
        </div>

        <div class="stage-grid">
          <div class="stage-card">
            <div class="stage-head">
              <span class="label">Your webcam</span>
              <span class="meta" id="camStatus">Starting camera...</span>
            </div>
            <div class="stage-media">
              <video id="vid" autoplay playsinline muted></video>
            </div>
            <div class="bars-box" id="probBars"></div>
          </div>

          <div class="stage-card" id="memePanel">
            <div class="stage-head">
              <span class="label" id="matchTitle">Neutral</span>
              <span class="meta" id="confBadge">Confidence --</span>
            </div>
            <div class="stage-media">
              <img id="memeImg" alt="Matched meme" />
              <div id="neutralStage">
                <div class="big">Strike a meme pose</div>
                <p>Match any of the seven expressions and hand gestures in the strip below.</p>
              </div>
            </div>
          </div>
        </div>

        <div class="strip-box">
          <div class="strip-head">
            <strong>Session checklist</strong>
            <span id="unlockedCount">0 / 7 matched</span>
          </div>
          <div class="mini-strip" id="miniStrip"></div>
        </div>

        <div class="controls-bar">
          <div class="ctrl-group">
            <label class="ctrl">
              Confidence threshold
              <b id="thrVal">0.55</b>
              <input type="range" id="thrSlider" min="0.30" max="0.90" step="0.05" value="0.55" />
            </label>
            <label class="ctrl">
              Smoothing window
              <b id="winVal">4</b>
              <input type="range" id="winSlider" min="1" max="8" step="1" value="4" />
            </label>
          </div>
          <button class="btn btn--secondary" id="toggleBtn">Pause camera</button>
        </div>
      </div>
    </section>
  </main>

  <canvas id="capCanvas"></canvas>

<script>
let classes = [];
let memesOnly = [];
let cfIndex = 0;
let cfAuto = true;
let cfTimer = null;
let cfBag = [];
const CF_INTERVAL_MS = 5000;

let running = false;
let inFlight = false;
let mediaStream = null;
let rafId = null;
let history = [];
let unlocked = new Set();
let lastTick = performance.now();

const welcomeView = document.getElementById("welcomeView");
const cameraView = document.getElementById("cameraView");
const vid = document.getElementById("vid");
const canvas = document.getElementById("capCanvas");
const ctx = canvas.getContext("2d");
const memePanel = document.getElementById("memePanel");
const memeImg = document.getElementById("memeImg");
const neutralStage = document.getElementById("neutralStage");
const matchTitle = document.getElementById("matchTitle");
const confBadge = document.getElementById("confBadge");
const fpsBadge = document.getElementById("fpsBadge");
const thrSlider = document.getElementById("thrSlider");
const winSlider = document.getElementById("winSlider");

thrSlider.oninput = () => document.getElementById("thrVal").textContent = parseFloat(thrSlider.value).toFixed(2);
winSlider.oninput = () => {
  document.getElementById("winVal").textContent = winSlider.value;
  history = [];
};
document.getElementById("toggleBtn").onclick = (e) => {
  running = !running;
  e.target.textContent = running ? "Pause camera" : "Resume camera";
  e.target.classList.toggle("is-paused", !running);
};
document.getElementById("brandHome").onclick = (e) => {
  e.preventDefault();
  if (cameraView.style.display === "block") exitCameraView();
};

function refillShuffleBag(excludeIdx) {
  cfBag = memesOnly.map((_, idx) => idx).filter(idx => idx !== excludeIdx);
  for (let i = cfBag.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [cfBag[i], cfBag[j]] = [cfBag[j], cfBag[i]];
  }
}

function restartCfProgress() {
  const fill = document.getElementById("cfProgressFill");
  if (!fill) return;
  fill.style.transition = "none";
  fill.style.width = "0%";
  if (!cfAuto || cameraView.style.display === "block") return;
  void fill.offsetWidth;
  fill.style.transition = `width ${CF_INTERVAL_MS}ms linear`;
  fill.style.width = "100%";
}

function resetCfTimer() {
  if (cfTimer) { clearInterval(cfTimer); cfTimer = null; }
  restartCfProgress();
  if (!cfAuto || memesOnly.length < 2 || cameraView.style.display === "block") return;
  cfTimer = setInterval(() => {
    if (cfBag.length === 0) refillShuffleBag(cfIndex);
    const nextIdx = cfBag.pop();
    setCoverFlow(nextIdx, false);
  }, CF_INTERVAL_MS);
}

function updateAutoButton() {
  const btn = document.getElementById("cfAutoBtn");
  const lbl = document.getElementById("cfAutoLabel");
  btn.classList.toggle("is-active", cfAuto);
  btn.setAttribute("aria-pressed", String(cfAuto));
  lbl.textContent = cfAuto ? "Auto shuffle: 5s" : "Shuffle paused";
}

function renderCoverFlow(instant = false) {
  const n = memesOnly.length;
  if (!n) return;
  const stageW = document.getElementById("cfStage").clientWidth || 1080;
  const spread = Math.min(1, Math.max(0.46, stageW / 1060));
  const half = Math.floor(n / 2);

  memesOnly.forEach((c, i) => {
    const card = document.getElementById(`cfcard_${i}`);
    if (!card) return;
    let diff = i - cfIndex;
    if (diff > half) diff -= n;
    if (diff < -half) diff += n;

    const prevDiff = card.dataset.diff !== undefined ? parseInt(card.dataset.diff, 10) : diff;
    const wrapped = !instant && Math.abs(diff - prevDiff) >= 5;
    card.dataset.diff = String(diff);

    const abs = Math.abs(diff);
    const sign = Math.sign(diff);
    let tx = 0, tz = 120, ry = 0, sc = 1, op = 1, z = 10, br = 1;
    if (abs === 1) {
      tx = sign * Math.min(255 * spread, stageW * 0.28); tz = 10; ry = -sign * 42; sc = 0.84; op = 0.92; z = 7; br = 0.93;
    } else if (abs === 2) {
      tx = sign * Math.min(420 * spread, stageW * 0.43); tz = -75; ry = -sign * 54; sc = 0.72; op = 0.72; z = 4; br = 0.85;
    } else if (abs >= 3) {
      tx = sign * Math.min(535 * spread, stageW * 0.50); tz = -150; ry = -sign * 64; sc = 0.58; op = 0.26; z = 1; br = 0.72;
    }

    if (instant || wrapped) {
      card.style.transition = "none";
    }
    card.style.transform = `translate(-50%, -50%) translateX(${tx.toFixed(1)}px) translateZ(${tz}px) rotateY(${ry}deg) scale(${sc})`;
    card.style.opacity = String(op);
    card.style.zIndex = String(z);
    card.style.filter = `brightness(${br})`;
    const clickable = abs <= 2;
    card.style.pointerEvents = clickable ? "auto" : "none";
    card.style.cursor = clickable ? "pointer" : "default";
    card.dataset.clickable = String(clickable);
    card.tabIndex = clickable ? 0 : -1;
    card.classList.toggle("is-center", diff === 0);

    if (instant || wrapped) {
      void card.offsetWidth;
      card.style.transition = "";
    }

    const pill = document.getElementById(`cfpill_${i}`);
    if (pill) pill.classList.toggle("is-active", i === cfIndex);
  });

  const active = memesOnly[cfIndex];
  document.getElementById("cfIndex").textContent = `0${cfIndex + 1} / 0${n}`;
  document.getElementById("cfTitle").textContent = active.display_name;
  document.getElementById("cfCue").textContent = active.pose_prompt;
}

function setCoverFlow(idx, resetClock = true) {
  const n = memesOnly.length;
  if (!n) return;
  cfIndex = ((idx % n) + n) % n;
  renderCoverFlow(false);
  if (resetClock) {
    resetCfTimer();
  } else {
    restartCfProgress();
  }
}

document.getElementById("cfPrevBtn").onclick = () => setCoverFlow(cfIndex - 1, true);
document.getElementById("cfNextBtn").onclick = () => setCoverFlow(cfIndex + 1, true);
document.getElementById("cfAutoBtn").onclick = () => {
  cfAuto = !cfAuto;
  updateAutoButton();
  resetCfTimer();
};
window.addEventListener("resize", () => {
  if (welcomeView.style.display !== "none") renderCoverFlow(true);
});
window.addEventListener("keydown", (e) => {
  if (cameraView.style.display === "block") return;
  if (e.key === "ArrowLeft") setCoverFlow(cfIndex - 1, true);
  else if (e.key === "ArrowRight") setCoverFlow(cfIndex + 1, true);
});

async function init() {
  const res = await fetch("/api/info");
  const info = await res.json();
  classes = info.classes;
  document.getElementById("devBadge").textContent = info.device;

  memesOnly = classes.filter(c => c.filename);
  document.getElementById("cfTrack").innerHTML = memesOnly.map((c, i) => `
    <div class="cf-card" id="cfcard_${i}" data-idx="${i}" role="button" tabindex="0" aria-label="${c.display_name}">
      <img src="/memes/${encodeURIComponent(c.filename)}" alt="${c.display_name}" />
    </div>
  `).join("");

  document.getElementById("cfPills").innerHTML = memesOnly.map((c, i) => `
    <button class="cf-pill" id="cfpill_${i}" data-idx="${i}">
      <span>0${i + 1}</span>${c.display_name}
    </button>
  `).join("");

  memesOnly.forEach((_, i) => {
    const card = document.getElementById(`cfcard_${i}`);
    card.onclick = () => {
      if (i === cfIndex) {
        cfAuto = !cfAuto;
        updateAutoButton();
        resetCfTimer();
      } else {
        setCoverFlow(i, true);
      }
    };
    document.getElementById(`cfpill_${i}`).onclick = () => setCoverFlow(i, true);
  });

  refillShuffleBag(0);
  updateAutoButton();
  renderCoverFlow(true);
  resetCfTimer();

  document.getElementById("probBars").innerHTML = classes.map((c, i) => `
    <div class="bar-row">
      <span class="bar-name">${c.display_name}</span>
      <div class="bar-track"><div class="bar-fill" id="bf_${i}"></div></div>
      <span class="bar-pct" id="bp_${i}">0%</span>
    </div>
  `).join("");

  document.getElementById("miniStrip").innerHTML = memesOnly.map(c => `
    <div class="mini-item" id="mini_${c.id}" title="${c.pose_prompt}">
      <div class="mini-head" id="mininame_${c.id}">${c.display_name}</div>
      <img src="/memes/${encodeURIComponent(c.filename)}" alt="${c.display_name}" />
    </div>
  `).join("");
}

async function enterCameraView() {
  if (cfTimer) { clearInterval(cfTimer); cfTimer = null; }
  document.documentElement.classList.remove("welcome-locked");
  document.body.classList.remove("welcome-locked");
  welcomeView.style.display = "none";
  cameraView.style.display = "block";
  window.scrollTo({ top: 0, behavior: "instant" });
  history = [];
  document.getElementById("camStatus").textContent = "Starting camera...";

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    vid.srcObject = mediaStream;
    document.getElementById("camStatus").textContent = "Live";
    running = true;
    const tb = document.getElementById("toggleBtn");
    tb.textContent = "Pause camera";
    tb.classList.remove("is-paused");
    if (!rafId) rafId = requestAnimationFrame(loop);
  } catch (err) {
    document.getElementById("camStatus").textContent = "Camera blocked";
    alert("Please allow camera access in your browser and try again.");
  }
}

function exitCameraView() {
  running = false;
  if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
  if (mediaStream) {
    mediaStream.getTracks().forEach(t => t.stop());
    mediaStream = null;
    vid.srcObject = null;
  }
  cameraView.style.display = "none";
  welcomeView.style.display = "block";
  document.documentElement.classList.add("welcome-locked");
  document.body.classList.add("welcome-locked");
  window.scrollTo({ top: 0, behavior: "instant" });
  renderCoverFlow(true);
  resetCfTimer();
}

document.getElementById("startCameraBtn").onclick = enterCameraView;
document.getElementById("backWelcomeBtn").onclick = exitCameraView;

function majorityVote(cid) {
  const win = parseInt(winSlider.value, 10);
  history.push(cid);
  while (history.length > win) history.shift();
  const counts = {};
  let best = cid, bestC = 0;
  for (const x of history) {
    counts[x] = (counts[x] || 0) + 1;
    if (counts[x] > bestC) { bestC = counts[x]; best = x; }
  }
  return best;
}

function updateUI(data) {
  const probs = data.probs;
  const topCid = data.pred_id;
  const topConf = probs[topCid];
  const thr = parseFloat(thrSlider.value);

  probs.forEach((p, i) => {
    const pct = Math.round(p * 100);
    const fill = document.getElementById(`bf_${i}`);
    fill.style.width = `${pct}%`;
    fill.classList.toggle("top", i === topCid && p >= thr);
    document.getElementById(`bp_${i}`).textContent = `${pct}%`;
  });

  const voted = majorityVote(topConf >= thr ? topCid : 0);
  const cls = classes[voted];

  confBadge.textContent = `Confidence ${(probs[voted] * 100).toFixed(1)}%`;
  matchTitle.textContent = cls.display_name;
  memePanel.classList.toggle("matched", voted !== 0);

  if (voted !== 0) {
    unlocked.add(voted);
    document.getElementById("unlockedCount").textContent = `${unlocked.size} / 7 matched`;
  }
  classes.filter(c => c.filename).forEach(c => {
    const el = document.getElementById(`mini_${c.id}`);
    el.classList.toggle("active", c.id === voted);
    el.classList.toggle("unlocked", unlocked.has(c.id));
    document.getElementById(`mininame_${c.id}`).textContent = (unlocked.has(c.id) ? "✓ " : "") + c.display_name;
  });

  if (cls.filename) {
    const targetSrc = "/memes/" + encodeURIComponent(cls.filename);
    if (!memeImg.src.endsWith(targetSrc)) memeImg.src = targetSrc;
    memeImg.style.display = "block";
    neutralStage.style.display = "none";
  } else {
    memeImg.style.display = "none";
    neutralStage.style.display = "flex";
  }

  const now = performance.now();
  const fps = 1000 / Math.max(1, now - lastTick);
  lastTick = now;
  fpsBadge.textContent = `${fps.toFixed(1)} FPS · ${data.infer_ms.toFixed(1)} ms`;
}

async function loop() {
  rafId = null;
  if (cameraView.style.display !== "block") return;
  if (running && !inFlight && vid.videoWidth > 0) {
    inFlight = true;
    try {
      const targetH = 224;
      const targetW = Math.round(vid.videoWidth * (targetH / vid.videoHeight));
      canvas.width = targetW;
      canvas.height = targetH;
      ctx.save();
      ctx.scale(-1, 1);
      ctx.drawImage(vid, -targetW, 0, targetW, targetH);
      ctx.restore();

      const dataUrl = canvas.toDataURL("image/jpeg", 0.80);
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrl })
      });
      if (resp.ok) updateUI(await resp.json());
    } catch (e) {
      console.error(e);
    } finally {
      inFlight = false;
    }
  }
  rafId = requestAnimationFrame(loop);
}

init();
</script>
</body>
</html>
"""


def create_server(model: nn.Module, device: torch.device, port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    dev_label = device_summary(device)
    meme_cache: Dict[str, bytes] = {}

    class DemoHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/health":
                self._send_json({"status": "ok", "device": dev_label})
            elif self.path == "/api/info":
                self._send_json({"device": dev_label, "classes": POSE_CLASSES})
            elif self.path.startswith("/memes/"):
                fname = Path(unquote(self.path[len("/memes/") :])).name
                fp = MEMES_DIR / fname
                if not fp.exists():
                    self.send_error(404)
                    return
                if fname not in meme_cache:
                    # Auto-trim white letterbox bars (e.g., cat.webp) & flatten alpha cleanly in memory
                    pil = Image.open(fp).convert("RGBA")
                    rgba = np.array(pil)
                    alpha = rgba[:, :, 3]
                    if alpha.mean() > 250:
                        non_white = np.any(rgba[:, :, :3] < 245, axis=2)
                        rows = np.where(non_white.any(axis=1))[0]
                        cols = np.where(non_white.any(axis=0))[0]
                        if len(rows) > 10 and len(cols) > 10:
                            rgba = rgba[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
                    a = rgba[:, :, 3:4].astype(np.float32) / 255.0
                    rgb = (rgba[:, :, :3].astype(np.float32) * a + 248.0 * (1.0 - a)).astype(np.uint8)
                    buf = io.BytesIO()
                    Image.fromarray(rgb).save(buf, format="JPEG", quality=92)
                    meme_cache[fname] = buf.getvalue()
                data = meme_cache[fname]
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/predict":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            data_url = json.loads(raw.decode("utf-8"))["image"]
            b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
            img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")

            t0 = time.perf_counter()
            x = EVAL_TF(img).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
            infer_ms = (time.perf_counter() - t0) * 1000.0
            pred_id = int(probs.argmax())
            self._send_json({"pred_id": pred_id, "probs": [round(float(v), 4) for v in probs], "infer_ms": round(infer_ms, 2)})

    return ThreadingHTTPServer((host, port), DemoHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Browser Split-Screen Meme Mirror Demo (ResNet-50 V5).")
    parser.add_argument(
        "--weights",
        type=Path,
        default=RUNS_DIR / "solution1_cnn" / "exp1_resnet50_V5" / "best_cnn.pth",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    device = get_device()
    print(f"Loading trained model ({args.weights.name}) on {device_summary(device)}...", flush=True)
    model = load_resnet_checkpoint(args.weights, device)

    url = f"http://{args.host}:{args.port}"
    server = create_server(model, device, args.port, host=args.host)
    print(f"Live Meme Mirror Demo running at: {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(f"http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped cleanly.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
