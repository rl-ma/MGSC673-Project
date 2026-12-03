# Meme Mirror & Meme-Driven IDE: Real-Time Facial Expression & Hand-Pose Matching

An individual project for the McGill MMA course **MGSC 673 (Introduction to AI & Deep Learning)**.

## Overview

When a user makes a recognizable facial expression and hand gesture in front of their laptop webcam, this real-time deep learning application classifies the pose and **displays the matching internet meme photo** side-by-side with the live webcam feed (and can optionally trigger mapped IDE shortcuts via `PyAutoGUI`).

Rather than relying on brittle hand-coded rules alone, the project implements and benchmarks **two distinct MGSC 673 deep learning paradigms** on the same multi-session webcam pose dataset:

1. **Solution 1 — End-to-End Image Transfer Learning (`ResNet-50` & `YOLOv11s-cls`):** Fine-tunes pretrained CNN backbones directly on RGB webcam frames (mirroring MGSC 673's `Transfer_Learning2.ipynb` Models V2–V5) with **Grad-CAM** visual explanations (Lecture 11 XAI).
2. **Solution 2 — Geometric Landmark Deep Learning (MediaPipe Face/Hand Landmarks → PyTorch `MLP` & Temporal `LSTM`):** Extracts scale- and background-invariant 3D facial expression blendshapes + hand-to-face geometry and classifies them with a PyTorch Feedforward NN (Lectures 4–5) and a temporal `LSTM` over rolling frame windows (Lecture 10).

## Target Meme Classes (`Memes/`)

The classifier predicts **8 classes**: `neutral` (normal posture) plus the **7 meme poses** whose output photos are stored in [`Memes/`](Memes/):

| Class ID | File | Meme Displayed | Target Webcam Pose / Expression |
| :---: | :--- | :--- | :--- |
| `0` | *(none)* | **Neutral** | Normal coding posture / relaxed face |
| `1` | [`black-guy-pointing-at-head.png`](Memes/black-guy-pointing-at-head.png) | **Roll Safe** | Index finger pointing to temple + smirk |
| `2` | [`cat.webp`](Memes/cat.webp) | **Woman Yelling at a Cat** | Finger pointing forward/side + yelling open mouth |
| `3` | [`clarkson.jpg`](Memes/clarkson.jpg) | **Jeremy Clarkson** | Wide-open shocked/grimace mouth + squinting |
| `4` | [`eminem.jpeg`](Memes/eminem.jpeg) | **Eminem Throwing** | Hand reaching/throwing forward toward camera |
| `5` | [`red-angry-bird.webp`](Memes/red-angry-bird.webp) | **Angry Bird Ear** | Hand cupped behind ear (listening pose) |
| `6` | [`shock.webp`](Memes/shock.webp) | **Disintegrating Emoji** | Both hands raised up + screaming mouth + eyes closed |
| `7` | [`shocked-black-guy.jpg`](Memes/shocked-black-guy.jpg) | **Shocked Black Guy** | Both hands on sides/back of head + wide eyes + jaw dropped |

## Quick Start

```bash
# 1. Record 3 short webcam takes per pose (~2 minutes total; zero-leakage session splits!)
python src/collect_poses.py

# 2. Extract MediaPipe face blendshapes + hand-to-face landmark features
python src/landmark_features.py

# 3. Train & benchmark both solutions (or run full ablation suite on Google Colab A100)
python colab_run_a100.py

# 4. Launch live split-screen Meme Mirror (Webcam | Matched Meme Photo)
python src/meme_mirror_app.py --model landmarks_mlp
```

## Inspiration

- [Instagram Reel](https://www.instagram.com/reel/Ddm5NJHvjQU/?rpxt=MTR3NWJjd2htemNpMw==)
- Open-source webcam-to-meme projects: `razancodes/emote-meme`, `kristelTech/make_me_a_meme`, `reinesana/MeowCV`
