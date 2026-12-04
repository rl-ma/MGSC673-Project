# Meme Mirror: Real-Time Facial Expression & Hand-Pose Matching

An individual project for the McGill Desautels MMA course **MGSC 673 (Introduction to AI & Deep Learning)**.

- **Live Web App (24/7, 100% In-Browser ONNX):** https://rl-ma-meme-mirror.hf.space
- **Hugging Face Space Page:** https://huggingface.co/spaces/rl-ma/meme-mirror
- **Master Submission Notebook:** [`MGSC673_Meme_Driven_IDE.ipynb`](MGSC673_Meme_Driven_IDE.ipynb) ([Open in Colab](https://colab.research.google.com/github/rl-ma/MGSC673-Project/blob/main/MGSC673_Meme_Driven_IDE.ipynb))

## Overview

When a user makes a recognizable facial expression and hand gesture in front of their laptop webcam, this real-time deep learning application classifies the pose and **displays the matching internet meme photo** side-by-side with the live webcam feed.

Rather than relying on brittle hand-coded rules alone, the project implements and benchmarks **two distinct MGSC 673 deep learning paradigms** on the same zero-leakage multi-session webcam pose dataset (`1,744` balanced frames across `8` classes):

1. **Solution 1 — End-to-End Image Transfer Learning (`ResNet-50` & `ResNet-18`, Models V2–V5):** Fine-tunes pretrained CNN backbones directly on `224×224` RGB webcam frames (mirroring MGSC 673's `Transfer_Learning2.ipynb`) with **Grad-CAM** visual explanations (Lecture 11 XAI) — achieving **`100.00%` unseen-session accuracy** and **`0.00%` Neutral False-Trigger Rate**.
2. **Solution 2 — Geometric Landmark Deep Learning (104-dim MediaPipe Face/Hand Landmarks → PyTorch `MLP` & Temporal `LSTM`):** Extracts scale- and background-invariant 3D facial expression blendshapes + hand-to-face geometry and classifies them with a PyTorch Feedforward NN (`96.83%` tuned accuracy in `0.28 MB`, Lectures 4–5) and a 2-layer temporal `LSTM` (Lecture 10).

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
# 1. Try the live interactive app immediately in your browser (zero install!)
open https://rl-ma-meme-mirror.hf.space

# 2. Or launch the local browser Cover Flow + webcam demo (Apple MPS / CUDA / CPU)
pip install -r requirements.txt
python src/demo_web_app.py

# 3. Record 3 fresh webcam sessions per pose (~2 minutes; zero-leakage splits)
python src/collect_poses_web.py

# 4. Run the full 5-experiment GPU ablation suite (19 runs on Colab L4/A100)
python colab_run_a100.py
```

## Inspiration

- [Instagram Reel](https://www.instagram.com/reel/Ddm5NJHvjQU/?rpxt=MTR3NWJjd2htemNpMw==)
- Open-source webcam-to-meme projects: `razancodes/emote-meme`, `kristelTech/make_me_a_meme`, `reinesana/MeowCV`
