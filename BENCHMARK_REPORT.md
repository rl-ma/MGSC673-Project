# Meme-Driven IDE — Research, Course-Outline Audit & 2-Solution Benchmark Report

**Course:** MGSC 673 — Introduction to AI & Deep Learning (McGill Desautels, Prof. Sameer Borwankar)  
**Hardware:** Apple M4 (10-core, `arm64`, PyTorch `2.15.0` MPS acceleration)  
**Dataset:** 7 meme templates in [`Memes/`](Memes/) expanded into a 574-image (`350` train / `84` val / `140` held-out hard test) synthetic webcam benchmark (`640×640` RGB)

---

## 1. Prior-Project Research & Inspiration

Before designing the two competing architectures, we surveyed open-source webcam card/meme detection projects and foundational synthetic-data papers to identify proven engineering patterns and common failure modes:

| Reference / Repository | Domain & Paradigm | Key Pattern Adopted into Meme-Driven IDE |
| :--- | :--- | :--- |
| **`geaxgx/playing-card-detection`** | Synthetic card dataset + YOLO webcam detector | Generating annotated training scenes programmatically from clean card templates pasted onto varied backgrounds with rotation, scale, perspective, and occlusion — eliminating manual annotation bottlenecks for custom cards. |
| **`Tabletop-Village/yolo-pose-training` & `TeogopK/Playing-Cards-Object-Detection`** | TCG/playing-card synthetic compositing + sim-to-real evaluation | Combining synthetic data randomization (glare, tilt, paper/bezel borders) with real-world domain-shift testing; documenting the synthetic-to-webcam domain gap and how mixing 15–20 real captures bridges it. |
| **`ricca200xx/Pokemon-Detection-Model-Comparison`** | Stylized card/character benchmark: **YOLOv11s vs. Faster R-CNN** | Direct head-to-head benchmarking of single-stage YOLOv11 vs. two-stage Faster R-CNN on real-time webcam tracking speed vs. bounding-box localization quality. |
| **`MIR39X/LazyHands` & `sayginsaman/hand-gesture-desktop-controller`** | Webcam CV $\to$ `PyAutoGUI` desktop/IDE shortcut triggers | **Temporal debouncing** (requiring $N$ consecutive high-confidence frames before firing), **per-action cooldown timers**, and `pyautogui.FAILSAFE = True` to prevent accidental hotkey spamming. |
| **`razancodes/emote-meme` & `kristelTech/make_me_a_meme`** | Real-time OpenCV webcam + meme overlay UX | Live HUD status overlay showing active detections, confidence scores, and trigger state alongside the webcam feed. |
| **Dwibedi et al. (ICCV 2017) — *Cut, Paste and Learn*** & **Ghiasi et al. (CVPR 2021) — *Simple Copy-Paste*** | Academic foundations for copy-paste synthesis | Soft mask edge-feathering + drop shadows so detectors do not overfit to harsh synthetic paste boundaries, plus hard-negative distractors so models learn meme content rather than generic rectangles. |
| **`THU-MIG/yoloe` & `AILab-CVC/YOLO-World`** *(future extension)* | Visual/text-prompted open-vocabulary YOLO | Noted as a zero-training future direction if users want to add new meme cards at runtime without re-training. |

---

## 2. MGSC 673 Course-Outline Alignment & `[OUT-OF-TEXTBOOK]` Audit

Every component was cross-checked against the course notes in `OBSD/MGSC673 Intro to AI & Deep Learning/` (Lectures 2–11, PyTorch/YOLO labs, and Assignments 1–3). All out-of-textbook additions are explicitly tagged with `# [OUT-OF-TEXTBOOK]` directly in the source code.

### Components Strictly Within the MGSC 673 Course Outline (`[IN-COURSE]`)

| Project Component | MGSC 673 Course Reference |
| :--- | :--- |
| **Single-Stage vs. Two-Stage Comparison (YOLOv11 vs. Faster R-CNN)** | **Lecture 9** (*Object Detection: R-CNN Family vs. YOLO* — exact speed vs. accuracy comparison table; YOLO single CNN pass + confidence + NMS vs. Faster R-CNN RPN + RoI Pooling + CNN). |
| **Ultralytics `YOLO` + OpenCV BGR$\to$RGB Frame Loop** | **Lab 5** (`YOLO_image.ipynb` & `YOLO_video.ipynb`: `from ultralytics import YOLO`, `cv2.VideoCapture`, frame-by-frame inference and overlay). |
| **Transfer Learning with ResNet-50 & Selective Layer Unfreezing** | **Lecture 8** & **Lab 4** (`Transfer_Learning.ipynb` & `Transfer_Learning2.ipynb` **Model V5**): freezing early generic edge/color layers (`conv1`, `bn1`, `layer1`, `layer2`) and unfreezing later domain-specific layers (`layer3`, `layer4` via `trainable_backbone_layers=2`) + replacing the classification head. |
| **PyTorch Training Loop, `Dataset`/`DataLoader`, `Adam`, Seeding, Loss Curves** | **Lectures 4–6** & **Labs 2–3** (`Feedforward_version4.ipynb`, `Fashion_MNIST.ipynb`): `seed_everything(42)`, `DataLoader(shuffle=True/False)`, `optimizer.zero_grad() -> loss.backward() -> optimizer.step()`, `optim.Adam` over `p.requires_grad`, `model.eval()` + `torch.no_grad()`, and train vs. validation loss plotting to diagnose overfitting. |
| **AI Safety, Privacy & Bias Guardrails** | **Lecture 11** (*AI Ethics, Safety & Governance*): safe `--dry-run` default (Human-in-the-Loop), `pyautogui.FAILSAFE = True`, diverse skin-tone simulation for finger occlusion, and local on-device webcam processing (no cloud upload). |

### Necessary Out-of-Textbook Extensions (`[OUT-OF-TEXTBOOK]`)

Because MGSC 673 labs focus on curated classification datasets (Fashion-MNIST, CIFAR-10, Oxford-IIIT Pet) and *inference-only* COCO YOLO demos, building a real custom meme-card detector requires 6 explicitly documented extensions:

1. **Synthetic Copy-Paste Webcam Dataset Generator ([`src/synthetic_dataset.py`](src/synthetic_dataset.py)):** Generates 574 self-annotated `640×640` scenes from the 7 templates in `Memes/` with printed-paper margins, smartphone bezels, diagonal screen glare, 3D perspective homographies, motion/Gaussian blur, thumb occlusion, hard-negative distractor cards, and 0-meme empty desk frames.
2. **Custom Supervised YOLO Fine-Tuning ([`src/solution1_yolo.py`](src/solution1_yolo.py)):** Calls Ultralytics `model.train(...)` with custom `data.yaml`, anchor-free CIoU + Distribution Focal Loss (DFL), `AdamW` + cosine LR decay, and online augmentations (`fliplr=0.0` deliberately disabled to preserve left-right meme layouts and text!).
3. **Faster R-CNN `FastRCNNPredictor` Head Swap & Multi-Task Loss ([`src/solution2_fasterrcnn.py`](src/solution2_fasterrcnn.py)):** Replaces the 91-class COCO box predictor with `7 memes + 1 background = 8` outputs; uses Feature Pyramid Network (FPN) + RoIAlign, custom `collate_fn` for variable-length box dicts, multi-task RPN+RoI loss, gradient clipping (`max_norm=5.0`), `CosineAnnealingLR`, and BatchNorm-frozen validation loss evaluation.
4. **COCO-Style Detection Evaluator & Latency Harness ([`src/benchmark.py`](src/benchmark.py)):** Implements exact 101-point interpolated `mAP@50` and `mAP@50:95` in pure NumPy, plus operating-point Precision/Recall/F1, Mean IoU, Empty-Frame False Positive Rate (FPR), and MPS-synchronized latency/FPS timing.
5. **Temporal Stability Debouncing & Cooldown ([`src/realtime_meme_ide.py`](src/realtime_meme_ide.py)):** Requires `hold_frames=5` consecutive high-confidence detections plus a `3.0s` per-class cooldown before dispatching a shortcut.
6. **OS Hotkey Automation (`PyAutoGUI`):** Translates debounced meme detections into IDE hotkeys (disabled by default via `--dry-run`).

---

## 3. The Two Competing Solutions

| Dimension | Solution 1 ([`src/solution1_yolo.py`](src/solution1_yolo.py)) | Solution 2 ([`src/solution2_fasterrcnn.py`](src/solution2_fasterrcnn.py)) |
| :--- | :--- | :--- |
| **Paradigm** | **Single-Stage** end-to-end detector | **Two-Stage** proposal-then-classify detector |
| **Model** | **YOLOv11n** (COCO pretrained $\to$ 7 classes) | **Faster R-CNN ResNet-50 FPN** (COCO pretrained $\to$ 7 classes + background) |
| **Transfer Learning Strategy** | Full fine-tuning with AdamW (`lr0=1e-3`, `cos_lr=True`, 25 epochs, `batch=16`) | **MGSC 673 Model V5** selective unfreezing (`trainable_backbone_layers=2`: `layer3` & `layer4` + FPN + RPN + RoI head unfrozen; Adam `lr=2e-4`, cosine schedule, 8 epochs, `batch=4`) |
| **Input Resolution** | `640 × 640` RGB | `640 × 640` RGB (`min_size=640, max_size=640` for apples-to-apples comparison) |
| **Parameters / Disk Size** | `2.61M` params / `5.25 MB` | `41.33M` params (`39.90M` trainable) / `158.17 MB` |

---

## 4. Benchmark Dataset & Experimental Results

### Synthetic Test Set Preview
The held-out hard test split (`140` images, `143` meme instances, distinct RNG seed `2026`) injects stronger 3D perspective tilt ($\pm 28^\circ$), harsher brightness/color shifts, motion blur, partial thumb occlusion, `23` multi-meme scenes, and `20` pure hard-negative desk frames containing non-meme distractor cards.

![Synthetic Webcam Test Set Samples](results/figures/dataset_samples.png)

### Training Convergence (MGSC 673 Lecture 5 Overfitting Check)
Both models converge smoothly without overfitting — validation losses track training losses closely across epochs (`YOLOv11n`: `12.08 -> 2.06` val loss over 25 epochs; `Faster R-CNN`: `0.1574 -> 0.0171` val loss over 8 epochs).

![Training vs. Validation Loss Curves](results/figures/training_curves.png)

### Head-to-Head Quantitative Benchmark (`140` Held-Out Hard Test Frames, Apple M4 MPS)

| Metric | Solution 1: **YOLOv11n** (Single-Stage) | Solution 2: **Faster R-CNN ResNet-50 FPN** (Two-Stage) | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **mAP@50** | `0.9905` | **`0.9975`** | Both near ceiling; Faster R-CNN +0.70 pp |
| **mAP@50:95** *(strict box fit)* | `0.8155` | **`0.8900`** | **Faster R-CNN +7.45 pp** tighter bounding boxes |
| **Mean IoU (True Positives)** | `0.9009` | **`0.9298`** | **Faster R-CNN +2.89 pp** localization overlap |
| **Precision (@ conf $\ge 0.50$)** | **`0.9929`** (`1` FP) | `0.9592` (`6` FPs) | **YOLOv11n +3.37 pp** fewer false triggers |
| **Recall (@ conf $\ge 0.50$)** | `0.9720` (`4` FNs) | **`0.9860`** (`2` FNs) | **Faster R-CNN +1.40 pp** fewer missed memes |
| **F1 Score (@ conf $\ge 0.50$)** | **`0.9823`** | `0.9724` | **YOLOv11n +0.99 pp** balanced operating point |
| **Empty-Frame FPR (`20` hard negatives)** | **`0.0%` (`0/20`)** | **`0.0%` (`0/20`)** | **Zero phantom triggers** on cluttered desk scenes |
| **Inference Latency (mean / p50 / p95)** | **`14.00 / 13.97 / 19.15 ms`** | `183.28 / 180.98 / 204.10 ms` | **YOLOv11n is 13.1× faster** |
| **Throughput (FPS)** | **`71.42 FPS`** | `5.46 FPS` | **YOLOv11n exceeds real-time webcam rate (30–60 FPS)** |
| **Checkpoint Size / Params** | **`5.25 MB` / `2.61M`** | `158.17 MB` / `41.33M` | **YOLOv11n is 30.1× smaller on disk** |
| **Training Wall-Clock Time (MPS)** | **`552.0s` (9.2 min, 25 ep)** | `1572.4s` (26.2 min, 8 ep) | **YOLOv11n trains 2.8× faster** |

![Benchmark Overview](results/figures/benchmark_overview.png)

### Per-Class AP@50 Across All 7 Templates in `Memes/`

| Meme Template (`Memes/`) | Solution 1: YOLOv11n | Solution 2: Faster R-CNN |
| :--- | :---: | :---: |
| **Roll Safe** (`black-guy-pointing-at-head.png`) | `0.9505` | **`1.0000`** |
| **Woman Yelling at a Cat** (`cat.webp`) | **`1.0000`** | `0.9890` |
| **Jeremy Clarkson** (`clarkson.jpg`) | **`1.0000`** | **`1.0000`** |
| **Eminem Throwing** (`eminem.jpeg`) | `0.9830` | **`1.0000`** |
| **Angry Bird Ear** (`red-angry-bird.webp`) | **`1.0000`** | **`1.0000`** |
| **Disintegrating Emoji** (`shock.webp`) | **`1.0000`** | **`1.0000`** |
| **Shocked Black Guy** (`shocked-black-guy.jpg`) | **`1.0000`** | `0.9937` |

![Per-Class AP@50](results/figures/per_class_ap.png)

### Qualitative Error & Side-by-Side Analysis

![Qualitative Side-by-Side Predictions](results/figures/qualitative_comparison.png)

- **Why Faster R-CNN wins `mAP@50:95` (`0.890` vs. `0.816`) & `Mean IoU` (`0.930` vs. `0.901`):** Its two-stage Region Proposal Network (RPN) + multi-scale FPN + RoIAlign regresses tighter boxes around tilted phone bezels and occluded corners.
- **Why YOLOv11n wins real-world IDE usability (`71.4 FPS`, `99.3%` Precision, `F1 = 0.982`):** For triggering an IDE command, *class accuracy + low false positives + real-time responsiveness* matter far more than squeezing IoU from `0.90` to `0.93`. Notice in Row 2 (`test_0001`), YOLOv11n correctly classifies both memes (`Woman Yelling at a Cat` and occluded `Disintegrating Emoji`), whereas Faster R-CNN draws slightly tighter boxes but misclassifies the tilted dark-bezel `Woman Yelling at a Cat` as `Shocked Black Guy (0.96)`. At `71.4 FPS`, YOLOv11n completes a 5-frame temporal stability check in **~70 ms**, whereas Faster R-CNN at `5.46 FPS` requires **~916 ms** (~1 second of lag!) and consumes 30× more storage.

**Recommendation:** Deploy **Solution 1 (`YOLOv11n`)** in the live Meme-Driven IDE application (`--model yolo`), and keep **Solution 2 (`Faster R-CNN ResNet-50 FPN`)** as the high-precision two-stage reference model demonstrating MGSC 673 Lectures 8–9.

---

## 5. Reproducibility & Next Steps for Real Webcam Deployment

```bash
# 1. Regenerate synthetic dataset (350 train / 84 val / 140 hard test)
.venv/bin/python src/synthetic_dataset.py --train 350 --val 84 --test 140

# 2. Train Solution 1 (Single-Stage YOLOv11n) & Solution 2 (Two-Stage Faster R-CNN)
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/solution1_yolo.py --epochs 25
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/solution2_fasterrcnn.py --epochs 8

# 3. Run head-to-head benchmark & regenerate figures
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/benchmark.py --conf 0.50

# 4. Launch real-time webcam Meme-Driven IDE (safe dry-run by default; add --execute for live hotkeys)
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python src/realtime_meme_ide.py --model yolo
```

**Bridging the Synthetic-to-Real Webcam Gap (for final MGSC 673 submission):**
- Capture **15–20 real laptop-webcam photos** holding printed cards or smartphone screens across your actual desk lighting (as proposed in [`README.md`](README.md)), label them in YOLO format (e.g., via Roboflow/CVAT), and either:
  1. **Use them as a Real-World Test Set** to measure the exact sim-to-real drop of models trained purely on synthetic scenes, or
  2. **Mix ~10 real frames into `train` + keep ~10 real frames in `test`** (following Dwibedi et al. 2017 & `TeogopK/Playing-Cards-Object-Detection`), which typically closes nearly the entire domain gap!
