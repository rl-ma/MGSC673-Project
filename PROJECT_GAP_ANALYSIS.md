# MGSC 673 Individual Project — Rubric Gap Analysis & Action Plan

**Audited Against:**
- Official Rubric: `MGSC673/Individual Project.pdf` (**25% of final grade**, due **December 4, 2026**)
- Approved Proposal: `MGSC673/MGSC673-IP Proposal copy.pdf` (*Meme-Driven IDE: Gamifying Developer Workflows via Real-Time Custom Object Detection*)
- Current Repository State: `MGSC673-Project/` (`README.md`, `src/*.py`, `BENCHMARK_REPORT.md`, `results/`)

---

## 1. Executive Scorecard (Current Readiness vs. Grading Rubric)

| Rubric Component | Weight | Current Status | Readiness | Top Remaining Gap |
| :--- | :---: | :--- | :---: | :--- |
| **1. Problem, Data & Project Setup** | **10%** | Strong foundation (`Memes/`, 574-image synthetic dataset, clean splits) | **65%** | Missing real laptop-webcam photos (promised in proposal) & formal Data EDA plots/problematic-data write-up. |
| **2. Model Implementation & Training** | **20%** | Strong (2 distinct models trained & saved: `YOLOv11n` + `Faster R-CNN ResNet-50 FPN`) | **85%** | Missing visual **architecture diagrams** (*"diagram is preferred"* in rubric) and hyperparameter-rationale table inside the notebook/report. |
| **3. Effort, Experimentation & Iteration** | **25%** | Partial (1 strong 2-architecture benchmark completed) | **55%** | **Highest-weighted rubric section!** Missing the **data augmentation ablation** explicitly promised in the proposal, a **from-scratch vs. transfer learning** ablation, a **confidence-threshold sweep**, and a written troubleshooting/iteration log. |
| **4. Model Evaluation & Interpretation** | **15%** | Strong (`mAP@50`, `mAP@50:95`, P/R/F1, Mean IoU, FPR, FPS, loss curves, 4-frame visual check) | **80%** | Missing **Confusion Matrix** (explicitly listed in rubric), **PR curves**, and a dedicated **Failure-Case Error Analysis** inspecting all false positives/negatives. |
| **5. Using the Trained Model** | **10%** | Drafted (`src/realtime_meme_ide.py` + debounce unit test) | **50%** | No **recorded webcam demo video / offline video inference output** runnable inside the `.ipynb` notebook, and no **condition-sliced analysis** (paper vs. phone, occluded vs. clean, synthetic vs. real webcam). |
| **6. Code Quality & Reproducibility** | **10%** | Clean `.py` modules, `requirements.txt`, seeds fixed | **45%** | **No single `.ipynb` Jupyter Notebook yet** (mandatory deliverable!), and JSON logs store machine-specific absolute paths. |
| **7. Report, Limitations & Ethical Considerations** | **10%** | Technical draft exists (`BENCHMARK_REPORT.md`) | **45%** | Missing formatted **4–6 page report** (`PDF`/`DOCX`) with dedicated **Limitations** and **Ethical Considerations** sections. |
| **Total** | **100%** | Strong technical core; packaging & targeted experiments needed | **~62%** | **See Priority Roadmap below to reach 95%+ readiness.** |

---

## 2. Detailed Gap Breakdown (Requirement vs. Current State)

### A. Required Deliverables (Pages 7–9 of `Individual Project.pdf`)

1. **Single Self-Contained `.ipynb` Notebook — `[MISSING — CRITICAL]`**
   - **Rubric requirement:** Submit **one `.ipynb` notebook** containing data loading/prep, EDA, model setup, training/fine-tuning, evaluation, experiments, downstream model usage, visualizations, and commentary. Must be **restarted, run top-to-bottom cleanly, and saved with all outputs visible**. (*"A notebook containing substantial code that cannot be executed or reproduced will lose significant marks."*)
   - **Current gap:** All code currently lives in standalone Python scripts under `src/`. No `.ipynb` notebook exists in `MGSC673-Project/`.

2. **Dataset Submission / Access — `[PARTIALLY MISSING]`**
   - **Rubric requirement:** Provide either the dataset used or a working link + clear instructions for reproducing it; explain how processed data was created; do not distribute data without permission.
   - **Proposal commitment:** *"Images captured via my personal laptop webcam featuring 5 to 10 popular meme templates... printed on paper or displayed on a smartphone... Approximate size: 15 to 20 annotated images."*
   - **Current gap:** We have the 7 templates in `Memes/` and the reproducible `src/synthetic_dataset.py` generator, but **zero real laptop-webcam photos** have been collected or tested yet.

3. **Concise 4–6 Page Project Report — `[MISSING — CRITICAL]`**
   - **Rubric requirement:** 4–6 pages (excluding optional references/appendices) covering all **7 required sections**:
     1. *Problem and motivation*
     2. *Data*
     3. *Approach* (architecture diagram preferred + full training decisions)
     4. *Experiments and results* (including what worked **and what did not work**)
     5. *Using the model*
     6. *Limitations*
     7. *Ethical considerations*
   - **Current gap:** `BENCHMARK_REPORT.md` covers #1, #3 (text only), and part of #4, but lacks architecture diagrams, EDA details, failure/negative experiments, a live demo walkthrough (#5), **Limitations (#6)**, and **Ethical Considerations (#7)**, and is not formatted as a 4–6 page submission document.

---

### B. Technical & Rubric-Specific Gaps (Steps 1–5)

| Step | What Is Missing | Why It Matters for Grading |
| :--- | :--- | :--- |
| **Step 1: Data & EDA** | • Visual gallery of raw `Memes/` templates + metadata table (formats, resolutions, alpha channels).<br>• Documentation of **problematic data** discovered & fixed (`cat.webp` ~250px white letterbox bars; `shock.webp` RGBA transparency).<br>• Class distribution & bounding-box size/aspect-ratio EDA plots.<br>• **Real laptop-webcam photos** (20–30 frames) to test synthetic-to-real transfer. | Rubric Page 3 explicitly asks to *"examine examples, check class distributions, identify missing or problematic data, and explain preprocessing rationales."* Also reconciles the synthetic pipeline with your approved proposal! |
| **Step 2: Model Design** | • **Architecture diagrams** for YOLOv11n and Faster R-CNN ResNet-50 FPN (explicitly highlighting frozen vs. unfrozen ResNet-50 stages).<br>• Explicit hyperparameter justification table (optimizer, LR, batch size, epochs, `fliplr=0.0`, `min_size=640`). | Rubric Page 4 explicitly states: *"model/architecture (diagram is preferred)"* and *"You should be able to explain the important choices you made."* |
| **Step 3: Evaluation** | • **Confusion Matrix** (`8×8`: 7 meme classes + background) for both models.<br>• **Precision–Recall (PR) curves**.<br>• **Dedicated Error / Failure-Case Gallery** displaying all false positives & false negatives (`1` FP + `4` FNs for YOLO; `6` FPs + `2` FNs for Faster R-CNN) with root-cause commentary. | Rubric Page 5 explicitly lists *"confusion matrix"* and *"examples of correct and incorrect predictions or detections"* and warns: *"Discuss what the results mean rather than simply displaying them."* |
| **Step 4: Experimentation (25%!)** | • **Experiment B — Data Augmentation Ablation** (*explicitly promised in your proposal!*): `YOLOv11n` trained on **unaugmented** pasted templates (no blur/brightness/rotation/tilt/glare) vs. **full webcam augmentations**, tested on the hard test set + real webcam photos.<br>• **Experiment C — Transfer Learning vs. Training from Scratch**: `YOLOv11n` with random init (`yolo11n.yaml`) vs. COCO pretrained (`yolo11n.pt`) for 25 epochs (directly echoes MGSC 673 Assignment 3 & your proposal's claim that training from scratch overfits!).<br>• **Experiment D — Confidence Threshold Sweep**: `conf ∈ {0.25, 0.40, 0.50, 0.65, 0.80}` measuring Precision, Recall, F1, and Empty-Frame FPR.<br>• **Troubleshooting & Iteration Narrative**: Document real bugs/fixes (disabling horizontal flip `fliplr=0.0`, `cat.webp` letterbox crop, `shock.webp` alpha compositing, MPS fallback for Faster R-CNN, and fixing the `TemporalActionTrigger` cooldown-streak bug). | **25% of the entire grade** evaluates *"sustained effort; meaningful experiments; troubleshooting; comparison of alternatives; responding to results."* Right now we only have Experiment A (YOLO vs. Faster R-CNN). Adding B, C, and D directly proves every claim in your proposal! |
| **Step 5: Using the Model** | • **Headless-runnable video demo** inside the `.ipynb`: record a 10–15s laptop-webcam clip holding 3–4 meme cards/phone screens (`demo/webcam_demo.mp4`), run the trained `YOLOv11n` + `TemporalActionTrigger` over every frame (just like `YOLO_video.ipynb`), output an annotated MP4 + timeline log of triggered IDE commands, and display keyframes in the notebook.<br>• **Condition-Sliced Performance Analysis**: break down accuracy by *Printed Paper vs. Phone Screen*, *Occluded vs. Unoccluded*, *Single vs. Multi-Meme*, and *Synthetic vs. Real Webcam*. | A grader cannot run live `cv2.VideoCapture(0)` with your physical cards. An offline recorded clip + annotated output + condition analysis proves the end-to-end Meme-Driven IDE actually works in practice! |
| **Reproducibility & Cleanup** | • Replace absolute `/Users/r/Documents/...` paths in `results/*.json` with relative paths.<br>• Add a `RUN_TRAINING = False` (or cached-weights) option in the `.ipynb` with clear runtime notes (Page 8 explicitly endorses saving trained weights when training takes substantial time), while still executing dataset inspection, evaluation, ablations/plots, and demo video inference live on Run All. | Ensures the notebook executes cleanly end-to-end on the TA/professor's machine without breaking on hardcoded local paths or 35-minute retraining waits. |

---

## 3. Recommended Action Plan (Prioritized by Grading ROI)

### Priority 0 — Must-Have Deliverables (Do First)

1. **Collect 20–30 Real Laptop-Webcam Photos + 1 Short Demo Video (~15 minutes total)**
   - Display each of the 7 memes from `Memes/` on your phone (or printed paper) in front of your laptop webcam:
     - **3–4 photos per meme** across varied angles, distances, and room lighting (`~21–28` positive frames) + **4–5 empty desk frames** (holding non-meme objects/phone home screen) = **~25–33 real frames**.
     - Annotate bounding boxes in YOLO format (quickest: free Roboflow project or a lightweight local OpenCV box-drawing script we can add in `src/annotate_real.py`).
     - Record **1 short 10–15 second clip** (`demo/webcam_demo.mp4`) cycling through 3–4 memes at your desk.
   - **Why this is huge:** Fulfills your approved proposal literally, lets you measure the **exact synthetic-to-real domain gap**, and provides an authentic, grader-reproducible Step 5 video demonstration!

2. **Build the Master Deliverable Notebook: `MGSC673_Meme_Driven_IDE.ipynb`**
   - Structure with crisp Markdown sections matching `Individual Project.pdf`:
     1. *Title, Problem Statement & Environment Setup* (package versions, seed=42, device info, relative paths)
     2. *Step 1: Data Understanding, Problematic Data Fixes & Synthetic + Real Dataset Preparation* (template gallery, `cat.webp`/`shock.webp` preprocessing proof, class/box EDA plots, sample grid)
     3. *Step 2: Model Architectures & Training Configuration* (architecture diagrams, hyperparameter table, `[IN-COURSE]` vs. `[OUT-OF-TEXTBOOK]` notes, training cells with documented runtime + `LOAD_SAVED_WEIGHTS = True` toggle)
     4. *Step 3: Evaluation & Error Analysis* (loss curves, mAP/IoU/F1/FPR/FPS comparison, confusion matrices, PR curves, failure-case gallery)
     5. *Step 4: Systematic Experiments & Ablations* (Exp A: YOLOv11n vs. Faster R-CNN; Exp B: Augmentation Ablation; Exp C: Transfer Learning vs. From-Scratch; Exp D: Confidence Threshold Sweep; Exp E: Synthetic-Only vs. Real-Webcam Generalization + Troubleshooting Log)
     6. *Step 5: Using the Trained Model — Meme-Driven IDE Demo* (offline video inference over `demo/webcam_demo.mp4` with `TemporalActionTrigger` timeline + condition-sliced accuracy breakdown + live webcam CLI instructions)
     7. *Limitations & Ethical Considerations*
   - Run **Kernel → Restart & Run All** and verify every single cell executes cleanly with outputs visible.

3. **Write & Export the 4–6 Page Final Report (`MGSC673_Final_Report.pdf`)**
   - Page budget recommendation (~5.5 pages, crisp tables & figures):
     - **Page 1:** Title, Problem & Motivation (0.5p) + Data Overview, Problematic Data Fixes & Synthetic+Real Pipeline (0.5p)
     - **Page 2:** Approach — Architecture Diagrams for YOLOv11n & Faster R-CNN ResNet-50 FPN + Transfer Learning & Training Choices Table (1.0p)
     - **Pages 3–4:** Experiments & Results — Loss Curves, Exp A–E Tables/Plots, Confusion Matrix, Failure-Case Analysis, and Troubleshooting Takeaways (1.8p)
     - **Page 4–5:** Using the Model — Meme-Driven IDE Demo Pipeline, Debounce/Cooldown Timeline, Condition-Sliced Analysis (0.8p)
     - **Page 5–6:** Limitations (0.5p) + Ethical Considerations tailored to webcam OS-automation (0.6p)

---

### Priority 1 — High-ROI Experiments to Maximize the 25% Iteration Bucket

Run these **3 fast, high-impact experiments** (~12–15 minutes total on Apple M4 MPS) and add them to both the notebook and report:

| Experiment | What to Run | Runtime (M4 MPS) | Expected Insight / Rubric Value |
| :--- | :--- | :---: | :--- |
| **Exp B: Data Augmentation Ablation** *(promised in proposal!)* | Generate an unaugmented `train_no_aug` split (no tilt/blur/glare/jitter/occlusion) and train `YOLOv11n` with `mosaic=0, hsv_*=0, degrees=0`. Evaluate on the **hard test set** + **real webcam frames**. | ~6–8 min | Empirically quantifies the drop in `mAP@50:95` and recall without webcam-realistic augmentation — directly fulfilling your proposal! |
| **Exp C: Transfer Learning vs. From-Scratch** | Train `YOLOv11n` from random weights (`YOLO("yolo11n.yaml")`) for 25 epochs on the exact same `train` split vs. pretrained `yolo11n.pt`. | ~8–9 min | Directly validates your proposal's hypothesis (*"training from scratch on a small custom dataset leads to overfitting/poor convergence"*) and mirrors MGSC 673 `Transfer_Learning2.ipynb` Model V4 vs. V3/V5! |
| **Exp D: Confidence Threshold & Condition Sweep** | Pure evaluation sweep (no retraining!) over `conf ∈ [0.1, 0.9]` + breakdown by *Paper vs. Phone*, *Occluded vs. Clean*, *Single vs. Multi-Meme*, plus **8×8 Confusion Matrices**, **PR Curves**, and **Failure-Case Gallery**. | < 30 sec | Zero training cost, huge evaluation depth for both Step 3 (15%) and Step 4 (25%)! |

*(Optional Bonus — Exp E if real webcam photos show a noticeable domain gap: fine-tune `YOLOv11n` with 10 real webcam photos mixed into the synthetic training set and evaluate on the remaining 15 real webcam photos to show how tiny real data closes the sim-to-real gap!)*

---

### Priority 2 — Content to Add for Limitations & Ethical Considerations (10% Bucket)

Include these application-specific points (aligned with MGSC 673 Lecture 11):

- **Limitations:**
  1. *Synthetic-to-Real Domain Gap:* Procedural backgrounds, specular screen reflections, and real human hands/clutter differ from synthetic composites unless mixed with real webcam frames.
  2. *Closed-Set Vocabulary:* Adding an 8th meme currently requires regenerating data and retraining (mitigatable in future work via visual-prompted open-vocabulary detectors like `YOLOE`).
  3. *Axis-Aligned vs. Oriented Boxes:* Heavily rotated cards (`>30°`) include background corners inside axis-aligned boxes (mitigatable with YOLO-OBB).
  4. *Environmental & OS Dependencies:* Extreme backlight/motion blur degrades confidence; `PyAutoGUI` requires OS Accessibility permissions on macOS and targets whichever window currently has focus.
- **Ethical Considerations:**
  1. *Webcam Privacy & Consent:* Continuous webcam capture in home/shared office spaces carries privacy risks (bystanders, screens, sensitive documents). Mitigation: **100% local on-device inference**, zero frame recording or cloud transmission, and an explicit visual camera-active HUD.
  2. *Consequences of Incorrect Predictions (AI Safety):* A false positive triggering an OS hotkey could disrupt work or cause data loss (e.g., closing tabs, running unintended terminal commands). Mitigation: `--dry-run` safe default, high confidence threshold (`0.65`), `5`-frame consecutive stability voting, `3.0s` cooldown, `pyautogui.FAILSAFE = True`, and restricting mappings to **reversible, non-destructive IDE shortcuts**.
  3. *Training Data Representation & Bias:* Real-world hand occlusion introduces potential skin-tone bias (mitigated during synthesis by sampling diverse skin tones, though real multi-user testing is still needed), and camera/lighting hardware disparities can create uneven usability across environments.
  4. *Copyright & Persona Rights:* Popular internet memes depict real people and copyrighted media (*Top Gear*, *GQ*, *RHOBH*); acceptable for personal/educational local evaluation, but a public commercial release would require licensed or original icon cards.

---

## 4. Official Final Submission Checklist (Pages 11–12 of `Individual Project.pdf`)

- [x] My approved project topic is the project I completed *(note: explain clearly in Data section how synthetic compositing supplements the 7 templates + 15–20 real webcam photos)*.
- [ ] I provided the dataset or a working link/instructions for obtaining it *(add real webcam photos + relative-path reproduction instructions)*.
- [ ] My notebook clearly explains the workflow *(create `MGSC673_Meme_Driven_IDE.ipynb`)*.
- [x] I trained or meaningfully fine-tuned a deep learning model *(2 models trained: YOLOv11n & Faster R-CNN ResNet-50 FPN)*.
- [ ] I evaluated the model appropriately *(add Confusion Matrix, PR curves, Failure-Case Gallery, and Real-Webcam test results)*.
- [ ] I conducted meaningful experiments rather than training the model only once *(2-model benchmark done; add Augmentation Ablation, From-Scratch vs. Transfer Learning, and Confidence Sweep)*.
- [ ] I used the trained model for an additional analysis, application, or demonstration *(run `realtime_meme_ide` pipeline on a recorded webcam video inside the `.ipynb` + condition-sliced analysis)*.
- [ ] I restarted and ran my notebook from beginning to end.
- [ ] My notebook outputs are saved and visible.
- [ ] My report discusses results, limitations, and ethical considerations *(export polished 4–6 page PDF report)*.
- [x] All submitted work is my individual work.
