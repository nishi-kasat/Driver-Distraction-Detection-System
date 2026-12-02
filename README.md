# Explainable Multimodal Driver Distraction Detection

Explainable Multimodal Driver Distraction Detection via MobileViT Visual Embeddings, MediaPipe Geometric Features, and ResidualMLP Fusion.

## Technical Overview

This is a research project that detects distracted driving behaviour from in-cabin images by fusing two complementary signal types: deep visual embeddings from a lightweight vision transformer (**MobileViT-XXS**) and handcrafted geometric features (head pose, gaze, eye-aspect-ratio) extracted with **MediaPipe** face and hand landmarkers. The fused 332-dimensional representation is classified by a custom **ResidualMLP**, and predictions are explained post-hoc with **SHAP**. The work is organized as seven sequential Jupyter/Colab notebooks ("Milestones") that form an end-to-end pipeline from raw data to a deployable inference demo.

## Problem Statement

Distracted driving (texting, talking on the phone, reaching behind, grooming, etc.) is a major cause of road accidents. Vision-only classifiers trained on raw dashboard-camera images can be computationally heavy and offer little insight into *why* a prediction was made. This project targets a lightweight, multimodal architecture that is both accurate and explainable, combining appearance-based cues (what a MobileViT embedding sees) with interpretable geometric cues (head pose, gaze, eye openness) that are directly meaningful to a human reviewer.

## Proposed Solution

As actually implemented in the notebooks, the pipeline is:

1. **Data engineering** — subject-wise train/validation split of the State Farm Distracted Driver Detection dataset to prevent driver identity leakage.
2. **Visual backbone** — a `mobilevit_xxs` model (via `timm`) is fine-tuned end-to-end on the 10-class distraction labels, then its classification head is replaced with `nn.Identity()` so it can be reused as a frozen **320-dimensional embedding extractor**.
3. **Geometric feature extraction** — MediaPipe's `FaceLandmarker` and `HandLandmarker` (Tasks API) are run on every frame to compute a 12-dimensional handcrafted vector: face bounding box (`face_xmin`, `face_ymin`, `face_width`, `face_height`), head pose (`pitch`, `yaw`, `roll`), approximate gaze (`gaze_x`, `gaze_y`), and eye-aspect-ratio/openness (`ear_avg`, `eye_open_left`, `eye_open_right`).
4. **Fusion** — the 320D visual embedding and the 12D geometric vector (scaled with a `StandardScaler` fit only on training subjects) are concatenated into a single 332D vector per image.
5. **Classification** — a 4-layer **ResidualMLP** (linear → BatchNorm → ReLU → Dropout blocks with a residual skip connection) maps the 332D fused vector to the 10 distraction classes.
6. **Explainability** — `shap.DeepExplainer` is applied to the trained ResidualMLP to produce global and per-sample (waterfall/force) feature attributions, broken down by modality (visual vs. geometric).
7. **Deployment** — a notebook reconstructs the full inference pipeline (image → MobileViT → MediaPipe → scaler → fusion → ResidualMLP → SHAP) and exports Streamlit/Gradio app scaffolding.

Note on faithfulness to the title: the geometric-feature function in the deployment notebook (`07_deployment_and_real_time_inference.ipynb`) returns a **hardcoded placeholder vector** rather than calling MediaPipe live on the uploaded image, and the exported `app.py`/`gradio_app.py` scripts contain **hardcoded demo predictions** rather than calling the real inference function. The real MediaPipe extraction and real model inference exist and were used for training/evaluation (Milestones 3–6), but the Milestone 7 "real-time" demo scaffolding is illustrative/stubbed rather than a fully wired live application. This is called out explicitly under **Limitations** below.

## Key Features

- Subject-wise (driver-independent) data splitting at every stage to avoid identity leakage between train and validation sets.
- Transfer learning with a lightweight MobileViT-XXS backbone (sub-10M-parameter class of model) suited to edge/real-time use.
- Rich handcrafted geometric features (head pose, gaze approximation, eye-aspect-ratio) computed via MediaPipe's Face and Hand Landmarker models.
- Residual MLP fusion classifier with batch normalization, dropout, and class-balanced loss weighting.
- SHAP-based explainability with global importance, per-class importance, and per-sample waterfall/force plots, plus an explicit visual-vs-geometric modality attribution split.
- Exported artifacts at every milestone (weights, scalers, metrics, plots, JSON summaries) enabling reproducibility.

## Technology Stack

- **Deep learning**: PyTorch, `timm` (MobileViT-XXS), TorchVision transforms
- **Geometric features**: MediaPipe Tasks API (`FaceLandmarker`, `HandLandmarker`)
- **Classical ML / preprocessing**: scikit-learn (`GroupShuffleSplit`, `StandardScaler`, `LabelEncoder`, classification metrics, `PCA`, `t-SNE`)
- **Explainability**: SHAP (`DeepExplainer`)
- **Data handling**: pandas, NumPy, PyArrow (Parquet)
- **Visualization**: Matplotlib, Seaborn
- **Experiment tracking**: TensorBoard (`SummaryWriter`)
- **Deployment scaffolding**: Streamlit, Gradio, joblib
- **Environment**: Google Colab notebooks (Google Drive mounted for dataset/artifact storage)

## System Architecture

```mermaid
flowchart LR
    A[Driver Image] --> B[MobileViT-XXS Backbone<br/>frozen, head removed]
    A --> C[MediaPipe Face/Hand Landmarker]
    B --> D["320D Visual Embedding"]
    C --> E["12D Geometric Features<br/>pose, gaze, EAR"]
    E --> F[StandardScaler<br/>fit on train subjects]
    D --> G[Concatenate]
    F --> G
    G --> H["332D Fused Vector"]
    H --> I[ResidualMLP Classifier]
    I --> J["10-Class Prediction<br/>(c0 Safe Driving ... c9 Talking to Passenger)"]
    I --> K[SHAP DeepExplainer]
    K --> L["Global + Local Feature Attributions"]
```

## Project Structure

```
Driver-Distraction-Detection-System/
└── notebooks/
    ├── 01_dataset_preparation.ipynb                    # Milestone 1: data engineering & EDA
    ├── 02_mobilevit_training.ipynb                     # Milestone 2: MobileViT-XXS baseline training
    ├── 03_landmark_extraction.ipynb                     # Milestone 3: MediaPipe landmark/geometric extraction
    ├── 04_multimodal_feature_extraction_and_fusion.ipynb # Milestone 4: visual embedding extraction + fusion
    ├── 05_multimodal_classifier_training.ipynb          # Milestone 5: ResidualMLP classifier training
    ├── 06_explainable_ai_shap.ipynb                     # Milestone 6: SHAP explainability
    └── 07_deployment_and_real_time_inference.ipynb      # Milestone 7: deployment/inference pipeline demo
```

Each notebook was run on Google Colab and writes its artifacts (trained weights, CSV/JSON metrics, PNG plots, `.npy`/`.parquet` feature dumps) to local Colab paths and/or a mounted Google Drive folder; these generated artifacts are not currently checked into this repository, only the notebooks that produce them.

## Methodology

### Dataset

The [State Farm Distracted Driver Detection](https://www.kaggle.com/c/state-farm-distracted-driver-detection) dataset: dashboard-camera images of drivers labeled into 10 classes (`c0`–`c9`: safe driving, texting left/right, talking on phone left/right, operating the radio, drinking, reaching behind, hair & makeup, talking to passenger). The full set used contains **22,424 images across 26 unique drivers**.

### Data Preprocessing & Splitting

A **subject-wise `GroupShuffleSplit`** (driver ID as the grouping key, 80/20 split, `random_state=42`) is used throughout the pipeline so that no driver's images appear in both training and validation sets, preventing identity leakage. In the image-classification notebook this yielded 20 training drivers / 6 validation drivers (17,446 / 4,978 images); the fusion-classifier notebook used a slightly different sorted-subject 80/20 split (20 / 6 drivers, 17,778 / 4,646 samples). Image preprocessing resizes to 224×224 and normalizes with ImageNet mean/std; training augmentation includes random horizontal flip, rotation (±15°), color jitter, and random affine translation/scale.

### Feature Engineering

MediaPipe's `FaceLandmarker` and `HandLandmarker` are applied to every image to derive a 12D geometric vector: face bounding box, head pose (pitch/yaw/roll via a `solvePnP`-style estimation against a canonical 3D face model), approximate gaze direction, and eye-aspect-ratio/openness for both eyes. Across the full dataset, face detection succeeded on 37.13% of images and hand detection on 84.39% of images, leaving a substantial number of `NaN` geometric values (169,188 missing cells) that are zero-imputed before being fed to the classifier. Extraction throughput was measured at roughly 13.8 frames/second (~72.6 ms/image) on the Colab runtime used.

### Model Architecture

- **Visual backbone**: `mobilevit_xxs` (via `timm`), fine-tuned for 10-class classification, then repurposed as a frozen 320D feature extractor by replacing its head with `nn.Identity()`.
- **Fusion classifier (ResidualMLP)**: an input block (Linear(332→512) → BatchNorm → ReLU → Dropout 0.3), one residual block (two Linear(512→512) layers with BatchNorm/ReLU/Dropout and a skip connection), a transition block (Linear(512→256) → BatchNorm → ReLU → Dropout 0.3), and a final Linear(256→10) classification layer — **832,266 trainable parameters**.

### Training Methodology

- **MobileViT baseline**: AdamW optimizer (lr 1e-4, weight decay 1e-4), cosine annealing LR schedule, mixed-precision (AMP) training, up to 20 epochs with early stopping (patience 5), batch size 32.
- **ResidualMLP fusion classifier**: AdamW optimizer (lr 1e-3, weight decay 1e-4), `ReduceLROnPlateau` scheduler, mixed-precision training, gradient clipping (max-norm 1.0), class-balanced cross-entropy loss (`compute_class_weight`), batch size 128, up to 100 epochs with early-stopping on macro-F1.

## Installation

The notebooks were developed and run on Google Colab (with Google Drive mounted for dataset/weight storage) and install their own dependencies via `pip install` cells. To run locally, create an environment with:

```bash
pip install torch torchvision timm mediapipe opencv-python-headless \
            scikit-learn pandas numpy matplotlib seaborn pyarrow \
            shap streamlit gradio joblib tensorboard tqdm
```

There is currently no `requirements.txt` in this repository — the above is reconstructed from the imports actually used across the notebooks (Colab-only dependencies such as `google.colab.drive` will need to be replaced with local file paths).

## Usage

The notebooks are meant to be run in order, each consuming the artifacts produced by the previous one:

1. `01_dataset_preparation.ipynb` — download/extract the State Farm dataset and perform the subject-wise split and EDA.
2. `02_mobilevit_training.ipynb` — train the MobileViT-XXS baseline classifier and save `best_model.pth` / `latest_model.pth`.
3. `03_landmark_extraction.ipynb` — run MediaPipe over the dataset to produce `landmarks.csv` / `landmarks.parquet`.
4. `04_multimodal_feature_extraction_and_fusion.ipynb` — extract 320D MobileViT embeddings, fuse with the 12D geometric features into 332D vectors.
5. `05_multimodal_classifier_training.ipynb` — train the ResidualMLP fusion classifier (`best_classifier.pth`).
6. `06_explainable_ai_shap.ipynb` — generate SHAP global/local explanations and modality-attribution metrics.
7. `07_deployment_and_real_time_inference.ipynb` — reconstruct the inference pipeline end-to-end and export Streamlit/Gradio demo scaffolding plus a latency-benchmark report.

Each notebook auto-detects paths for Colab, a mounted Drive folder, or the local working directory, so they can be adapted to run outside Colab with minor path changes.

## Model Evaluation and Results

Real, notebook-reported metrics (not fabricated):

**MobileViT-XXS baseline (image-only, Milestone 2)** — evaluated on the 4,978-image held-out validation set (6 unseen drivers):

| Metric | Value |
|---|---|
| Accuracy | 0.84 |
| Macro avg precision / recall / F1 | 0.85 / 0.84 / 0.84 |
| Weighted avg precision / recall / F1 | 0.85 / 0.84 / 0.84 |

Per-class F1 ranged from 0.68 (`c9`, talking to passenger) to 0.97 (`c3`, texting-left), reflecting known visual confusability between some distraction classes.

**ResidualMLP multimodal fusion classifier (MobileViT + MediaPipe, Milestone 5)** — evaluated on a 4,646-sample held-out validation set (6 unseen drivers):

| Metric | Value |
|---|---|
| Best validation accuracy | 0.9522 |
| Macro F1 | 0.9534 |
| Macro precision / recall | 0.95 / 0.95 |
| Balanced accuracy | 0.9544 |

Per-class F1 ranged from 0.88 (`c9`) to 0.99 (`c2`, `c5`). Fusing the geometric features with the visual embedding improved accuracy from 84% to roughly 95% on this held-out split, and the classification report plus confusion matrix are regenerated and saved by the notebook.

The Milestone 7 deployment notebook also reports a latency benchmark (MobileViT extraction ~18.4 ms, MediaPipe extraction ~12.1 ms, ResidualMLP forward pass ~1.15 ms, SHAP explanation ~12.5 ms, end-to-end ~46.2 ms per image); these numbers are recorded in the notebook but could not be independently re-verified from this review since the underlying `extract_geometric_features` call in that same notebook is a hardcoded placeholder rather than a live MediaPipe call — treat the latency figures as indicative rather than fully validated.

## Explainability Techniques

**SHAP (`DeepExplainer`)** is applied to the trained ResidualMLP fusion classifier to produce:

- Global feature-importance bar plots and multi-class summary/beeswarm plots across the 332 fused dimensions (320 visual + 12 geometric).
- Per-sample local explanations via waterfall plots (correctly- and incorrectly-classified examples) and an interactive HTML force plot.
- An explicit **modality attribution** split quantifying how much of the total mean |SHAP value| is attributable to visual-embedding dimensions versus geometric features, plus the top global and top geometric features, exported to `xai_metrics.json` / `global_feature_importance.csv` / `classwise_importance.csv`.

## Limitations

- The State Farm dataset covers a limited set of staged distraction poses under relatively controlled camera/lighting conditions; generalization to real-world dashcam footage, varied vehicles, or night-time driving is unverified.
- MediaPipe face detection succeeded on only ~37% of the dataset's images (hand detection ~84%), leaving a large fraction of geometric features missing and zero-imputed — this limits how much the geometric branch can contribute for face-occluded or extreme-pose frames.
- The 320D MobileViT embedding and 12D geometric vector are fused by simple concatenation (no learned cross-modal attention), and the “real-time” deployment notebook's geometric-feature function and exported `app.py`/`gradio_app.py` scripts use hardcoded placeholder values/predictions rather than calling the live MediaPipe/model pipeline — the wiring for a fully live demo is not complete in this repository.
- No test set distinct from the validation set is used; reported metrics are single-split validation results (not cross-validated), and no repository artifacts (trained weights, scaler, generated plots/metrics files) are currently committed — only the notebooks that produce them.
- There is no formal paper associated with this repository; it should be described as a research project/methodology, not a published or peer-reviewed paper.

## Future Scope

- Commit reproducible pipeline artifacts (trained weights, scaler, requirements file, sample outputs) to the repository, or provide a script to regenerate them outside Colab.
- Replace the hardcoded placeholder geometric-feature function and demo prediction scripts in Milestone 7 with a fully live MediaPipe + model inference path, and package it as a runnable Streamlit/Gradio app.
- Explore learned fusion mechanisms (e.g., cross-attention or gating between visual and geometric branches) instead of simple concatenation.
- Expand evaluation to cross-validation across more driver folds and to external/real-world driving footage for robustness testing.
- Apply model compression/quantization to the MobileViT backbone and ResidualMLP for on-device or in-vehicle real-time deployment.
