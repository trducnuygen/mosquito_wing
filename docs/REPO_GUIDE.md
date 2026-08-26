# Mosquito Wing Species Classification — Repo Guide

> **Purpose**: Fine-grained classification of mosquito wing images across ~100+ species under the family Culicidae. Supports both closed-set (standard classification) and open-set recognition (rejection of unknown species via OpenMax + Weibull EVT).
>
> **Stack**: PyTorch Lightning · Albumentations · timm · HuggingFace Transformers · libMR (Weibull) · rembg (background removal)
>
> **Origins**: Johns Hopkins University project, created prior to 5/28/2020.

---

## Table of Contents

1. [Repository Layout](#1-repository-layout)
2. [Pipeline Overview](#2-pipeline-overview)
3. [Configuration](#3-configuration)
4. [Data](#4-data)
5. [Models](#5-models)
6. [Open-Set Recognition (OpenMax)](#6-open-set-recognition-openmax)
7. [Training](#7-training)
8. [Inference Pipeline](#8-inference-pipeline)
9. [Evaluation Pipeline](#9-evaluation-pipeline)
10. [Script Reference](#10-script-reference)
11. [Results](#11-results)
12. [Dependencies & Environment](#12-dependencies--environment)

---

## 1. Repository Layout

```
mosquito_wing-main/
├── configs/
│   └── wing_config.py             # Central EasyDict config (model, hyperparams, data paths)
│
├── src/
│   ├── model/                     # PyTorch Lightning model modules
│   │   ├── xception.py            # Custom Xception architecture (baseline)
│   │   ├── xception_pl.py         # Xception LightningModule (active)
│   │   ├── xception_pl_old.py     # Legacy Xception LightningModule
│   │   ├── xception_3ch.py        # 3-channel Xception variant
│   │   ├── swin_b_pl.py           # Swin-B LightningModule (timm)
│   │   ├── dinov2_pl.py           # DINOv2 LightningModule (HuggingFace)
│   │   └── hca_clip.py            # CLIP-based classifier (ViT-L-14, open_clip)
│   │
│   ├── openmax/                   # Open-set recognition (OpenMax + Weibull EVT)
│   │   ├── openmax.py             # OpenMaxClassifier, OpenMaxModel, recalibrate_scores
│   │   ├── evt_fitting.py         # Weibull tail-fitting (libmr wrapper)
│   │   └── openmax_utils.py       # Distance metrics, ROC/PR, label helpers
│   │
│   └── utils/                     # Data loading, augmentation, losses, plotting
│       ├── dataloader.py          # MosDataset, MosquitoCSVSet, get_data_loaders
│       ├── data_prep.py           # DINOv2/EfficientNet pipeline (CLAHE)
│       ├── data_prep_efficientNet.py
│       ├── preprocessing.py       # Albumentations transforms (Presize, etc.)
│       ├── imaging.py             # BG removal, CLAHE, pad-and-resize
│       ├── losses.py              # MosLoss (composite), FocalLoss
│       ├── misc.py                # Label helpers, save_pred, cosine_annealing_lr
│       ├── plot_cm.py             # Confusion matrix plotting
│       └── ranger.py              # Ranger optimizer (RAdam + LookAhead)
│
├── mosquito/wing/Culicidae/       # Raw wing images (PNG, transparent BG)
│   ├── aedes/         (20+ spp)
│   ├── anopheles/     (18+ spp)
│   ├── armigeres/     (4 spp)
│   ├── coquillettidia/ (4 spp)
│   ├── culex/         (16+ spp)
│   ├── culiseta/      (3 spp)
│   ├── mansonia/      (2 spp)
│   ├── toxorhynchites/ (1 sp)
│   └── uranotaenia/   (1 sp)
│
├── checkpoints/                   # 5-fold CV checkpoints per architecture
│   ├── dinov2_no-frozen_CLS-GAP_wing_fold{0-4}/
│   ├── efficient/                  (EfficientNet, .pth state dicts)
│   ├── swin_b_wing_fold{0-4}/
│   └── xception_wing_fold{0-4}/
│
├── weibull_models/                # Cached Weibull models (.pkl)
│
├── results/                       # All inference & evaluation outputs
│   ├── dinov2/fold{0-4}/
│   ├── xception/fold{0-4}/
│   ├── swin_b/fold{0-4}/
│   ├── efficient/fold{0-4}/
│   ├── figure/                    # Confusion matrix figures
│   ├── openset_eval.csv
│   ├── openset_mc_eval.csv
│   ├── eval_summary.csv
│   └── ...
│
├── libMR/                         # Vendored libMR C++/Cython (Weibull EVT)
│
├── wings_AllFolds.csv             # Master dataset CSV (9.1 MB)
├── bg_rmv.py                      # Batch background removal (rembg, TIFF→PNG)
│
├── *.ipynb                        # Experiment notebooks:
│   ├── xception_wing.ipynb        # Xception training/eval
│   ├── swin_wing.ipynb            # Swin-B training/eval
│   ├── dino_wing.ipynb            # DINOv2 training/eval
│   ├── efficientNet_wing.ipynb    # EfficientNet training/eval
│   ├── tune_openmax.ipynb         # OpenMax threshold tuning & evaluation
│   └── Visualization_Xception.ipynb  # Grad-CAM / feature visualization
│
├── predict_all.py                 # Closed-set inference for all models/folds
├── openmax_score_all.py           # OpenMax scoring for all models/folds
├── tune_openmax_threshold.py      # Threshold tuning (tune set)
├── eval_openset.py                # Open-set evaluation (4 modes)
├── eval_openset_hardcoded.py      # Hardcoded threshold eval
├── eval_openset_oracle.py         # Oracle (upper-bound) eval
├── eval_openset_mc.py             # Multi-class open-set eval
├── eval_openset_mc_norm.py        # Row-normalised CM eval
├── eval_summary.py                # Summary of all 3 regimes
├── plot_openset_cm.py             # Confusion matrix figures
├── changelog.txt                  # Per-run experiment log
├── project_structure.md           # Auto-generated project structure doc
├── SESSION_NOTES.md               # Working notes from pi session
└── REPO_GUIDE.md                  # This file
```

---

## 2. Pipeline Overview

The project implements a complete **open-set species classification** pipeline:

```
Raw TIFF images
    │
    ▼
bg_rmv.py  ────────────────────  Background removal (rembg) → PNG with alpha
    │
    ▼
Preprocessing  ─────────────────  Pad-to-square, CLAHE, resize, normalization
    │
    ▼
Closed-set Training  ───────────  DINOv2 / Swin-B / Xception / EfficientNet
    │                             5-fold CV, PyTorch Lightning
    ▼
predict_all.py  ────────────────  Closed-set inference on all splits
    │                             (saves predictions.csv per fold)
    ▼
openmax_score_all.py  ──────────  Fit Weibull models on train split, then
    │                             compute OpenMax scores on all splits
    │                             (saves openmax_scores.csv per fold)
    ▼
tune_openmax_threshold.py  ─────  Find best threshold on tune split
eval_openset.py  ───────────────  4-mode evaluation (rank, hardcoded, tune, oracle)
eval_openset_mc.py  ────────────  Multi-class CM metrics per model
eval_openset_mc_norm.py  ───────  Row-normalised CM metrics
openset_per_genus.py  ──────────  Per-genus unknown detection breakdown
eval_summary.py  ───────────────  Unified summary table
plot_openset_cm.py  ────────────  Confusion matrix figures
```

### Three Evaluation Regimes

| Regime | Task | Metric | Source |
|--------|------|--------|--------|
| **Closed-set** | K-class classification (known species only) | Accuracy, Macro F1 | `predictions.csv` |
| **Novelty detection** | Binary known/unknown rejection | AUROC, AUPR, F1 (unknown) | `openmax_scores.csv` + threshold |
| **Open-set** | (K+1)-class recognition (known + unknown) | Accuracy, Macro F1 | `openmax_scores.csv` + threshold |

---

## 3. Configuration

**File**: `configs/wing_config.py`

Central `EasyDict` config used by all models and data loaders. Key fields:

| Field | Description | Typical Values |
|-------|-------------|----------------|
| `config.fold` | Active CV fold | 0–4 |
| `config.model_name` | Architecture | `"xception"`, `"swin_b"`, `"dinov2"`, `"clip"` |
| `config.data_path` | Path prefix for image paths in CSV | `".\\wing\\"` |
| `config.imsize` | Input resolution | 299 (Xception), 224 (others) |
| `config.batch_size` | Batch size | 32 |
| `config.epochs` | Training epochs | 60 (Xception), 100 (Swin/DINOv2) |
| `config.lr` | Learning rate | 1e-3 (Xception), 5e-4 (Swin), 1e-5/1e-3 (DINOv2 backbone/head) |
| `config.weight_decay` | Weight decay | 5e-4 (Xception), 0.05 (Swin/DINOv2) |
| `config.loss_dict` | Loss configuration | `{"FocalLoss": {"weight": 1.0, "mag_scale": 1.0, "gamma": 0}}` |
| `config.mixup` | Mixup alpha | 0.4 |
| `config.blend_params` | CutMix/patch blending | Various |
| `config.sched_type` | LR schedule | `"one_cycle"` (Xception), `"cosine"` (Swin/DINOv2) |

---

## 4. Data

### Image Data

- **Location**: `mosquito/wing/Culicidae/<genus>/<species>/`
- **Format**: PNG with transparent background (alpha channel) after `rembg` processing
- **Number of species**: ~100+ across 9 genera
- **Processing**: Raw TIFF → `rembg` background removal → auto-rotation via major axis → PNG
- **Script**: `bg_rmv.py` walks `data/Culicidae_orig/`, processes all `.tiff`/`.tif` → outputs to `data/Culicidae/`

### Dataset CSV

**File**: `wings_AllFolds.csv` (9.1 MB)

Key columns:
| Column | Description |
|--------|-------------|
| `Id` | Relative image path (prefixed by `config.data_path`) |
| `Split` | `Train` / `Valid` / `Test` / `ExtendedTest` / `tune` / `unknown_tune` / `unknown_test` |
| `Species` | Integer class label |
| `Species_Name` | String species name (`genus_species`) |
| `Genus` | Integer genus label (optional multi-task target) |
| `Fold` | Fold assignment (0–4) for 5-fold CV |

#### Dataset Composition

- **Known test**: 6,932 samples across **23 species** and 5 genera
- **Unknown test**: 1,004 samples — all labeled `Species_Name='unknown'` in CSV. Genus extracted from Id path. Distribution across 9 genera (see [§11 Results](#11-results) for full breakdown).
- **Tune set**: ~1,400 known + ~800 unknown (used for OpenMax threshold tuning)
- **Splits**: `Train` / `Valid` / `Test` / `ExtendedTest` / `tune` / `unknown_tune` / `unknown_test`

### Preprocessing Pipelines

Two main preprocessing approaches exist:

**A) Standard pipeline** (Xception, Swin-B, DINOv2 — 3-channel):
1. `make_square()` — pad rectangular images to square using edge colors or `pad.jpg`
2. Resize to `config.imsize`
3. CLAHE on greyscale → repeat to 3 channels
4. Albumentations augmentation (train): Presize (random zoom-crop) → RandomRotate90 → Flip → ShiftScaleRotate
5. Normalization: CLIP mean/std `([0.481, 0.458, 0.408], [0.269, 0.261, 0.276])`

**B) EfficientNet pipeline** (1-channel):
1. CLAHE greyscale
2. Resize to 192×384
3. Background masked from alpha
4. Heavy color augmentations (ISO noise, Planckian jitter, defocus, blur, gamma)

---

## 5. Models

### DINOv2 (`src/model/dinov2_pl.py`)

- **Backbone**: `facebook/dinov2-base` (HuggingFace `AutoModel`)
- **Head**: CLS token + GAP of patch tokens concatenated → linear head (2×hidden_dim → num_classes)
- **Fine-tuning**: Optional partial unfreeze of last N transformer blocks
- **Loss**: CrossEntropyLoss with label_smoothing=0.1
- **Optimizer**: AdamW with separate backbone/head LRs (`lr_backbone=1e-5`, `lr_head=1e-3`)
- **LR Scheduler**: Cosine schedule with warmup (`get_cosine_schedule_with_warmup`)
- **Grad clipping**: `max_norm=1.0`
- **Best reported val F1**: 0.9671 (fold 3)

### Swin-B (`src/model/swin_b_pl.py`)

- **Backbone**: `swin_base_patch4_window7_224` via `timm.create_model`
- **Loss**: CrossEntropyLoss
- **Optimizer**: AdamW with `set_weight_decay` helper (skips biases/norms)
- **LR Scheduler**: `CosineLRScheduler` from timm (step-level, warmup)
- **Grad clipping**: `max_norm=1.0`

### Xception (`src/model/xception_pl.py`)

- **Architecture**: Custom depthwise-separable convnet (DeepLab-lineage), pretrained on ImageNet
- **Input size**: 299×299
- **Loss**: `MosLoss` (configurable via `loss_dict`, default `FocalLoss`)
- **Optimizer**: AdamW
- **LR Scheduler**: CosineAnnealingLR (via standalone functions, not class methods)
- **Grad clipping**: None

### EfficientNet (`src/model/` — used via `predict_all.py`)

- **Architecture**: `efficientnet_b0` from `torchvision.models`
- **Input size**: 192×384 (fixed)
- **1-channel input**: First conv layer modified from 3→1 channels (weight averaging)
- **Format**: `.pth` state dict (not Lightning `.ckpt`)

### CLIP (`src/model/hca_clip.py`)

- **Backbone**: CLIP `ViT-L-14` via `open_clip`
- **Optional EMA** (`decay=0.995`)
- Not the primary model; runs reportedly had gradient issues.

---

## 6. Open-Set Recognition (OpenMax)

### How OpenMax Works

Weibull-based open-set recognition, following the [OpenMax paper](https://arxiv.org/abs/1511.06233):

**Fit phase** (per model per fold):
1. Run trained classifier on **train split**, keep only **correctly classified** samples
2. Compute mean activation vector per class
3. Compute eucos distance (euclidean/200 + cosine) from each sample to its class mean
4. Take the largest `tailsize` distances (the tail)
5. Fit a Weibull distribution via `libmr.MR().fit_high(tail, len(tail))`
6. Cache to `weibull_models/weibull_model_{fold_key}.pkl`

**Inference phase**:
1. For input, compute softmax logits
2. Rank logits; assign alpha weights to top-`alpha_rank` classes
3. For each class: compute eucos distance to class mean → Weibull w-score → scale logit by `(1 - w-score × alpha_weight)`
4. Compute unknown probability `prob_u` from residual mass
5. If `prob_u >= threshold`, classify as "unknown" (reject)

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `alpha_rank` | Number of top classes to recalibrate | 4–10 |
| `tailsize` | Number of tail samples for Weibull fitting | 20–25 |
| `threshold` | Decision threshold for unknown rejection | 0.1–0.2 |

### File Locations

| File | Purpose |
|------|---------|
| `src/openmax/evt_fitting.py` | `weibull_tail_fitting()` — wraps `libmr` |
| `src/openmax/openmax_utils.py` | Distance functions, ROC/PR, label helpers |
| `src/openmax/openmax.py` | `OpenMaxClassifier`, `OpenMaxModel`, `recalibrate_scores()` |
| `weibull_models/weibull_model_{fold_key}.pkl` | Cached Weibull parameters |

---

## 7. Training

Training is done **in Jupyter notebooks** (`.ipynb` files at repo root):

| Notebook | Model |
|----------|-------|
| `xception_wing.ipynb` | Xception |
| `swin_wing.ipynb` | Swin-B |
| `dino_wing.ipynb` | DINOv2 |
| `efficientNet_wing.ipynb` | EfficientNet |
| `Visualization_Xception.ipynb` | Grad-CAM visualizations |

Training methodology:
- **5-fold cross-validation** (folds defined in `wings_AllFolds.csv`)
- **PyTorch Lightning** for training loop, checkpointing, logging
- **Macro F1** as primary validation metric (via `torchmetrics.MulticlassF1Score`)
- **Checkpoints** saved to `checkpoints/<model>_fold{n}/` with val F1 in filename
- **Best reported**: DINOv2 fold 3 — val F1 = 0.9671

---

## 8. Inference Pipeline

### Step 1: Closed-set Prediction

**Script**: `predict_all.py`

```
Usage: conda run -n vision python predict_all.py
       python predict_all.py --folds 0 1 --models dinov2 xception
```

For each model + fold:
1. Load best checkpoint (highest val F1 score in filename)
2. Build `WingDataset` with CLAHE preprocessing → DataLoader
3. Run model forward → softmax → argmax
4. Save `results/<model>/fold<n>/predictions.csv` (Id, Species_Name, Split, y_true, y_pred, score_*)

### Step 2: OpenMax Scoring

**Script**: `openmax_score_all.py`

```
Usage: conda run -n vision python openmax_score_all.py
       python openmax_score_all.py --folds 0 1 --models dinov2 xception
```

For each model + fold:
1. Load checkpoint (same as above)
2. Fit Weibull model on train split (or load cached)
3. Score all splits → OpenMax probabilities
4. Save `results/<model>/fold<n>/openmax_scores.csv` (Id, Species_Name, Split, y_true, prob_unknown, om_*, om_unknown)

### Step 3: Evaluation

Multiple evaluation scripts operate on the `openmax_scores.csv` output (see [§9](#9-evaluation-pipeline)).

---

## 9. Evaluation Pipeline

### 9.1 Threshold-Free Metrics

**Mode**: `rank`
**Script**: `eval_openset.py --modes rank`

- AUROC (Area Under ROC Curve)
- AUPR (Area Under Precision-Recall Curve)
- No threshold required — purely rank-based metrics for binary known/unknown detection.

### 9.2 Hardcoded Threshold

**Mode**: `hardcoded`
**Script**: `eval_openset.py --modes hardcoded` or `eval_openset_hardcoded.py`

- Uses manually selected thresholds from `tune_openmax.ipynb`:

| Model | Threshold (all folds) |
|-------|----------------------|
| DINOv2 | 0.2 |
| Xception | 0.15–0.2 |
| Swin-B | 0.15–0.2 |
| EfficientNet | 0.1 |

- Binary metrics: F1 (unknown), precision, recall
- Multi-class CM saved to `results/<model>/fold<n>/cm_hardcoded.csv`

### 9.3 Tuned Threshold (Realistic Deployment)

**Mode**: `tune`
**Script**: `eval_openset.py --modes tune` or `tune_openmax_threshold.py`

- Finds the threshold maximizing **unknown-class F1** on the **tune set** (Split in `['tune', 'unknown_tune']`)
- Then evaluates that threshold on the **test set** (Split in `['test', 'unknown_test']`)
- Reports: test F1, precision, recall, AUROC, AUPR
- Multi-class CM saved to `results/<model>/fold<n>/cm_tune.csv`
- Best thresholds per model per fold saved to `results/openmax_thresholds.csv`

### 9.4 Oracle (Upper Bound)

**Mode**: `oracle`
**Script**: `eval_openset.py --modes oracle` or `eval_openset_oracle.py`

- Finds the threshold maximizing F1 directly on the **test set**
- **NOT a valid deployment metric** — gives the ceiling performance
- Multi-class CM saved to `results/<model>/fold<n>/cm_oracle.csv`

### 9.5 Multi-Class Evaluation

**Script**: `eval_openset_mc.py`

- Loads per-fold multi-class CMs, aggregates unknown-species rows into a single 'unknown' class
- Produces (K+1) × (K+1) square confusion matrix per fold + per-model concatenated CM
- Reports per-class precision, recall, F1, support for every known species + unknown
- Aggregate metrics: accuracy, known_accuracy, macro_f1, weighted_f1
- Outputs: `results/openset_mc_eval.csv`, `results/openset_mc_eval_per_class.csv`
- Also: `results/<model>/cm_<mode>_concat.csv` (summed across folds)

### 9.6 Summary Table

**Script**: `eval_summary.py`

- Collates all three regimes into one table
- Closed-set: accuracy, macro F1
- Novelty detection: AUROC, AUPR, F1, precision, recall
- Open-set (hardcoded): accuracy, macro F1
- Output: `results/eval_summary.csv`

### 9.7 Confusion Matrix Figures

**Script**: `plot_openset_cm.py`

- Takes per-model concatenated CMs from `eval_openset_mc.py`
- Generates raw (count) and row-normalised (%) confusion matrix figures
- Species names abbreviated (e.g., `Ae. aegypti`, `Cx. pipiens s.l./torrentium`)
- Output: `results/figure/<model>_<mode>_raw.png`, `results/figure/<model>_<mode>_norm.png`

---

## 10. Script Reference

| Script | Purpose | Input | Output |
|--------|---------|-------|--------|
| `bg_rmv.py` | Batch background removal | `data/Culicidae_orig/*.tiff` | `data/Culicidae/*.png` |
| `predict_all.py` | Closed-set inference | Checkpoints + CSV | `results/<model>/fold<n>/predictions.csv` |
| `openmax_score_all.py` | OpenMax scoring | Checkpoints + CSV | `results/<model>/fold<n>/openmax_scores.csv` |
| `tune_openmax_threshold.py` | Threshold tuning | `openmax_scores.csv` | `results/openmax_thresholds.csv` |
| `eval_openset.py` | Full open-set eval (4 modes) | `openmax_scores.csv` + `predictions.csv` | `results/openset_eval.csv`, per-fold CMs |
| `eval_openset_hardcoded.py` | Hardcoded threshold eval | `openmax_scores.csv` | `results/openset_eval_hardcoded.csv` |
| `eval_openset_oracle.py` | Oracle threshold eval | `openmax_scores.csv` | `results/openset_eval_oracle.csv` |
| `eval_openset_mc.py` | Multi-class CM metrics | Per-fold CMs | `results/openset_mc_eval.csv`, concat CMs |
| `eval_openset_mc_norm.py` | Normalised CM metrics | Per-fold CMs | `results/openset_mc_eval_norm.csv` |
| `openset_per_genus.py` | Per-genus unknown detection | `openmax_scores.csv` + `wings_AllFolds.csv` | `results/openset_per_genus.csv` |
| `eval_summary.py` | Unified summary | All previous results | `results/eval_summary.csv` |
| `plot_openset_cm.py` | CM figures | Concat CMs | `results/figure/*.png` |

### Relationship between eval scripts

```
openmax_score_all.py
    └── openmax_scores.csv (per model/fold)
            │
            ├── eval_openset.py ──→ cm_<mode>.csv (per fold)
            │       ├── eval_openset_mc.py ──→ concat CMs + metrics
            │       │       ├── eval_openset_mc_norm.py ──→ normalised CMs
            │       │       └── plot_openset_cm.py ──→ figures
            │       └── openset_per_genus.py ──→ per-genus metrics
            │
            ├── eval_openset_hardcoded.py (subset of eval_openset.py)
            ├── eval_openset_oracle.py (subset of eval_openset.py)
            └── tune_openmax_threshold.py (subset of eval_openset.py --modes tune)

predict_all.py
    └── predictions.csv (per model/fold)

eval_summary.py ── combines predictions.csv + openset_eval.csv + openset_mc_eval.csv
```

---

## 11. Results

### Best Reported Performance (5-fold CV, mean ± std)

From `results/eval_summary.csv`:

#### Closed-Set (Known-Species Classification)

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| EfficientNet | 97.00% ± 0.55% | 95.29% ± 0.80% |
| DINOv2 | 96.70% ± 0.41% | 94.88% ± 0.64% |
| Xception | 96.06% ± 0.60% | 94.07% ± 1.05% |
| Swin-B | 95.91% ± 0.36% | 93.88% ± 0.83% |

#### Novelty Detection (Binary Known/Unknown)

| Model | AUROC | AUPR | F1 (Unknown) | Precision | Recall |
|-------|-------|------|-------------|-----------|--------|
| EfficientNet | 0.928 ± 0.008 | 0.617 ± 0.047 | 0.679 ± 0.023 | 0.575 ± 0.024 | 0.832 ± 0.044 |
| Xception | 0.926 ± 0.013 | 0.694 ± 0.035 | 0.675 ± 0.015 | 0.608 ± 0.013 | 0.760 ± 0.036 |
| Swin-B | 0.909 ± 0.008 | 0.665 ± 0.049 | 0.663 ± 0.013 | 0.568 ± 0.012 | 0.799 ± 0.028 |
| DINOv2 | 0.896 ± 0.012 | 0.551 ± 0.033 | 0.627 ± 0.026 | 0.611 ± 0.020 | 0.645 ± 0.040 |

#### Open-Set (K+1)-Class Recognition (hardcoded threshold)

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| EfficientNet | 89.41% ± 0.71% | 85.40% ± 1.79% |
| DINOv2 | 89.16% ± 0.54% | 86.14% ± 0.81% |
| Xception | 88.78% ± 0.55% | 85.37% ± 1.18% |
| Swin-B | 88.12% ± 0.43% | 83.86% ± 1.35% |

#### Key Finding
EfficientNet has the best closed-set accuracy and novelty-detection recall, but Xception has the best AUPR, meaning its unknown alarms are more reliable when raised. DINOv2 has the best open-set macro F1 despite lower AUROC/AUPR, suggesting better calibrated per-class boundaries.

### Dataset Composition

#### Known Test (23 species across 5 genera, 6,932 samples)
| Genus | Share | Species |
|-------|-------|---------|
| Aedes | 57.6% | aegypti, albopictus, japonicus, koreicus, communis-punctor-pair, vexans, annulipes-group, cinereus-geminus-pair, sticticus, rusticus, cataphylla |
| Culex | 33.9% | pipiens-torrentium, tritaeniorhynchus, torrentium, vishnui-group, quinquefasciatus, modestus |
| Anopheles | 6.6% | messeae, stephensi, maculipennis, claviger-petragnani-pair |
| Culiseta | 1.2% | morsitans-fumipennis-pair |
| Coquillettidia | 0.8% | richiardii |

#### Unknown Test (1,004 samples across 9 genera)
All samples labeled `Species_Name='unknown'` in CSV. Genus extracted from Id path.

| Genus | Count | % of Unknown |
|-------|-------|-------------|
| Anopheles | 490 | 48.8% |
| Aedes | 164 | 16.3% |
| Culex | 150 | 14.9% |
| Armigeres | 77 | 7.7% |
| Coquillettidia | 62 | 6.2% |
| Culiseta | 50 | 5.0% |
| Mansonia | 9 | 0.9% |
| Toxorhynchites | 1 | 0.1% |
| Uranotaenia | 1 | 0.1% |

### Per-Genus Unknown Detection Analysis

From `results/openset_per_genus_summary.csv` (hardcoded threshold):

Per-genus unknown F1 exposes dramatic differences masked by the pooled average:

| Genus | Support | DINOv2 F1 | Xception F1 | Swin-B F1 | Efficient F1 |
|-------|---------|-----------|-------------|-----------|-------------|
| Anopheles | 490 | 0.782 | 0.818 | 0.789 | 0.816 |
| Aedes | 164 | 0.365 | 0.416 | 0.375 | 0.372 |
| Culex | 150 | 0.372 | 0.444 | 0.380 | 0.399 |
| Armigeres | 77 | 0.695 | 0.954 | 0.869 | 0.872 |
| Coquillettidia | 62 | 0.854 | 0.796 | 0.833 | 0.797 |
| Culiseta | 50 | 0.885 | 0.936 | 0.892 | 0.898 |
| **Pooled** | **200 (avg)** | **0.627** | **0.675** | **0.663** | **0.679** |

Key findings:
1. **Pooled recall is misleadingly high** because Anopheles (49% of unknowns) is the easiest genus to detect. All models show significantly lower recall on Aedes and Culex unknowns.
2. **Xception is best on minor genera**: best F1 on Aedes (0.416), Culex (0.444), Armigeres (0.954), and Culiseta (0.936).
3. **EfficientNet's "strongest unknown detection" claim is driven by Anopheles**: it matches Xception on Anopheles but is not better on any non-Anopheles genus.
4. **Pooled F1 = 0.63–0.68 hides per-genus F1 of 0.36–0.44** for Aedes and Culex — the two most epidemiologically important genera.

### Results Directory Structure

```
results/
├── dinov2/fold{0-4}/
│   ├── predictions.csv          # Closed-set predictions
│   ├── openmax_scores.csv       # OpenMax probability scores
│   ├── cm_hardcoded.csv         # Multi-class CM (hardcoded threshold)
│   ├── cm_tune.csv              # Multi-class CM (tuned threshold)
│   ├── cm_oracle.csv            # Multi-class CM (oracle threshold)
│   └── species_to_idx.json      # Species → index mapping
├── xception/fold{0-4}/          # Same structure
├── swin_b/fold{0-4}/            # Same structure
├── efficient/fold{0-4}/         # Same structure
├── cm_hardcoded_concat.csv      # Summed CM (per model, root)
├── cm_hardcoded_concat_norm.csv # Row-normalised summed CM (per model)
├── cm_tune_concat.csv
├── cm_oracle_concat.csv
├── figure/                      # Confusion matrix plots
│   ├── dinov2_hardcoded_raw.png
│   ├── dinov2_hardcoded_norm.png
│   ├── dinov2_tune_raw.png
│   ├── dinov2_tune_norm.png
│   ├── dinov2_oracle_raw.png
│   ├── dinov2_oracle_norm.png
│   ├── xception_*_raw/norm.png
│   ├── swin_b_*_raw/norm.png
│   ├── efficient_*_raw/norm.png  # 24 files total
├── openset_eval.csv             # Per-fold binary metrics
├── openset_eval_hardcoded.csv   # Hardcoded-only binary metrics
├── openset_eval_oracle.csv      # Oracle-only binary metrics
├── openset_mc_eval.csv          # Per-fold + concat multi-class aggregate metrics
├── openset_mc_eval_per_class.csv# Per-class precision/recall/F1/support
├── openset_mc_eval_norm.csv     # Row-normalised CM metrics
├── openset_mc_eval_norm_per_class.csv
├── openmax_thresholds.csv       # Tuned thresholds
├── eval_summary.csv             # Unified summary table
├── openset_per_genus.csv        # Per-genus Unknown metrics
└── openset_per_genus_summary.csv# Per-genus summary (mean ± std)
```

---

## 12. Dependencies & Environment

### Core Dependencies

| Package | Usage |
|---------|-------|
| `pytorch-lightning` | Training framework |
| `torch` / `torchvision` | Deep learning |
| `timm` | Swin-B backbone |
| `transformers` | DINOv2 backbone |
| `albumentations` | Image augmentation |
| `libmr` | Weibull EVT (vendored) |
| `rembg` | Background removal |
| `scikit-image` | CLAHE, image processing |
| `scikit-learn` | Metrics (ROC, PR, F1) |
| `matplotlib` | Plots |
| `pillow` | Image I/O |
| `pandas` | Data management |
| `opencv-python` | Image loading |
| `open_clip` | CLIP model (optional) |

### Environment Setup

```bash
# Conda environment
conda create -n vision python=3.10
conda activate vision

# Core ML stack
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install pytorch-lightning timm transformers

# Data & image processing
pip install pandas numpy matplotlib scikit-learn scikit-image pillow opencv-python

# Augmentation
pip install albumentations

# Background removal
pip install rembg

# Weibull EVT (build from vendored source)
cd libMR
pip install -e .
cd ..

# Notebooks
pip install jupyter ipykernel
```

### Running Inference

```bash
# Closed-set + OpenMax + Evaluation (full pipeline)
python predict_all.py
python openmax_score_all.py
python eval_openset.py
python eval_openset_mc.py
python eval_summary.py
python plot_openset_cm.py
```

### Optional Packages

- `timm` — required for Swin-B inference (skipped if missing)
- `scikit-image` — required for CLAHE preprocessing (falls back to PIL equalization)
- `open_clip` — only needed for CLIP model
