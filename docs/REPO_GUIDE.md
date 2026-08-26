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
mosquito_wing/
├── configs/
│   └── wing_config.py             # Central EasyDict config (model, hyperparams, data paths)
│
├── src/
│   ├── model/                     # PyTorch Lightning model modules
│   │   ├── xception.py            # Custom Xception architecture (baseline)
│   │   ├── xception_pl.py         # Xception LightningModule (training)
│   │   ├── xception_pl_old.py     # Legacy Xception LightningModule (used by inference scripts)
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
│       ├── data_prep.py           # DINOv2/Swin-B/Xception pipeline (CLAHE, 3-channel)
│       ├── data_prep_efficientNet.py  # EfficientNet pipeline (1-channel, 192×384)
│       ├── preprocessing.py       # Albumentations transforms (Presize, etc.)
│       ├── imaging.py             # BG removal, CLAHE, pad-and-resize
│       ├── losses.py              # MosLoss (composite), FocalLoss
│       ├── misc.py                # Label helpers, save_pred, cosine_annealing_lr
│       ├── plot_cm.py             # Confusion matrix plotting
│       └── ranger.py              # Ranger optimizer (RAdam + LookAhead)
│
├── scripts/                       # Runnable, argparse-driven scripts (repo-root imports)
│   ├── inference/
│   │   ├── predict_all.py         # Step 1: closed-set inference (all models/folds)
│   │   ├── openmax_score_all.py   # Step 2: Weibull fit + OpenMax scoring
│   │   └── bg_rmv.py              # Background removal (rembg, TIFF → PNG)
│   ├── eval/
│   │   ├── __init__.py
│   │   ├── common.py              # Shared path constants, split-merge, metrics, printing
│   │   ├── eval_openset.py        # OpenMax eval: rank / hardcoded / oracle modes
│   │   ├── eval_msp_baseline.py   # Max-Softmax-Probability baseline (rank / oracle)
│   │   ├── eval_openset_mc.py     # Multi-class CM metrics + per-model concat CMs
│   │   ├── eval_openset_mc_norm.py# Row-normalised CM metrics
│   │   ├── eval_summary.py        # Unified summary (closed-set + novelty + open-set)
│   │   ├── openset_per_genus.py   # Per-genus unknown-detection breakdown
│   │   └── plot_openset_cm.py     # Confusion matrix figures (closed-set + open-set)
│   └── tuning/                    # OpenMax hyperparameter tuning scratch scripts
│
├── mosquito/
│   ├── wings_AllFolds.csv         # Legacy copy of the master dataset CSV (see also data/)
│   └── wing/Culicidae/            # Raw wing images (PNG, transparent BG)
│       ├── aedes/              (20+ spp)
│       ├── anopheles/          (18+ spp)
│       ├── armigeres/          (4 spp)
│       ├── coquillettidia/     (4 spp)
│       ├── culex/              (16+ spp)
│       ├── culiseta/           (3 spp)
│       ├── mansonia/           (2 spp)
│       ├── toxorhynchites/     (1 sp)
│       └── uranotaenia/        (1 sp)
│
├── data/
│   ├── wings_AllFolds.csv         # Master dataset CSV (current source used by scripts)
│   ├── africa.csv / asia.csv / europe.csv  # Regional subsets
│
├── checkpoints/                   # 5-fold CV checkpoints per architecture
│   ├── dinov2_no-frozen_CLS-GAP_wing_fold{0-4}/
│   ├── efficient/                  (EfficientNet, .pth state dicts)
│   ├── swin_b_wing_fold{0-4}/
│   └── xception_wing_fold{0-4}/
│
├── weibull_models/                # Cached Weibull models (.pkl), one per model/fold/hyperparam key
│
├── results/                       # All inference & evaluation outputs
│   ├── dinov2/fold{0-4}/, xception/fold{0-4}/, swin_b/fold{0-4}/, efficient/fold{0-4}/
│   ├── figure/                    # Confusion matrix figures
│   ├── eval/                      # Aggregate evaluation CSVs (see §9, §11)
│   └── ...
│
├── libMR/                         # Vendored libMR C++/Cython (Weibull EVT); tracked in git, installed via `-e ./libMR`
│
├── notebooks/                     # Experiment notebooks
│   ├── xception_wing.ipynb        # Xception training/eval
│   ├── swin_wing.ipynb            # Swin-B training/eval
│   ├── dino_wing.ipynb            # DINOv2 training/eval
│   ├── efficientNet_wing.ipynb    # EfficientNet training/eval
│   ├── tune_openmax.ipynb         # OpenMax threshold/hyperparam tuning (source of BEST_PARAMS)
│   └── Visualization_Xception.ipynb  # Grad-CAM / feature visualization
│
├── docs/                          # Reference documentation (this file + friends)
│   ├── REPO_GUIDE.md              # Full technical reference (this file)
│   ├── RUN_EXPERIMENTS.md         # Quick-start pipeline guide
│   ├── SESSION_NOTES.md           # Working notes from a past pairing session
│   ├── project_structure.md       # Condensed structure summary
│   └── changelog.txt              # Per-run experiment log
│
├── requirements.txt                # Full pip-freeze lock (CUDA 13.0); includes `-e ./libMR`
├── environment.yml                 # Matching `conda env export` snapshot (Linux/WSL)
└── README.md
```

---

## 2. Pipeline Overview

The project implements a complete **open-set species classification** pipeline:

```
Raw TIFF images
    │
    ▼
scripts/inference/bg_rmv.py  ───  Background removal (rembg) → PNG with alpha
    │
    ▼
Preprocessing  ─────────────────  Pad-to-square, CLAHE, resize, normalization
    │
    ▼
Closed-set Training  ───────────  DINOv2 / Swin-B / Xception / EfficientNet
    │                             5-fold CV, PyTorch Lightning (notebooks/)
    ▼
scripts/inference/predict_all.py ─  Closed-set inference on all splits
    │                             (saves predictions.csv per fold)
    ▼
scripts/inference/openmax_score_all.py ─ Fit Weibull models on train split, then
    │                             compute OpenMax scores on all splits
    │                             (saves openmax_scores.csv per fold)
    ▼
scripts/eval/eval_openset.py       ── rank / hardcoded / oracle eval + OSCR/ROC curves
scripts/eval/eval_msp_baseline.py  ── MSP baseline (rank / oracle) for comparison
scripts/eval/eval_openset_mc.py    ── Multi-class CM metrics + per-model concat CMs
scripts/eval/eval_openset_mc_norm.py ── Row-normalised CM metrics
scripts/eval/openset_per_genus.py  ── Per-genus unknown detection breakdown
scripts/eval/eval_summary.py       ── Unified summary table
scripts/eval/plot_openset_cm.py    ── Confusion matrix figures
```

### Three Evaluation Regimes

| Regime | Task | Metric | Source |
|--------|------|--------|--------|
| **Closed-set** | K-class classification (known species only) | Accuracy, Macro F1 | `predictions.csv` |
| **Novelty detection** | Binary known/unknown rejection | AUROC, AUPR, OSCR AUC, F1 (unknown) | `openmax_scores.csv` + threshold |
| **Open-set** | (K+1)-class recognition (known + unknown) | Accuracy, Macro F1 | `openmax_scores.csv` + threshold |

A fourth, threshold-free comparison — **MSP (Maximum Softmax Probability)** baseline — is computed directly from `predictions.csv` by `eval_msp_baseline.py`, to quantify how much OpenMax's Weibull recalibration adds over raw softmax confidence.

---

## 3. Configuration

**File**: `configs/wing_config.py`

Central `EasyDict` config used by all models and data loaders during **training** (notebooks). The inference scripts (`predict_all.py`, `openmax_score_all.py`) import this as a base config and only override `num_species` per fold.

| Field | Description | Typical Values |
|-------|-------------|----------------|
| `config.fold` | Active CV fold | 0–4 |
| `config.model_name` | Architecture | `"xception"`, `"swin_b"`, `"dinov2"`, `"clip"` |
| `config.data_path` | Path prefix for image paths in CSV | `".\\wing\\"` |
| `config.imsize` | Input resolution | 299 (Xception), 224 (Swin-B/DINOv2) |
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
- **Number of species**: ~100+ raw taxa; the current 5-fold split uses **23 known species** across 5 genera for closed-set training/eval
- **Processing**: Raw TIFF → `rembg` background removal → PNG
- **Script**: `scripts/inference/bg_rmv.py` walks `data/Culicidae_orig/`, processes all `.tiff`/`.tif` → outputs to `data/Culicidae/`

### Dataset CSV

**File**: `data/wings_AllFolds.csv` (also duplicated at `mosquito/wings_AllFolds.csv`)

Key columns:
| Column | Description |
|--------|-------------|
| `Id` | Relative image path (prefixed by `mosquito/wing` at inference time) |
| `Split` | `train` / `val` / `test` / `tune` / `unknown_test` / `unknown_tune` |
| `Species` | Integer class label |
| `Species_Name` | String species name (`genus_species`) |
| `Genus_Name` | String genus label (used by `openset_per_genus.py` for known→genus mapping) |
| `Fold` | Fold assignment (0–4) for 5-fold CV |

#### Split merge at evaluation time

The master CSV retains 6 original split labels. All evaluation scripts merge `tune → test` and `unknown_tune → unknown_test` before computing metrics (see `scripts/eval/common.py::merge_splits` and the equivalent inline logic in `openmax_score_all.py`). There is **no separate "tune" evaluation mode any more** — the old threshold-tuning step is now folded into the merged test set, and thresholds are either hardcoded (from `tune_openmax.ipynb`) or found via oracle search directly on test.

### Preprocessing Pipelines

Two main preprocessing approaches exist:

**A) Standard pipeline** (Xception, Swin-B, DINOv2 — 3-channel):
1. `make_square()` / pad-and-resize — pad rectangular images to square, resize to `imsize`
2. CLAHE on greyscale (via `scikit-image`, falls back to PIL global equalization) → repeat to 3 channels
3. Albumentations augmentation (train): Presize (random zoom-crop) → RandomRotate90 → Flip → ShiftScaleRotate
4. Normalization: CLIP mean/std `([0.481, 0.458, 0.408], [0.269, 0.261, 0.276])`

**B) EfficientNet pipeline** (1-channel):
1. Resize to 192×384
2. CLAHE greyscale
3. Background masked from alpha channel
4. Heavy color augmentations (ISO noise, Planckian jitter, defocus, blur, gamma) during training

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

### Swin-B (`src/model/swin_b_pl.py`)

- **Backbone**: `swin_base_patch4_window7_224` via `timm.create_model`
- **Loss**: CrossEntropyLoss
- **Optimizer**: AdamW with `set_weight_decay` helper (skips biases/norms)
- **LR Scheduler**: `CosineLRScheduler` from timm (step-level, warmup)
- **Grad clipping**: `max_norm=1.0`

### Xception (`src/model/xception_pl.py` for training, `xception_pl_old.py` used by inference scripts)

- **Architecture**: Custom depthwise-separable convnet (DeepLab-lineage), pretrained on ImageNet
- **Input size**: 299×299
- **Loss**: `MosLoss` (configurable via `loss_dict`, default `FocalLoss`)
- **Optimizer**: AdamW
- **LR Scheduler**: CosineAnnealingLR (via standalone functions, not class methods)

### EfficientNet (used directly via `torchvision.models.efficientnet_b0` inside `scripts/inference/predict_all.py` / `openmax_score_all.py` — no dedicated `src/model/` module)

- **Architecture**: `efficientnet_b0` from `torchvision.models`
- **Input size**: 192×384 (fixed)
- **1-channel input**: First conv layer modified from 3→1 channels (weight averaging)
- **Format**: `.pth` state dict (not Lightning `.ckpt`)

### CLIP (`src/model/hca_clip.py`)

- **Backbone**: CLIP `ViT-L-14` via `open_clip`
- **Optional EMA** (`decay=0.995`)
- Not part of the current inference/eval pipeline; kept as an alternative.

---

## 6. Open-Set Recognition (OpenMax)

### How OpenMax Works

Weibull-based open-set recognition, following the [OpenMax paper](https://arxiv.org/abs/1511.06233):

**Fit phase** (per model per fold, `fit_or_load_weibull` in `openmax_score_all.py`):
1. Run trained classifier on **train split**, keep only **correctly classified** samples
2. Compute mean activation vector per class
3. Compute eucos distance (euclidean/200 + cosine) from each sample to its class mean
4. Take the largest `tailsize` distances (the tail)
5. Fit a Weibull distribution via `libmr.MR().fit_high(tail, len(tail))`
6. Cache to `weibull_models/weibull_model_{fold_key}.pkl`, where `fold_key = f'{model}_{fold}_tailsize_{tailsize}_alpha_{alpha_rank}'`

**Inference phase** (`recalibrate_scores` in `src/openmax/openmax.py`):
1. For input, compute raw logits
2. Rank logits; assign alpha weights (scaled ×0.5) to the top-`alpha_rank` classes
3. For each class: compute eucos distance to class mean → Weibull w-score → scale logit by `(1 - w-score × alpha_weight)`
4. Accumulate removed mass into an "unknown" logit; softmax over `[modified_scores..., sum(removed_mass)]`
5. `prob_unknown` = last softmax element. Reject as "unknown" if `prob_unknown >= threshold`

### Key Parameters (tuned per model/fold, source: `notebooks/tune_openmax.ipynb`)

```python
BEST_PARAMS = {
    'dinov2':   {0: tail=25/α=10, 1: tail=25/α=5, 2: tail=20/α=5, 3: tail=25/α=5, 4: tail=25/α=5},
    'xception': all folds: tail=25/α=10,
    'swin_b':   {0: tail=20/α=10, 1-4: tail=25/α=10},
    'efficient': all folds: tail=20/α=10,
}
```

Hardcoded decision thresholds (used by the `hardcoded` eval mode):

| Model | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|-------|--------|--------|--------|--------|--------|
| DINOv2 | 0.20 | 0.20 | 0.20 | 0.20 | 0.20 |
| Xception | 0.20 | 0.15 | 0.20 | 0.20 | 0.20 |
| Swin-B | 0.15 | 0.15 | 0.15 | 0.20 | 0.15 |
| EfficientNet | 0.10 | 0.10 | 0.10 | 0.10 | 0.10 |

### File Locations

| File | Purpose |
|------|---------|
| `src/openmax/evt_fitting.py` | `weibull_tail_fitting()` — wraps `libmr` |
| `src/openmax/openmax_utils.py` | Distance functions, ROC/PR, label helpers |
| `src/openmax/openmax.py` | `OpenMaxClassifier`, `OpenMaxModel`, `recalibrate_scores()` |
| `weibull_models/weibull_model_{fold_key}.pkl` | Cached Weibull parameters (per model/fold/hyperparam combo) |

---

## 7. Training

Training is done **in Jupyter notebooks** (`notebooks/`):

| Notebook | Model |
|----------|-------|
| `xception_wing.ipynb` | Xception |
| `swin_wing.ipynb` | Swin-B |
| `dino_wing.ipynb` | DINOv2 |
| `efficientNet_wing.ipynb` | EfficientNet |
| `tune_openmax.ipynb` | OpenMax hyperparameter/threshold tuning (source of `BEST_PARAMS` and hardcoded thresholds) |
| `Visualization_Xception.ipynb` | Grad-CAM visualizations |

Training methodology:
- **5-fold cross-validation** (folds defined in `data/wings_AllFolds.csv`)
- **PyTorch Lightning** for training loop, checkpointing, logging
- **Macro F1** as primary validation metric (via `torchmetrics.MulticlassF1Score`)
- **Checkpoints** saved to `checkpoints/<model>_fold{n}/` with val F1 in filename

---

## 8. Inference Pipeline

### Step 1: Closed-set Prediction

**Script**: `scripts/inference/predict_all.py`

```bash
conda run -n vision python scripts/inference/predict_all.py
conda run -n vision python scripts/inference/predict_all.py --folds 0 1 --models dinov2 xception
```

For each model + fold:
1. Load best checkpoint (highest val F1 score in filename)
2. Build `WingDataset` with CLAHE preprocessing → DataLoader
3. Run model forward → softmax → argmax
4. Save `results/<model>/fold<n>/predictions.csv` (Id, Species_Name, Split, y_true, y_pred, score_*)

### Step 2: OpenMax Scoring

**Script**: `scripts/inference/openmax_score_all.py`

```bash
conda run -n vision python scripts/inference/openmax_score_all.py
conda run -n vision python scripts/inference/openmax_score_all.py --folds 0 1 --models dinov2 xception
```

For each model + fold:
1. Load checkpoint (same as above)
2. Fit Weibull model on train split (or load cached `.pkl`)
3. Score all splits (`train`, `val`, `test` [merged with `tune`], `unknown_test` [merged with `unknown_tune`]) → OpenMax probabilities
4. Save `results/<model>/fold<n>/openmax_scores.csv` (Id, Species_Name, Split, y_true, y_bin, prob_unknown, om_*, om_unknown)

### Step 3: Evaluation

Multiple evaluation scripts operate on `openmax_scores.csv` / `predictions.csv` (see [§9](#9-evaluation-pipeline)).

---

## 9. Evaluation Pipeline

### 9.1 OpenMax Evaluation (rank / hardcoded / oracle)

**Script**: `scripts/eval/eval_openset.py`

Three modes, combinable via `--modes` (default: all three):

| Mode | Description |
|------|-------------|
| `rank` | Threshold-free: AUROC, AUPR, and **OSCR AUC** (Open-Set Classification Rate — correct-classification-aware complement to AUROC; see `compute_oscr_curve` in `scripts/eval/common.py`). Also plots `roc_comparison.tiff` and `oscr_comparison.tiff`. |
| `hardcoded` | Binary metrics (F1, precision, recall for known/unknown) at the manually-chosen per-fold thresholds in §6. Multi-class CM saved to `results/<model>/fold<n>/cm_hardcoded.csv`. |
| `oracle` | Finds the threshold maximising unknown-class F1 directly on the test set (**upper bound**, not a valid deployment metric). Multi-class CM saved to `results/<model>/fold<n>/cm_oracle.csv`. |

Known (negative, `y_bin=0`): `Split == 'test'` (merged with `tune`). Unknown (positive, `y_bin=1`): `Split == 'unknown_test'` (merged with `unknown_tune`).

Output: `results/eval/openset_eval.csv`, per-fold CMs, `results/eval/roc_comparison.tiff`, `results/eval/oscr_comparison.tiff`.

### 9.2 MSP Baseline

**Script**: `scripts/eval/eval_msp_baseline.py`

- Uses `predictions.csv` softmax scores as the OOD signal: `MSP = 1 - max_c P(y=c|x)`
- Modes: `rank` (AUROC/AUPR) and `oracle` (best-F1 threshold on test)
- Purpose: quantify how much OpenMax's Weibull recalibration improves over a raw-softmax-confidence baseline
- Output: `results/eval/msp_eval.csv`

### 9.3 Multi-Class Evaluation

**Script**: `scripts/eval/eval_openset_mc.py`

- Loads per-fold multi-class CMs (`cm_hardcoded.csv` / `cm_oracle.csv`), aggregates unknown-species rows into a single 'unknown' class
- Produces (K+1) × (K+1) square confusion matrix per fold + a per-model **concat CM** (summed across folds — avoids averaging-of-averages)
- Reports per-class precision, recall, F1, support for every known species + unknown
- Aggregate metrics: accuracy, known_accuracy, macro_f1, weighted_f1
- Outputs: `results/eval/openset_mc_eval.csv`, `results/eval/openset_mc_eval_per_class.csv`, plus per-fold `cm_<mode>_norm.csv` and per-model `results/<model>/cm_<mode>_concat.csv` / `cm_<mode>_concat_norm.csv`

### 9.4 Row-Normalised Multi-Class Evaluation

**Script**: `scripts/eval/eval_openset_mc_norm.py`

- Same CM inputs as §9.3, but computes precision/recall/F1 from the **row-normalised** CM (each cell = fraction of the true class) instead of raw counts
- Weighted F1 is omitted (reduces to macro F1 under row normalisation)
- Outputs (note: **not** under `results/eval/`): `results/openset_mc_eval_norm.csv`, `results/openset_mc_eval_norm_per_class.csv`, plus `results/<model>/fold<n>/cm_<mode>_norm.csv`

### 9.5 Per-Genus Breakdown

**Script**: `scripts/eval/openset_per_genus.py`

- Motivation: the unknown-test split is dominated by Anopheles (~49%), so pooled unknown-detection recall can hide much weaker performance on other genera
- Extracts genus from the `Id` path for unknown samples, and from `Genus_Name` (via the master CSV) for known samples
- Computes per-genus precision/recall/F1 for unknown detection at the hardcoded or oracle threshold
- Pure numpy/csv (no pandas/sklearn) — can run outside the `vision` conda env
- Output: `results/eval/openset_per_genus.csv`, `results/eval/openset_per_genus_summary.csv`

### 9.6 Summary Table

**Script**: `scripts/eval/eval_summary.py`

- Collates all three regimes into one table: closed-set (accuracy, macro F1), novelty detection (AUROC, AUPR, OSCR AUC, F1/precision/recall at hardcoded threshold), open-set (accuracy, macro F1)
- Also saves pooled, row-normalised closed-set confusion-matrix figures per model (`results/eval/<model>_closed_set_cm.pdf`)
- Output: `results/eval/eval_summary.csv`

### 9.7 Confusion Matrix Figures

**Script**: `scripts/eval/plot_openset_cm.py`

- **Closed-set**: pools `predictions.csv` test-split rows across folds, plots a combined 2×2 grid (`results/figure/closedset_cm_all_models_raw.png` / `_norm.png`)
- **Open-set**: loads per-model concat CMs from §9.3, plots per-model/mode raw + row-normalised figures
- Species names abbreviated (e.g., `Ae. aegypti`, `Cx. pipiens s.l./torrentium`)
- Output: `results/figure/<model>_<mode>_raw.png`, `results/figure/<model>_<mode>_norm.png`

---

## 10. Script Reference

| Script | Purpose | Input | Output |
|--------|---------|-------|--------|
| `scripts/inference/bg_rmv.py` | Batch background removal | `data/Culicidae_orig/*.tiff` | `data/Culicidae/*.png` |
| `scripts/inference/predict_all.py` | Closed-set inference | Checkpoints + CSV | `results/<model>/fold<n>/predictions.csv` |
| `scripts/inference/openmax_score_all.py` | OpenMax scoring | Checkpoints + CSV | `results/<model>/fold<n>/openmax_scores.csv` |
| `scripts/eval/eval_openset.py` | OpenMax eval (rank/hardcoded/oracle) | `openmax_scores.csv` | `results/eval/openset_eval.csv`, per-fold CMs, ROC/OSCR plots |
| `scripts/eval/eval_msp_baseline.py` | MSP baseline eval | `predictions.csv` | `results/eval/msp_eval.csv` |
| `scripts/eval/eval_openset_mc.py` | Multi-class CM metrics | Per-fold CMs | `results/eval/openset_mc_eval.csv`, concat CMs |
| `scripts/eval/eval_openset_mc_norm.py` | Row-normalised CM metrics | Per-fold CMs | `results/openset_mc_eval_norm.csv` |
| `scripts/eval/openset_per_genus.py` | Per-genus unknown detection | `openmax_scores.csv` + master CSV | `results/eval/openset_per_genus.csv` |
| `scripts/eval/eval_summary.py` | Unified summary | All previous results | `results/eval/eval_summary.csv` |
| `scripts/eval/plot_openset_cm.py` | CM figures | `predictions.csv` + concat CMs | `results/figure/*.png` |

### Relationship between eval scripts

```
scripts/inference/openmax_score_all.py
    └── openmax_scores.csv (per model/fold)
            │
            ├── scripts/eval/eval_openset.py ──→ cm_<mode>.csv (per fold) + rank AUROC/AUPR/OSCR
            │       ├── scripts/eval/eval_openset_mc.py ──→ concat CMs + metrics
            │       │       └── scripts/eval/eval_openset_mc_norm.py ──→ normalised CMs
            │       ├── scripts/eval/plot_openset_cm.py ──→ figures
            │       └── scripts/eval/openset_per_genus.py ──→ per-genus metrics
            │
            └── scripts/eval/eval_msp_baseline.py (independent baseline, uses predictions.csv)

scripts/inference/predict_all.py
    └── predictions.csv (per model/fold)

scripts/eval/eval_summary.py ── combines predictions.csv + openset_eval.csv + openset_mc_eval.csv
```

---

## 11. Results

### Best Reported Performance (5-fold CV, mean ± std)

From `results/eval/eval_summary.csv`:

#### Closed-Set (Known-Species Classification)

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| EfficientNet | 97.00% ± 0.56% | 95.29% ± 0.80% |
| DINOv2 | 96.70% ± 0.41% | 94.88% ± 0.64% |
| Xception | 96.06% ± 0.60% | 94.07% ± 1.05% |
| Swin-B | 95.91% ± 0.36% | 93.88% ± 0.83% |

#### Novelty Detection (Binary Known/Unknown, hardcoded threshold)

| Model | AUROC | AUPR | F1 (Unknown) | Precision | Recall |
|-------|-------|------|-------------|-----------|--------|
| Xception | 0.926 ± 0.008 | 0.823 ± 0.012 | 0.784 ± 0.012 | 0.796 ± 0.012 | 0.773 ± 0.023 |
| EfficientNet | 0.926 ± 0.002 | 0.786 ± 0.009 | 0.793 ± 0.007 | 0.765 ± 0.011 | 0.824 ± 0.012 |
| Swin-B | 0.907 ± 0.006 | 0.809 ± 0.014 | 0.778 ± 0.003 | 0.763 ± 0.008 | 0.794 ± 0.008 |
| DINOv2 | 0.893 ± 0.009 | 0.740 ± 0.017 | 0.705 ± 0.017 | 0.801 ± 0.010 | 0.630 ± 0.030 |

#### Open-Set (K+1)-Class Recognition (hardcoded threshold)

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| EfficientNet | 58.79% ± 0.19% | 56.16% ± 1.19% |
| DINOv2 | 58.68% ± 0.36% | 57.83% ± 0.68% |
| Xception | 58.52% ± 0.24% | 56.73% ± 0.69% |
| Swin-B | 58.24% ± 0.27% | 55.28% ± 1.01% |

#### Key Finding
Xception and EfficientNet lead novelty detection (AUROC ≈0.926 for both); Xception's precision/AUPR edge means its unknown alarms are more reliable when raised, while EfficientNet trades precision for higher recall. DINOv2 has the best open-set macro F1 despite the lowest AUROC/AUPR, suggesting better-calibrated per-class boundaries once a sample is accepted as known. Open-set (K+1)-class accuracy sits far below the closed-set numbers (~58% vs ~96%) — expected, since every misclassified known-vs-unknown call now also has to land on the exact right species.

> Pulled directly from the current [`results/eval/eval_summary.csv`](../results/eval/eval_summary.csv) on 2026-08-26. Re-run `scripts/eval/eval_summary.py` after any model/threshold change — treat this table as a snapshot, not a guarantee of what a fresh run will produce.
>
> **Caveat on `results/` consistency**: the checked-in `results/` tree is a mix of artifacts from different partial runs, not one coherent full run. For example, `results/eval/openset_mc_eval.csv` and `results/eval/openset_per_genus_summary.csv` currently only contain **fold 0** / **dinov2** data respectively, even though `eval_summary.csv` (read above) reflects a fuller 5-fold run for all four models. Don't assume every CSV under `results/` is current or mutually consistent — check `git log` / file timestamps, or just re-run the pipeline, before citing a number from disk.

### Dataset Composition

#### Known Test (23 species across 5 genera; ~2,750–2,840 samples per fold after merging `tune`→`test`)

Verified directly against `data/wings_AllFolds.csv` fold 0 (2,837 samples: aedes 1668, culex 943, anopheles 178, culiseta 28, coquillettidia 20):

| Genus | Share (fold 0) | Species |
|-------|-----------------|---------|
| Aedes | 58.8% | aegypti, albopictus, japonicus, koreicus, communis-punctor-pair, vexans, annulipes-group, cinereus-geminus-pair, sticticus, rusticus, cataphylla |
| Culex | 33.2% | pipiens-torrentium, tritaeniorhynchus, torrentium, vishnui-group, quinquefasciatus, modestus |
| Anopheles | 6.3% | messeae, stephensi, maculipennis, claviger-petragnani-pair |
| Culiseta | 1.0% | morsitans-fumipennis-pair |
| Coquillettidia | 0.7% | richiardii |

Per-fold counts vary slightly (2,749–2,837 known samples across folds 0–4) since the 5-fold CV reassigns each of the 14,886 unique specimens to a different train/val/test role per fold, but the species/genus composition and rough proportions are stable across folds.

#### Unknown Test (1,004 samples across 9 genera)
All samples labeled `Species_Name='unknown'` in CSV. Genus extracted from `Id` path.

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

**As currently checked in**, `results/eval/openset_per_genus_summary.csv` only has fresh data for **DINOv2** (hardcoded threshold; support columns below are summed across 5 folds, so ~5× the single-fold counts in the Unknown Test table above):

| Genus | Support (5-fold sum) | DINOv2 F1 |
|-------|----------------------|-----------|
| Anopheles | 2450 | 0.800 ± 0.020 |
| Culiseta | 250 | 0.930 ± 0.014 |
| Coquillettidia | 310 | 0.861 ± 0.042 |
| Armigeres | 385 | 0.741 ± 0.024 |
| Mansonia | 45 | 0.794 ± 0.083 |
| Toxorhynchites | 5 | 1.000 ± 0.000 |
| Aedes | 820 | 0.478 ± 0.059 |
| Culex | 750 | 0.492 ± 0.017 |
| Uranotaenia | 5 | 0.600 ± 0.490 |
| **Pooled** | **1004 (per-fold avg)** | **0.705** (matches `nd_f1` for dinov2 in §11 above) |

Key finding (still holds even with only one model's current numbers): **pooled recall/F1 is misleadingly high** because Anopheles (~49% of unknowns) is both the largest and easiest genus to detect. DINOv2's per-genus F1 on Aedes (0.478) and Culex (0.492) — the two most epidemiologically important genera — sits well below its pooled F1 (0.705).

> A prior full run (all four models) found Xception strongest on minor genera and EfficientNet's pooled advantage largely driven by Anopheles, but those per-model numbers are **not currently backed by files on disk** — only DINOv2's `openset_per_genus_summary.csv` rows are present in the current `results/` snapshot. Re-run `scripts/eval/openset_per_genus.py --models xception swin_b efficient` (after regenerating their `openmax_scores.csv`) to refresh the full cross-model comparison before relying on it.

### Results Directory Structure

```
results/
├── dinov2/fold{0-4}/
│   ├── predictions.csv          # Closed-set predictions
│   ├── openmax_scores.csv       # OpenMax probability scores
│   ├── cm_hardcoded.csv         # Multi-class CM (hardcoded threshold)
│   ├── cm_hardcoded_norm.csv    # Row-normalised version
│   ├── cm_oracle.csv            # Multi-class CM (oracle threshold)
│   ├── cm_oracle_norm.csv       # Row-normalised version
│   └── species_to_idx.json      # Species → index mapping
├── xception/fold{0-4}/          # Same structure
├── swin_b/fold{0-4}/            # Same structure
├── efficient/fold{0-4}/         # Same structure
├── <model>/cm_hardcoded_concat.csv       # Summed CM across folds (per model, from eval_openset_mc.py)
├── <model>/cm_hardcoded_concat_norm.csv  # Row-normalised summed CM
├── <model>/cm_oracle_concat.csv
├── <model>/cm_oracle_concat_norm.csv
├── figure/                      # Confusion matrix plots
│   ├── closedset_cm_all_models_raw.png / _norm.png
│   ├── <model>_hardcoded_raw.png / _norm.png
│   └── <model>_oracle_raw.png / _norm.png
├── eval/
│   ├── openset_eval.csv             # Per-fold binary + rank metrics (rank/hardcoded/oracle)
│   ├── msp_eval.csv                 # MSP baseline metrics
│   ├── openset_mc_eval.csv          # Per-fold + concat multi-class aggregate metrics
│   ├── openset_mc_eval_per_class.csv# Per-class precision/recall/F1/support
│   ├── eval_summary.csv             # Unified summary table
│   ├── openset_per_genus.csv        # Per-genus Unknown metrics
│   ├── openset_per_genus_summary.csv# Per-genus summary (mean ± std)
│   ├── roc_comparison.tiff          # Mean ROC curves across models
│   └── oscr_comparison.tiff         # Mean OSCR curves across models
├── openset_mc_eval_norm.csv         # Row-normalised CM metrics (eval_openset_mc_norm.py; NOT under eval/)
└── openset_mc_eval_norm_per_class.csv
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
| `libmr` | Weibull EVT (vendored, `libMR/`, tracked in git — installed via `-e ./libMR`) |
| `rembg` | Background removal |
| `easydict` | `EasyDict` config object used throughout `configs/wing_config.py` and stubbed in the inference scripts |
| `scikit-image` | CLAHE, image processing |
| `scikit-learn` | Metrics (ROC, PR, F1) |
| `matplotlib` | Plots |
| `pillow` | Image I/O |
| `pandas` | Data management |
| `opencv-python` | Image loading |
| `torchmetrics` | `MulticlassF1Score` in `dinov2_pl.py` / `xception_pl_old.py` / `swin_b_pl.py` — required at import time by `predict_all.py` / `openmax_score_all.py` |
| `scipy` | `scipy.spatial.distance` in `src/openmax/openmax_utils.py` (eucos distance) |
| `tqdm` | Progress bars in `predict_all.py` / `openmax_score_all.py` |
| `open_clip` | CLIP model (optional, `hca_clip.py` only) |

### Environment Setup

Two ways to reproduce an environment, in order of preference:

**1. Exact pin (`requirements.txt`)** — a full `pip freeze` lock (136 packages) from a working Linux/WSL setup, checked in as-is. Installs everything in one command, including the vendored `libMR`/`libmr` package via a relative editable install (`-e ./libMR`):

```bash
conda create -n vision python=3.10
conda activate vision
pip install -r requirements.txt
```

> **CUDA pin**: `requirements.txt` starts with `--extra-index-url https://download.pytorch.org/whl/cu130` and pins `torch==2.12.0+cu130` / `torchvision==0.27.0+cu130` — it assumes **CUDA 13.0**. On a different CUDA version (or CPU-only), edit that index URL and the `torch`/`torchvision` lines, or use the manual install below instead.
>
> **`environment.yml`** is the equivalent `conda env export` snapshot from the same machine (Python 3.14, linux-64 conda builds) — useful as a reference for the full conda+pip closure, but not portable across OSes as-is.

**2. Manual / flexible install** — for a non-CUDA-13, non-Linux, or otherwise custom setup, install by purpose instead of exact pin:

```bash
# Conda environment
conda create -n vision python=3.10
conda activate vision

# Core ML stack (pick the CUDA/CPU wheel index that matches your machine)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install pytorch-lightning timm transformers torchmetrics

# Data & image processing
pip install pandas numpy matplotlib scikit-learn scikit-image pillow opencv-python scipy tqdm easydict

# Augmentation
pip install albumentations

# Background removal
pip install rembg

# Weibull EVT (build from vendored source)
pip install -e libMR/

# Notebooks
pip install jupyter ipykernel
```

### Running Inference

```bash
# Closed-set + OpenMax + Evaluation (full pipeline, from repo root)
python scripts/inference/predict_all.py
python scripts/inference/openmax_score_all.py
python scripts/eval/eval_openset.py
python scripts/eval/eval_msp_baseline.py
python scripts/eval/eval_openset_mc.py
python scripts/eval/eval_openset_mc_norm.py
python scripts/eval/openset_per_genus.py
python scripts/eval/eval_summary.py
python scripts/eval/plot_openset_cm.py
```

### Optional Packages

- `timm` — required for Swin-B inference (skipped with a warning if missing)
- `scikit-image` — required for CLAHE preprocessing (falls back to PIL global equalization)
- `open_clip` — only needed for the CLIP model
