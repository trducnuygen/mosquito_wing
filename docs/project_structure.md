---
name: project-structure
description: "Full repo layout, key files, and architecture of the mosquito wing species classification project (open-set recognition with DINOv2 / Swin-B / Xception + OpenMax)"
metadata: 
  node_type: memory
  type: project
  originSessionId: 905eeeb7-879b-46c9-a816-fb94cc920803
---

# Mosquito Wing Species Classification

**Purpose**: Fine-grained classification of mosquito wing images across ~100+ species under the family Culicidae. Supports both closed-set (standard classification) and open-set recognition (rejection of unknown species via OpenMax + Weibull EVT).

**Stack**: PyTorch Lightning · Albumentations · timm · HuggingFace Transformers · libMR (Weibull) · rembg (background removal)

---

## Top-Level Layout

```
mosquito_wing/
  configs/
    wing_config.py            # Central EasyDict config (model, hyperparams, data paths)

  src/
    model/                    # PyTorch Lightning model modules
    openmax/                  # Open-set recognition (OpenMax + Weibull EVT)
    utils/                    # Data loading, augmentation, losses, plotting

  scripts/                    # Runnable, argparse-driven scripts (run from repo root)
    inference/
      predict_all.py          # Step 1: closed-set inference (all models/folds)
      openmax_score_all.py    # Step 2: Weibull fit + OpenMax scoring
      bg_rmv.py                # Background removal (rembg, TIFF→PNG)
    eval/
      common.py                # Shared path constants, split-merge, metrics, printing
      eval_openset.py          # OpenMax eval: rank / hardcoded / oracle
      eval_msp_baseline.py     # Max-Softmax-Probability baseline
      eval_openset_mc.py       # Multi-class CM metrics + per-model concat CMs
      eval_openset_mc_norm.py  # Row-normalised CM metrics
      eval_summary.py          # Unified summary across all regimes
      openset_per_genus.py     # Per-genus unknown-detection breakdown
      plot_openset_cm.py       # Confusion matrix figures
    tuning/                    # OpenMax hyperparameter tuning scratch scripts

  mosquito/
    wings_AllFolds.csv        # Legacy copy of the master dataset CSV
    wing/                     # Raw image dataset (PNG, transparent BG)
      Culicidae/              # Organised by genus → species
        aedes/…               # 20+ aedes species
        anopheles/…           # 18+ anopheles species
        armigeres/…           # 4 species
        coquillettidia/…      # 4 species
        culex/…               # 16+ culex species
        culiseta/…            # 3 species
        mansonia/…            # 2 species
        toxorhynchites/…      # 1 species
        uranotaenia/…         # 1 species

  data/
    wings_AllFolds.csv        # Master dataset CSV (current source used by scripts)
    africa.csv / asia.csv / europe.csv  # Regional subsets

  checkpoints/                # Saved model weights (5 folds × 4 architectures)
    dinov2_no-frozen_CLS-GAP_wing_fold{0-4}/  # DINOv2 .ckpt files
    efficient/                                 # EfficientNet .pth files (fold0-4)
    swin_b_wing_fold{0-4}/                    # Swin-B .ckpt files
    xception_wing_fold{0-4}/                  # Xception .ckpt files

  weibull_models/             # Cached Weibull models (.pkl), one per model/fold/hyperparam key

  results/                    # All inference & evaluation outputs
    <model>/fold{0-4}/         # predictions.csv, openmax_scores.csv, cm_*.csv
    figure/                    # Confusion matrix figures
    eval/                      # Aggregate evaluation CSVs

  libMR/                      # libMR C++/Python library (Weibull EVT, vendored, tracked in git)

  notebooks/                  # Experiment notebooks
    xception_wing.ipynb       # Xception training/eval
    swin_wing.ipynb           # Swin-B training/eval
    dino_wing.ipynb           # DINOv2 training/eval
    efficientNet_wing.ipynb   # EfficientNet training/eval
    tune_openmax.ipynb        # OpenMax hyperparameter/threshold tuning
    Visualization_Xception.ipynb  # Grad-CAM / feature visualization

  docs/
    REPO_GUIDE.md             # Full technical reference
    RUN_EXPERIMENTS.md        # Quick-start pipeline guide
    SESSION_NOTES.md          # Working notes from a past pairing session
    project_structure.md      # This file
    changelog.txt             # Per-run experiment log

  requirements.txt            # Full pip-freeze lock (CUDA 13.0); includes `-e ./libMR`
  environment.yml             # Matching `conda env export` snapshot (Linux/WSL)
  README.md
```

See [`REPO_GUIDE.md`](REPO_GUIDE.md) for the fully detailed layout, script reference, and evaluation-pipeline documentation — this file is a condensed summary.

---

## configs/wing_config.py

Central `EasyDict` config used by all model modules and data loaders.

Key fields:
- `config.fold` — active cross-validation fold (0–4)
- `config.model_name` — `"xception"` | `"swin_b"` | `"dinov2"` | `"clip"`
- `config.data_path` — prefix prepended to each image path in the CSV
- `config.imsize` — input resolution (299 for Xception, 224 for others)
- `config.batch_size`, `config.epochs`, `config.lr`, `config.weight_decay`
- `config.loss_dict` — weighted loss registry, e.g. `{"FocalLoss": {weight, mag_scale, gamma}}`
- `config.blend_params` — CutMix / patch blending params
- `config.mixup` — mixup alpha (0.4)
- Optimizer-specific params differ per model (AdamW everywhere; cosine/one-cycle LR schedule)

---

## src/model/

### `xception.py`
Custom Xception architecture (DeepLab-lineage). Used as the baseline closed-set classifier.

### `xception_pl.py` — `XceptionLightningModule`
- Wraps `Xception` in PyTorch Lightning
- Loss: `MosLoss` (configurable via `loss_dict`, defaults to `FocalLoss`)
- Optimizer: AdamW; LR scheduler: CosineAnnealingLR (via standalone `on_fit_start` / `on_train_epoch_end` functions defined outside the class — note: these are module-level functions, not methods)
- Metrics: macro F1 (torchmetrics), epoch-level unified logging

### `xception_3ch.py`
3-channel variant of Xception (minor architecture tweak).

### `xception_pl_old.py`
Legacy version — still the one actually imported by `scripts/inference/predict_all.py` and `openmax_score_all.py` for checkpoint loading.

### `swin_b_pl.py` — `SWINLightningModule`
- Backbone: `swin_base_patch4_window7_224` via `timm.create_model`
- Loss: CE or `MosLoss`
- Optimizer: AdamW with `set_weight_decay` helper (skips biases/norms)
- LR scheduler: `timm.scheduler.cosine_lr.CosineLRScheduler` (step-level, warmup)
- Grad clipping: `max_norm=1.0`

### `dinov2_pl.py` — `DINOv2LightningModule` + `DinoClassifier`
- Backbone: `facebook/dinov2-base` (HuggingFace `AutoModel`)
- Head: CLS token + GAP over patch tokens concatenated → linear head (`2×hidden_dim → num_classes`)
- Optional partial freeze via `freeze_backbone(model, unfreeze_last_n=N)`
- Loss: CE with label_smoothing=0.1 or `MosLoss`
- Optimizer: AdamW with separate backbone/head LRs (`lr_backbone=1e-5`, `lr_head=1e-3`)
- LR scheduler: `get_cosine_schedule_with_warmup` (step-level)
- Grad clipping: `max_norm=1.0`

### `hca_clip.py` — `MosquitoClassifier`
- Backbone: CLIP (`ViT-L-14` or other) via `open_clip` (`CLIPClassifier`)
- Optional EMA (`decay=0.995`)
- Loss: CE, F1-loss, or CE+F1
- LR: linear warmup schedule
- Not the primary model; kept as an alternative

---

## src/openmax/

### `evt_fitting.py` — `weibull_tail_fitting`
Fits a Weibull distribution to the tail of per-class activation distances using `libmr.MR.fit_high`. Returns `{mean, weibull_model}` per class.

### `openmax.py` — `OpenMaxClassifier` / `OpenMaxModel`
Two nearly identical classes (one loads from checkpoint path, one accepts a pre-built model).

**Fit phase** (`create_model`):
1. Run forward pass on training data
2. Collect correctly-classified logits per class
3. Compute per-class mean activation vector + eucos distances
4. Fit Weibull tail per class → saved to `weibull_models/weibull_model_{fold}.pkl`

**Inference** (`compute_openmax` / `recalibrate_scores`):
- Rank logits; assign alpha weights to top-`alpha_rank` classes
- For each class: compute eucos distance to class mean → Weibull w-score → scale logit by `(1 - wscore × alpha_weight)`
- Compute unknown probability `prob_u` from residual mass
- Threshold selection: maximise F1 on PR curve

Key params: `alpha_rank=4`, `tailsize=20`, `threshold=0.1`

### `openmax_utils.py`
Distance helpers (`compute_distance`, `compute_distance_dict` — eucos = euclidean/200 + cosine), ROC/PR curve computation, label binarization, prediction extraction.

---

## src/utils/

### `dataloader.py`

**`MosDataset`** (primary dataset class):
- Reads from a pandas DataFrame with columns: `Id` (path), `Species` (int), optional `Genus`
- `make_square` — pads rectangular images to square using edge colors or `pad.jpg`
- `mixup_loader` — standard mixup (random λ blend of two images + labels)
- Optional preload, one-hot labels, genus multi-task labels
- Albumentations pipeline via `alb_transform_train` / `alb_transform_test`

**`MosquitoCSVSet`** (alternative dataset):
- Reads `Id`, `Split`, `Species_Name` columns
- Maps string species names to integer indices dynamically

**`get_data_loaders`** / **`get_test_loader`** / **`get_data_loaders_from_csv`** — standard DataLoader factory functions. Test loader adds 1 to `num_species` for the unknown class slot.

### `data_prep.py`

**`CustomDataset`** (DINOv2/EfficientNet pipeline):
- CLAHE preprocessing (grayscale → adaptive histogram equalization → median filter)
- Pad-and-resize with black border (`pad_and_resize2`)
- Color augmentations via Albumentations (ISO noise, Planckian jitter, defocus, blur, etc.)
- Geo augmentations via torchvision (zoom-out, flip, rotation)
- Open-set label encoding: unknown species mapped to index `K` (num known classes)
- Balanced sampler via `compute_sample_weight('balanced', ...)`

`get_dataloaders(train_df, val_df, test_df, batch_size)` — builds all three splits with `WeightedRandomSampler` for training.

### `data_prep_efficientNet.py`
EfficientNet-specific variant of data preparation (similar structure to `data_prep.py`).

### `preprocessing.py`
Albumentations and torchvision transform factories:
- `alb_transform_train(imsize, p)` — Presize (random crop-zoom) → Resize → RandomRotate90 → Flip → Transpose → ShiftScaleRotate → ToTensorV2
- `alb_transform_test(imsize)` — Resize → ToTensorV2
- Normalization: CLIP mean/std `([0.481, 0.458, 0.408], [0.269, 0.261, 0.276])`
- Custom albumentations transforms: `Presize` (random zoom crop), `SaltAndPepper`

### `imaging.py`
Image preprocessing utilities:
- `remove_bg_and_rotate(image)` — rembg background removal + auto-rotation via region props (major axis orientation)
- `CLAHE_transform2` — grayscale CLAHE + median filter → float32 tensor
- `pad_and_resize(image, im_size)` / `pad_and_resize2(image, im_size)` — zero-pad to square then resize; v2 handles CHW tensors natively
- `image_preprocessing_pipeline(file_path)` — full pipeline: load → bg remove + rotate → pad/resize → tensor

### `losses.py`

**`MosLoss`** — composite weighted loss container. Reads `config.loss_dict` to build a list of loss functions with per-loss weights and magnitude scales. Handles one-hot and integer label targets.

**`FocalLoss(gamma, reduction)`** — standard focal loss supporting both integer class indices and one-hot float targets.

### `misc.py`
Utility functions: `label_gen_np/tensor`, `get_class_map`, `save_pred` (writes prediction CSV), `get_top_preds`, `log_metrics` (matplotlib training curve plots), `cosine_annealing_lr`.

### `plot_cm.py`
`plot_pretty_blue_confusion_matrix` — sklearn confusion matrix with per-class precision/recall printout and annotated heatmap.

### `ranger.py`
Ranger optimizer (RAdam + LookAhead). Available but not the default in current configs.

---

## libMR/ (vendored)

C++/Cython library for Weibull-based MetaRecognition (open-set scoring). Used exclusively by `src/openmax/evt_fitting.py` via `import libmr`.

Key API: `libmr.MR().fit_high(tail_data, n)` → fitted Weibull; `.w_score(x)` → probability sample is an inlier.

Tracked directly in this repo (not a submodule). Installed automatically by `pip install -r requirements.txt` (which includes `-e ./libMR`), or manually via `pip install -e libMR/`.

---

## Dataset

**`data/wings_AllFolds.csv`** (also duplicated at `mosquito/wings_AllFolds.csv`) — master CSV. Columns include:
- `Id` — relative image path (prefixed by `mosquito/wing` at inference time)
- `Split` — `train` / `val` / `test` / `tune` / `unknown_test` / `unknown_tune` (eval scripts merge `tune`→`test` and `unknown_tune`→`unknown_test`)
- `Species` — integer class label
- `Species_Name` — string species name (genus + species)
- `Genus_Name` — string genus label (used for per-genus breakdowns)
- `Fold` — fold assignment (0–4) for 5-fold CV

Image data lives in `mosquito/wing/Culicidae/<genus>/<species>/`.

---

## scripts/inference/bg_rmv.py

Standalone script: walks `data/Culicidae_orig/`, applies `rembg.remove` to all `.tiff`/`.tif` files, saves PNG with transparent background to `data/Culicidae/` preserving directory structure.

## scripts/inference/predict_all.py & openmax_score_all.py

Argparse-driven closed-set inference and OpenMax scoring for all models/folds — run from the repo root. See [`REPO_GUIDE.md`](REPO_GUIDE.md) §8 for the full pipeline and output formats.

## scripts/eval/

Evaluation scripts operating on `predictions.csv` / `openmax_scores.csv`: rank/hardcoded/oracle OpenMax metrics, an MSP baseline, multi-class confusion-matrix metrics (raw and row-normalised), per-genus breakdowns, a unified summary table, and confusion-matrix figures. See [`REPO_GUIDE.md`](REPO_GUIDE.md) §9–§10 for details on each script.

---

## Checkpoints

5-fold cross-validation, 4 architectures:

| Architecture | Format | Folder | Checkpoint filename |
|---|---|---|---|
| DINOv2 | `.ckpt` (Lightning) | `dinov2_no-frozen_CLS-GAP_wing_fold{n}/` | `dinov2-{epoch}-{val_f1}.ckpt` |
| Xception | `.ckpt` (Lightning) | `xception_wing_fold{n}/` | `xception-{epoch}-{val_f1}.ckpt` |
| Swin-B | `.ckpt` (Lightning) | `swin_b_wing_fold{n}/` | `swin_b-{epoch}-{val_f1}.ckpt` |
| EfficientNet | `.pth` (raw state dict) | `efficient/` | `cnn_weight_fold{n}.pth` |

Best reported val F1 (DINOv2, fold3): **0.9671**
