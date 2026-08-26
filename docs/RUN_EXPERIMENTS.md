# Mosquito Wing OSR — How to Run Experiments

Quick-start guide for running the complete open-set species classification pipeline.

## Directory Layout

```
mosquito_wing/
├── data/                          # All data files
│   └── wings_AllFolds.csv         # Master dataset CSV
│
├── src/                           # Source code (library modules)
│   ├── model/                     # PyTorch Lightning models
│   ├── openmax/                   # OpenMax + Weibull EVT
│   └── utils/                     # Data loading, losses, preprocessing
│
├── scripts/                       # Runnable scripts
│   ├── inference/                 # Step 1–2: generate predictions + scores
│   │   ├── predict_all.py        # Closed-set inference
│   │   ├── openmax_score_all.py  # OpenMax scoring (Weibull fit + inference)
│   │   └── bg_rmv.py             # Background removal preprocessing
│   └── eval/                      # Step 3: evaluation
│       ├── common.py             # Shared utilities (metrics, merge, paths)
│       ├── eval_openset.py       # OpenMax evaluation (rank/hardcoded/oracle)
│       ├── eval_msp_baseline.py  # MSP baseline comparison
│       ├── eval_openset_mc.py    # Multi-class confusion matrix metrics
│       ├── eval_openset_mc_norm.py # Row-normalised CM metrics
│       ├── eval_summary.py       # Unified summary table
│       ├── openset_per_genus.py  # Per-genus unknown-detection breakdown
│       └── plot_openset_cm.py    # Confusion matrix figures
│
├── notebooks/                     # Training notebooks
│   ├── xception_wing.ipynb
│   ├── swin_wing.ipynb
│   ├── dino_wing.ipynb
│   ├── efficientNet_wing.ipynb
│   └── Visualization_Xception.ipynb
│
├── configs/                       # Model configuration
│   └── wing_config.py
│
├── checkpoints/                   # Trained model weights
├── weibull_models/                # Cached Weibull EVT parameters
├── libMR/                         # Vendored Weibull library (tracked in git, installed via `-e ./libMR`)
├── results/                       # All outputs (auto-created)
│   ├── eval/                      # Aggregate evaluation CSVs
│   ├── figure/                    # Confusion matrix plots
│   └── <model>/fold<n>/          # Per-fold predictions + scores + CMs
│
├── docs/                          # Reference documentation
│   ├── REPO_GUIDE.md              # Full technical reference
│   ├── RUN_EXPERIMENTS.md         # This file
│   ├── SESSION_NOTES.md           # Working notes from a past pairing session
│   └── project_structure.md       # Condensed structure summary
│
├── requirements.txt                # Full pip-freeze lock (CUDA 13.0); includes `-e ./libMR`
├── environment.yml                 # Matching `conda env export` snapshot (Linux/WSL)
└── README.md
```

## Environment Setup

### Prerequisites

- Python 3.10+
- [libMR](libMR/) (vendored, tracked in git — installed automatically via `requirements.txt`)

### Install

**Fast path** — `requirements.txt` is a full pip-freeze lock that installs everything, including `libMR`, in one command. It assumes **CUDA 13.0** (see the `--extra-index-url` at the top of the file):

```bash
conda create -n vision python=3.10
conda activate vision
pip install -r requirements.txt
```

**Manual path** — for a different CUDA version, CPU-only, or non-Linux setup:

```bash
# Create conda environment
conda create -n vision python=3.10
conda activate vision

# PyTorch (pick the CUDA/CPU wheel index that matches your machine)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Core dependencies
pip install pytorch-lightning timm transformers torchmetrics
pip install pandas numpy matplotlib scikit-learn scikit-image pillow opencv-python scipy tqdm easydict
pip install albumentations rembg

# Vendored Weibull EVT library
pip install -e libMR/
```

## Pipeline Overview

```
┌─────────────────────────────────────────────────────────────┐
│  TRAINING (notebooks/, one-time)                            │
│  xception_wing.ipynb / swin_wing.ipynb / dino_wing.ipynb   │
│  → checkpoints/<model>_fold{n}/                             │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 1 — Closed-set inference                              │
│  python scripts/inference/predict_all.py                    │
│  → results/<model>/fold<n>/predictions.csv                  │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 2 — OpenMax scoring                                   │
│  python scripts/inference/openmax_score_all.py              │
│  → results/<model>/fold<n>/openmax_scores.csv               │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  STEP 3 — Evaluation                                        │
│                                                             │
│  python scripts/eval/eval_openset.py                        │
│  → results/eval/openset_eval.csv (rank/hardcoded/oracle)    │
│                                                             │
│  python scripts/eval/eval_msp_baseline.py                   │
│  → results/eval/msp_eval.csv                                │
│                                                             │
│  python scripts/eval/eval_openset_mc.py                     │
│  → results/eval/openset_mc_eval.csv                         │
│                                                             │
│  python scripts/eval/eval_openset_mc_norm.py                │
│  → results/openset_mc_eval_norm.csv                         │
│                                                             │
│  python scripts/eval/openset_per_genus.py                   │
│  → results/eval/openset_per_genus.csv                       │
│                                                             │
│  python scripts/eval/eval_summary.py                        │
│  → results/eval/eval_summary.csv                            │
│                                                             │
│  python scripts/eval/plot_openset_cm.py                     │
│  → results/figure/*.png                                     │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start — Full Pipeline

All scripts are run from the **repo root** (`mosquito_wing/`).

> **Environment:** conda with the `vision` environment is in WSL. Use `conda run -n vision python <script>` from WSL, or activate first with `conda activate vision`. Scripts using only `csv` + `numpy` (like `openset_per_genus.py`) can also run from Windows PowerShell with a standard Python install.

```bash
# Activate environment
conda activate vision

# Step 1: Closed-set predictions (~10 min/model)
python scripts/inference/predict_all.py

# Step 2: OpenMax scores (~15 min/model, first run fits Weibull)
python scripts/inference/openmax_score_all.py

# Step 3: Evaluation
python scripts/eval/eval_openset.py                     # OpenMax (rank + hardcoded + oracle)
python scripts/eval/eval_msp_baseline.py                 # MSP baseline (rank + oracle)
python scripts/eval/eval_openset_mc.py                   # Multi-class CM metrics
python scripts/eval/eval_openset_mc_norm.py              # Row-normalised CM
python scripts/eval/openset_per_genus.py                 # Per-genus breakdown
python scripts/eval/eval_summary.py                      # Unified summary table
python scripts/eval/plot_openset_cm.py                   # CM figures
```

### Run on a subset

```bash
# Single model, single fold
python scripts/inference/predict_all.py --models dinov2 --folds 0
python scripts/inference/openmax_score_all.py --models dinov2 --folds 0
python scripts/eval/eval_openset.py --models dinov2 --folds 0
```

### Evaluation modes

```bash
# Rank-only (fast, no threshold needed)
python scripts/eval/eval_openset.py --modes rank

# Oracle (upper-bound F1, for baseline comparison)
python scripts/eval/eval_msp_baseline.py --modes oracle

# All modes
python scripts/eval/eval_openset.py --modes rank hardcoded oracle
```

## Key Results

After running the full pipeline, the most important output files are:

| File | Content |
|------|---------|
| `results/eval/openset_eval.csv` | OpenMax AUROC/AUPR + hardcoded + oracle per fold |
| `results/eval/msp_eval.csv` | MSP baseline AUROC/AUPR + oracle per fold |
| `results/eval/eval_summary.csv` | Unified: closed-set + novelty + open-set (mean ± std) |
| `results/eval/openset_per_genus.csv` | Per-genus unknown detection F1/precision/recall |
| `results/figure/*_raw.png` | Confusion matrix figures |

## Data Split Notes

- **Master CSV:** `data/wings_AllFolds.csv` retains the original 6-split labels (`train`, `val`, `test`, `tune`, `unknown_test`, `unknown_tune`) for traceability. 14,886 unique specimens total, each appearing once per fold (74,430 rows = 14,886 × 5 folds).
- **Merge at evaluation time:** `tune` → `test`, `unknown_tune` → `unknown_test`. Summed across all 5 folds: 13,882 known + 5,020 unknown (~2.8:1 ratio); per single fold: ~2,750–2,840 known + 1,004 unknown.
- **5-fold CV:** Folds 0–4. Unknown specimens are the same **1,004** across every fold (not independent CV draws) — verified directly against `data/wings_AllFolds.csv`.
- **Known:Unknown species:** Clean separation (0 species overlap).

See `docs/REPO_GUIDE.md` §4 for full data documentation.

## Script Reference

### Inference

| Script | Input | Output | Flags |
|--------|-------|--------|-------|
| `scripts/inference/predict_all.py` | Checkpoints + CSV | `results/<m>/fold<n>/predictions.csv` | `--models`, `--folds` |
| `scripts/inference/openmax_score_all.py` | Checkpoints + CSV | `results/<m>/fold<n>/openmax_scores.csv` | `--models`, `--folds` |
| `scripts/inference/bg_rmv.py` | Raw TIFFs | PNGs with alpha | — |

### Evaluation

| Script | Input | Output | Flags |
|--------|-------|--------|-------|
| `scripts/eval/eval_openset.py` | `openmax_scores.csv` | `results/eval/openset_eval.csv` | `--models`, `--folds`, `--modes` |
| `scripts/eval/eval_msp_baseline.py` | `predictions.csv` | `results/eval/msp_eval.csv` | `--models`, `--folds`, `--modes` |
| `scripts/eval/eval_openset_mc.py` | Per-fold CMs | `results/eval/openset_mc_eval.csv` | `--models`, `--folds`, `--mode` |
| `scripts/eval/eval_openset_mc_norm.py` | Per-fold CMs | `results/openset_mc_eval_norm.csv` (note: not under `eval/`) | `--models`, `--folds`, `--modes` |
| `scripts/eval/eval_summary.py` | All eval CSVs | `results/eval/eval_summary.csv` | `--models` |
| `scripts/eval/openset_per_genus.py` | `openmax_scores.csv` + master CSV | `results/eval/openset_per_genus.csv` | `--models`, `--mode` |
| `scripts/eval/plot_openset_cm.py` | `predictions.csv` + concat CMs | `results/figure/*.png` | `--models`, `--modes`, `--eval-types`, `--fmt` |

## Common Issues

1. **"No module named 'src'"** — Run scripts from the repo root (`mosquito_wing/`), not from within `scripts/`.
2. **`libmr` import fails** — Run `pip install -e libMR/` from the repo root.
3. **Missing `timm`** — Only needed for Swin-B inference. The script will skip Swin with a warning.
4. **Out of memory** — Reduce `--batch` size: `python scripts/inference/predict_all.py --batch 16`
