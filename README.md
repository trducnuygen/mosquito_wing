# Mosquito Wing Species Classification — Open-Set Recognition

Fine-grained classification of mosquito wing images (~100+ Culicidae species) with **open-set recognition** via OpenMax + Weibull EVT.

## Quick Start

```bash
conda activate vision
python scripts/inference/predict_all.py
python scripts/inference/openmax_score_all.py
python scripts/eval/eval_openset.py
python scripts/eval/eval_msp_baseline.py
python scripts/eval/eval_summary.py
```

**Full guide:** [`docs/RUN_EXPERIMENTS.md`](docs/RUN_EXPERIMENTS.md)

## Directory

| Path | Purpose |
|------|---------|
| `data/` | Master CSV + regional subsets |
| `src/model/` | PyTorch Lightning modules (DINOv2, Swin-B, Xception, EfficientNet) |
| `src/openmax/` | OpenMax classifier + Weibull EVT fitting |
| `scripts/inference/` | Step 1–2: predict_all, openmax_score_all |
| `scripts/eval/` | Step 3: evaluation scripts + shared utilities |
| `notebooks/` | Training notebooks |
| `configs/` | Model configuration |
| `checkpoints/` | Trained weights |
| `results/` | Evaluation outputs |

## Architecture

| Model | Backbone | Input | Best Val F1 |
|-------|----------|-------|-------------|
| EfficientNet | `efficientnet_b0` (1-channel) | 192×384 | ~0.970 |
| DINOv2 | `facebook/dinov2-base` | 224×224 | 0.9671 |
| Xception | Custom depthwise-separable | 299×299 | ~0.961 |
| Swin-B | `swin_base_patch4_window7_224` | 224×224 | ~0.966 |

## Requirements

```bash
pip install -r requirements.txt
pip install -e libMR/
pip install torchmetrics scipy tqdm  # not pinned in requirements.txt, but required at import time
```
