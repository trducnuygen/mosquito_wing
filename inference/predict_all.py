#!/usr/bin/env python
"""
predict_all.py
Closed-set prediction for every model checkpoint across all 5 folds.
Predicts on all splits (train, val, test) and saves per-sample predictions
and per-class softmax scores to results/.

Usage (from repo root, vision conda env):
    conda run -n vision python scripts/inference/predict_all.py
    conda run -n vision python scripts/inference/predict_all.py --folds 0 1 --models dinov2 xception

Output per model/fold (results/<model>/fold<n>/):
    predictions.csv   — Id, Species_Name, Split, y_true, y_pred, score_<species>...

Optional installs for full preprocessing parity with training:
    pip install scikit-image timm
    (cv2, albumentations, easydict, rembg are mocked — not needed for inference)
"""
import sys
import types
import importlib.util as _ilu

# ── probe optional packages before any stubbing ───────────────────────────────
try:
    import timm as _timm_real
    _HAS_TIMM = True
except ImportError:
    _HAS_TIMM = False

# ── stub packages imported at module-level in src but unused at inference ─────
# Stubs need __spec__ set so importlib.util.find_spec() doesn't raise ValueError
# (transformers calls find_spec to probe for timm/other optional packages).
def _make_stub(name: str) -> types.ModuleType:
    m = types.ModuleType(name)
    # __spec__ must be non-None so importlib.util.find_spec() returns None (not raises)
    spec = _ilu.spec_from_loader(name, loader=None)
    if spec is not None:
        m.__spec__ = spec
    else:
        m.__spec__ = types.SimpleNamespace(name=name, origin=None, submodule_search_locations=[])
    m.__path__ = []
    return m

_stub_pkgs = ['cv2', 'rembg', 'albumentations', 'easydict']
if not _HAS_TIMM:
    _stub_pkgs.append('timm')

for _pkg in _stub_pkgs:
    if _pkg not in sys.modules:
        _m = _make_stub(_pkg)
        if _pkg == 'easydict':
            class _EasyDict(dict):
                def __getattr__(self, k):
                    try: return self[k]
                    except KeyError: raise AttributeError(k)
                def __setattr__(self, k, v): self[k] = v
            # PyTorch keyed safe_globals by __module__.__qualname__, so these must
            # match what the pickle stream expects: "easydict.EasyDict"
            _EasyDict.__module__ = 'easydict'
            _EasyDict.__qualname__ = 'EasyDict'
            _EasyDict.__name__ = 'EasyDict'
            _m.EasyDict = _EasyDict
        elif _pkg == 'timm':
            # swin_b_pl.py does: from timm import create_model
            #                    from timm.scheduler.cosine_lr import CosineLRScheduler
            def _no_timm(*a, **kw):
                raise ImportError('timm is not installed; swin_b unavailable')
            _m.create_model = _no_timm
            _sched = _make_stub('timm.scheduler')
            _cosine = _make_stub('timm.scheduler.cosine_lr')
            class _CosineLRScheduler:
                def __init__(self, *a, **kw): pass
                def step_update(self, *a, **kw): pass
            _cosine.CosineLRScheduler = _CosineLRScheduler
            _sched.cosine_lr = _cosine
            _m.scheduler = _sched
            sys.modules['timm.scheduler'] = _sched
            sys.modules['timm.scheduler.cosine_lr'] = _cosine
        sys.modules[_pkg] = _m

# ── now safe to import local modules ─────────────────────────────────────────
import argparse
import copy
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import torchvision.models as tv_models
import torchvision.transforms as T
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from pytorch_lightning import seed_everything

try:
    import skimage as ski
    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False

# Ensure repo root is on sys.path (script now lives in scripts/inference/)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# local imports (after stubs are in place)
from configs.wing_config import config as _base_cfg
from src.model.xception_pl_old import XceptionLightningModule
from src.model.dinov2_pl import DINOv2LightningModule

if _HAS_TIMM:
    from src.model.swin_b_pl import SWINLightningModule
else:
    SWINLightningModule = None
    print('[warn] timm not installed — swin_b will be skipped. '
          'Install with: pip install timm')

# ── paths & hyper-params ──────────────────────────────────────────────────────
CSV_PATH    = 'data/wings_AllFolds.csv'
DATA_PATH   = 'data'
CKPT_DIR    = Path('checkpoints')
RESULTS_DIR = Path('results')

BATCH_SIZE  = 16
NUM_WORKERS = 0
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── model registry ────────────────────────────────────────────────────────────
MODELS = {
    'dinov2': {
        'cls':      DINOv2LightningModule,
        'imsize':   224,
        'one_ch':   False,
        'ckpt_dir': 'dinov2_no-frozen_CLS-GAP_wing_fold{fold}',
    },
    'swin_b': {
        'cls':      SWINLightningModule,
        'imsize':   224,
        'one_ch':   False,
        'ckpt_dir': 'swin_b_wing_fold{fold}',
    },
    'xception': {
        'cls':      XceptionLightningModule,
        'imsize':   299,
        'one_ch':   False,
        'ckpt_dir': 'xception_wing_fold{fold}',
    },
    'efficient': {
        'cls':      None,
        'imsize':   224,    # unused; efficientnet uses fixed 192×384
        'one_ch':   True,
        'ckpt_dir': 'efficient/cnn_weight_fold{fold}.pth',
    },
}


# ── CLAHE ─────────────────────────────────────────────────────────────────────

def _clahe(grey_hw: np.ndarray) -> torch.Tensor:
    """
    Adaptive histogram equalisation matching training preprocessing.
    Uses scikit-image when available; falls back to PIL global equalization.
    """
    if _HAS_SKIMAGE:
        eq = ski.exposure.equalize_adapthist(grey_hw, clip_limit=0.5, nbins=32)
        eq = ski.filters.median(eq, ski.morphology.disk(2))
        return torch.tensor(eq, dtype=torch.float32)
    else:
        # Fallback: global equalization via PIL (no median filter)
        pil = Image.fromarray((grey_hw * 255).clip(0, 255).astype('uint8'))
        eq = np.array(ImageOps.equalize(pil)).astype('float32') / 255.0
        return torch.tensor(eq, dtype=torch.float32)


# ── pad-and-resize (inline, avoids imaging.py which imports rembg/cv2) ────────

def _pad_and_resize(rgb_hwc: torch.Tensor, im_size: int) -> np.ndarray:
    """Pad HWC tensor to square, then resize to (im_size, im_size). Returns HWC numpy."""
    h, w = rgb_hwc.shape[:2]
    max_dim = max(h, w)
    pad_h = (max_dim - h) // 2
    pad_w = (max_dim - w) // 2
    chw = rgb_hwc.permute(2, 0, 1)           # (C, H, W)
    padded = torch.nn.functional.pad(
        chw, (pad_w, pad_w, pad_h, pad_h), mode='constant', value=0)
    resized = T.functional.resize(
        padded.unsqueeze(0), (im_size, im_size))[0]  # (C, H, W)
    return resized.permute(1, 2, 0).numpy()           # (H, W, C)


# ── dataset ───────────────────────────────────────────────────────────────────

class WingDataset(Dataset):
    """
    Unified inference dataset matching the per-model preprocessing pipelines
    used during training.

    3-channel models (dinov2, swin_b, xception):
        pad-to-square → resize (imsize×imsize) → CLAHE greyscale → repeat ×3

    1-channel models (efficientnet):
        CLAHE greyscale → resize (192×384) → background masked from alpha
    """

    EFFNET_HW = (192, 384)

    def __init__(self, df: pd.DataFrame, labels: np.ndarray,
                 imsize: int = 224, one_ch: bool = False):
        self.df = df.reset_index(drop=True)
        self.labels = labels
        self.imsize = imsize
        self.one_ch = one_ch
        self.resize = T.Resize(self.EFFNET_HW if one_ch else (imsize, imsize))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        path = self.df['Id'].iloc[idx].replace('small_wing', 'Culicidae')
        img = np.asarray(Image.open(path))
        mask = np.any(img != 0, axis=-1)              # foreground (RGBA alpha)
        rgb = img[:, :, :3].astype('float32') / 255.0

        if self.one_ch:
            # Resize before CLAHE — matches dpe.CustomDataset (input_transforms
            # runs Resize first, then CLAHE_transform on the 192×384 image).
            rgb_t = torch.tensor(rgb).permute(2, 0, 1)       # (3, H, W)
            rgb_t = self.resize(rgb_t)                        # (3, 192, 384)
            grey = rgb_t.mean(dim=0).numpy()                  # (192, 384)
            eq = _clahe(grey)                                 # (192, 384) tensor
            t = eq.unsqueeze(0)                               # (1, 192, 384)
            m = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
            m = self.resize(m).squeeze(0).bool()
            t[0][~m] = 0.0
        else:
            rgb_t = torch.tensor(rgb)                 # (H, W, 3)
            padded = _pad_and_resize(rgb_t, self.imsize)  # (imsize, imsize, 3)
            grey = padded.mean(axis=-1)               # (imsize, imsize) float
            eq = _clahe(grey)                         # (imsize, imsize) tensor
            t = eq.unsqueeze(0).repeat(3, 1, 1)       # (3, imsize, imsize)

        return t, int(self.labels[idx])


def make_loader(df, labels, imsize, one_ch, batch_size=BATCH_SIZE):
    ds = WingDataset(df, labels, imsize=imsize, one_ch=one_ch)
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=NUM_WORKERS, pin_memory=True)


# ── model loading ─────────────────────────────────────────────────────────────

def _cfg(n_classes: int):
    cfg = copy.deepcopy(_base_cfg)
    cfg.num_species = n_classes
    return cfg


def load_lightning(cls, ckpt: Path, n_classes: int) -> nn.Module:
    model = cls.load_from_checkpoint(
        str(ckpt), config=_cfg(n_classes), map_location=DEVICE, weights_only=False)
    return model.eval().to(DEVICE)


def load_efficientnet(ckpt: Path, n_classes: int) -> nn.Module:
    m = tv_models.efficientnet_b0(weights=None)
    orig = m.features[0][0]
    new_conv = nn.Conv2d(
        1, orig.out_channels, orig.kernel_size,
        orig.stride, orig.padding, bias=orig.bias is not None)
    with torch.no_grad():
        new_conv.weight[:] = orig.weight.mean(dim=1, keepdim=True)
    m.features[0][0] = new_conv
    in_feats = m.classifier[1].in_features
    m.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(in_feats, n_classes))
    m.load_state_dict(torch.load(str(ckpt), map_location=DEVICE, weights_only=False))
    return m.eval().to(DEVICE)


def best_ckpt(folder: Path) -> Path:
    ckpts = [c for c in folder.glob('*.ckpt') if 'last' not in c.name]
    if not ckpts:
        ckpts = list(folder.glob('*.ckpt'))
    if not ckpts:
        raise FileNotFoundError(f'No checkpoints in {folder}')

    def _score(p: Path) -> float:
        m = re.search(r'[\-_](\d+\.\d+)\.ckpt$', p.name)
        return float(m.group(1)) if m else 0.0

    return max(ckpts, key=_score)


def resolve_ckpt(model_name: str, fold: int) -> Path:
    tmpl = MODELS[model_name]['ckpt_dir'].format(fold=fold)
    p = CKPT_DIR / tmpl
    return best_ckpt(p) if p.is_dir() else p


# ── inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict_closed(model: nn.Module, loader: DataLoader):
    """Returns y_true, y_pred, and softmax scores (N, K)."""
    y_true, y_pred, scores = [], [], []
    for X, y in tqdm(loader, leave=False, desc='  closed'):
        logits = model(X.to(DEVICE))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        y_pred.extend(probs.argmax(axis=1).tolist())
        scores.append(probs)
        y_true.extend(y.tolist())
    return np.array(y_true), np.array(y_pred), np.vstack(scores)


# ── results ───────────────────────────────────────────────────────────────────

def save_preds(out_dir: Path, df_sub: pd.DataFrame,
               y_true, y_pred, scores: np.ndarray, species: list):
    """Write predictions CSV with one softmax score column per known class."""
    out = df_sub[['Id', 'Species_Name', 'Split']].copy().reset_index(drop=True)
    out['y_true'] = y_true
    out['y_pred'] = y_pred
    score_df = pd.DataFrame(scores, columns=[f'score_{s}' for s in species])
    out = pd.concat([out, score_df], axis=1)
    out.to_csv(out_dir / 'predictions.csv', index=False)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Closed-set prediction for all wing models')
    parser.add_argument('--folds',  nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--models', nargs='+', default=list(MODELS.keys()),
                        choices=list(MODELS.keys()))
    parser.add_argument('--batch',  type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    seed_everything(42, workers=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    print(f'Device:  {DEVICE}')
    print(f'skimage: {"yes" if _HAS_SKIMAGE else "no (using PIL equalize fallback)"}')
    print(f'timm:    {"yes" if _HAS_TIMM else "no (swin_b will be skipped)"}')
    print(f'Folds:   {args.folds}')
    print(f'Models:  {args.models}')

    df = pd.read_csv(CSV_PATH)
    df['Id'] = df['Id'].apply(
        lambda x: os.path.join(DATA_PATH, x.replace('\\', '/')))

    for fold in args.folds:
        data_fold = df[df['Fold'] == fold].reset_index(drop=True)
        train_df  = data_fold[data_fold['Split'] == 'train'].reset_index(drop=True)

        species = sorted(train_df['Species_Name'].unique())
        s2i     = {s: i for i, s in enumerate(species)}
        K       = len(species)
        labels  = np.array([s2i.get(s, K) for s in data_fold['Species_Name']])

        fold_dir = RESULTS_DIR / f'fold{fold}'
        fold_dir.mkdir(exist_ok=True)
        (fold_dir / 'species_to_idx.json').write_text(json.dumps(s2i, indent=2))

        for model_name in args.models:
            cfg    = MODELS[model_name]
            imsize = cfg['imsize']
            one_ch = cfg['one_ch']

            if model_name == 'swin_b' and not _HAS_TIMM:
                print(f'\n[skip] swin_b fold{fold}: timm not installed')
                continue

            out_dir = RESULTS_DIR / model_name / f'fold{fold}'
            out_dir.mkdir(parents=True, exist_ok=True)

            try:
                ckpt = resolve_ckpt(model_name, fold)
            except FileNotFoundError as e:
                print(f'\n[skip] {model_name} fold{fold}: {e}')
                continue

            print(f'\n=== {model_name} | fold {fold} | {ckpt.name} ===')

            try:
                if model_name == 'efficient':
                    model = load_efficientnet(ckpt, K)
                else:
                    model = load_lightning(cfg['cls'], ckpt, K)
            except Exception as e:
                print(f'  [error] load failed: {e}')
                continue

            loader = make_loader(data_fold, labels, imsize, one_ch, args.batch)
            y_true, y_pred, scores = predict_closed(model, loader)
            save_preds(out_dir, data_fold, y_true, y_pred, scores, species)
            print(f'  saved → {out_dir / "predictions.csv"}  ({len(y_true)} samples)')

            del model, loader, y_true, y_pred, scores
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()

    print(f'\nDone. Results in {RESULTS_DIR}/')


if __name__ == '__main__':
    print("Current Working Directory:", os.getcwd())
    main()
