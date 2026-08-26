#!/usr/bin/env python
"""
openmax_score_all.py

Generate and save OpenMax probability scores for all splits, all models,
all folds. Weibull models are fitted on the train split (correctly-classified
samples only) and cached under weibull_models/ for reuse.

Usage (from repo root, vision conda env):
    conda run -n vision python scripts/inference/openmax_score_all.py
    conda run -n vision python scripts/inference/openmax_score_all.py --folds 0 1 --models dinov2 xception

Output per model/fold  results/<model>/fold<n>/openmax_scores.csv:
    Id, Species_Name, Split, y_true, prob_unknown,
    om_<species_1>, ..., om_<species_K>, om_unknown
"""
import sys
import types
import importlib.util as _ilu

# ── optional-package stubs (mirrors predict_all.py) ───────────────────────────
def _make_stub(name):
    m = types.ModuleType(name)
    spec = _ilu.spec_from_loader(name, loader=None)
    m.__spec__ = spec or types.SimpleNamespace(
        name=name, origin=None, submodule_search_locations=[])
    m.__path__ = []
    return m

try:
    import timm as _t; _HAS_TIMM = True
except ImportError:
    _HAS_TIMM = False

for _pkg in ['cv2', 'rembg', 'albumentations', 'easydict'] + ([] if _HAS_TIMM else ['timm']):
    if _pkg in sys.modules:
        continue
    _m = _make_stub(_pkg)
    if _pkg == 'easydict':
        class _EasyDict(dict):
            def __getattr__(self, k):
                try: return self[k]
                except KeyError: raise AttributeError(k)
            def __setattr__(self, k, v): self[k] = v
        _EasyDict.__module__ = 'easydict'
        _EasyDict.__qualname__ = _EasyDict.__name__ = 'EasyDict'
        _m.EasyDict = _EasyDict
    elif _pkg == 'timm':
        def _no_timm(*a, **kw): raise ImportError('timm not installed')
        _m.create_model = _no_timm
        _sched  = _make_stub('timm.scheduler')
        _cosine = _make_stub('timm.scheduler.cosine_lr')
        class _CosineLRScheduler:
            def __init__(self, *a, **kw): pass
        _cosine.CosineLRScheduler = _CosineLRScheduler
        _sched.cosine_lr = _cosine
        _m.scheduler = _sched
        sys.modules['timm.scheduler']          = _sched
        sys.modules['timm.scheduler.cosine_lr'] = _cosine
    sys.modules[_pkg] = _m

# ── imports ────────────────────────────────────────────────────────────────────
import argparse
import copy
import os
import pickle
import re
from pathlib import Path

import libmr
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
    import skimage as ski; _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False

# Ensure repo root is on sys.path (script now lives in scripts/inference/)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from configs.wing_config import config as _base_cfg
from src.model.xception_pl_old import XceptionLightningModule
from src.model.dinov2_pl import DINOv2LightningModule
from src.openmax.openmax import recalibrate_scores
from src.openmax.openmax_utils import compute_mean_vector, compute_distance_dict

if _HAS_TIMM:
    from src.model.swin_b_pl import SWINLightningModule
else:
    SWINLightningModule = None

# ── constants ──────────────────────────────────────────────────────────────────
CSV_PATH    = 'data/wings_AllFolds.csv'
DATA_PATH   = 'mosquito/wing'
CKPT_DIR    = Path('checkpoints')
RESULTS_DIR = Path('results')
WEIBULL_DIR = Path('weibull_models')

BATCH_SIZE  = 16
NUM_WORKERS = 0
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ALL_SPLITS  = ['train', 'val', 'test', 'unknown_test']

# ── tuned hyperparams per model per fold (source: tune_openmax.ipynb) ─────────
BEST_PARAMS = {
    'dinov2': {
        0: {'tailsize': 25, 'alpha_rank': 10},
        1: {'tailsize': 25, 'alpha_rank':  5},
        2: {'tailsize': 20, 'alpha_rank':  5},
        3: {'tailsize': 25, 'alpha_rank':  5},
        4: {'tailsize': 25, 'alpha_rank':  5},
    },
    'xception': {f: {'tailsize': 25, 'alpha_rank': 10} for f in range(5)},
    'swin_b': {
        0: {'tailsize': 20, 'alpha_rank': 10},
        1: {'tailsize': 25, 'alpha_rank': 10},
        2: {'tailsize': 25, 'alpha_rank': 10},
        3: {'tailsize': 25, 'alpha_rank': 10},
        4: {'tailsize': 25, 'alpha_rank': 10},
    },
    'efficient': {f: {'tailsize': 20, 'alpha_rank': 10} for f in range(5)},
}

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
        'imsize':   224,
        'one_ch':   True,
        'ckpt_dir': 'efficient/cnn_weight_fold{fold}.pth',
    },
}


# ── preprocessing (matches predict_all.py / training pipelines) ───────────────

def _clahe(grey_hw: np.ndarray) -> torch.Tensor:
    if _HAS_SKIMAGE:
        eq = ski.exposure.equalize_adapthist(grey_hw, clip_limit=0.5, nbins=32)
        eq = ski.filters.median(eq, ski.morphology.disk(2))
        return torch.tensor(eq, dtype=torch.float32)
    pil = Image.fromarray((grey_hw * 255).clip(0, 255).astype('uint8'))
    eq  = np.array(ImageOps.equalize(pil)).astype('float32') / 255.0
    return torch.tensor(eq, dtype=torch.float32)


def _pad_and_resize(rgb_hwc: torch.Tensor, im_size: int) -> np.ndarray:
    h, w    = rgb_hwc.shape[:2]
    max_dim = max(h, w)
    pad_h, pad_w = (max_dim - h) // 2, (max_dim - w) // 2
    chw    = rgb_hwc.permute(2, 0, 1)
    padded = torch.nn.functional.pad(chw, (pad_w, pad_w, pad_h, pad_h), value=0)
    return T.functional.resize(
        padded.unsqueeze(0), (im_size, im_size))[0].permute(1, 2, 0).numpy()


class WingDataset(Dataset):
    EFFNET_HW = (192, 384)

    def __init__(self, df: pd.DataFrame, labels: np.ndarray,
                 imsize: int = 224, one_ch: bool = False):
        self.df     = df.reset_index(drop=True)
        self.labels = labels
        self.imsize = imsize
        self.one_ch = one_ch
        self.resize = T.Resize(self.EFFNET_HW if one_ch else (imsize, imsize))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        path = self.df['Id'].iloc[idx].replace('small_wing', 'Culicidae')
        img  = np.asarray(Image.open(path))
        mask = np.any(img != 0, axis=-1)
        rgb  = img[:, :, :3].astype('float32') / 255.0

        if self.one_ch:
            rgb_t = torch.tensor(rgb).permute(2, 0, 1)
            rgb_t = self.resize(rgb_t)
            grey  = rgb_t.mean(dim=0).numpy()
            eq    = _clahe(grey).unsqueeze(0)
            m = self.resize(
                torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
            ).squeeze(0).bool()
            eq[0][~m] = 0.0
        else:
            padded = _pad_and_resize(torch.tensor(rgb), self.imsize)
            grey   = padded.mean(axis=-1)
            eq     = _clahe(grey).unsqueeze(0).repeat(3, 1, 1)

        return eq, int(self.labels[idx])


def make_loader(df: pd.DataFrame, labels: np.ndarray,
                imsize: int, one_ch: bool, batch_size: int = BATCH_SIZE) -> DataLoader:
    ds = WingDataset(df, labels, imsize=imsize, one_ch=one_ch)
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=NUM_WORKERS,
                      pin_memory=(DEVICE.type == 'cuda'))


# ── model loading ─────────────────────────────────────────────────────────────

def _cfg(n_classes: int):
    cfg = copy.deepcopy(_base_cfg)
    cfg.num_species = n_classes
    return cfg


def load_lightning(cls, ckpt: Path, n_classes: int) -> nn.Module:
    return cls.load_from_checkpoint(
        str(ckpt), config=_cfg(n_classes),
        map_location=DEVICE, weights_only=False,
    ).eval().to(DEVICE)


def load_efficientnet(ckpt: Path, n_classes: int) -> nn.Module:
    m    = tv_models.efficientnet_b0(weights=None)
    orig = m.features[0][0]
    new_conv = nn.Conv2d(1, orig.out_channels, orig.kernel_size,
                         orig.stride, orig.padding,
                         bias=orig.bias is not None)
    with torch.no_grad():
        new_conv.weight[:] = orig.weight.mean(dim=1, keepdim=True)
    m.features[0][0] = new_conv
    m.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(m.classifier[1].in_features, n_classes),
    )
    m.load_state_dict(torch.load(str(ckpt), map_location=DEVICE, weights_only=False))
    return m.eval().to(DEVICE)


def best_ckpt(folder: Path) -> Path:
    ckpts = [c for c in folder.glob('*.ckpt') if 'last' not in c.name]
    if not ckpts:
        ckpts = list(folder.glob('*.ckpt'))
    if not ckpts:
        raise FileNotFoundError(f'No checkpoints in {folder}')
    def _score(p):
        m = re.search(r'[\-_](\d+\.\d+)\.ckpt$', p.name)
        return float(m.group(1)) if m else 0.0
    return max(ckpts, key=_score)


def resolve_ckpt(model_name: str, fold: int) -> Path:
    tmpl = MODELS[model_name]['ckpt_dir'].format(fold=fold)
    p    = CKPT_DIR / tmpl
    return best_ckpt(p) if p.is_dir() else p


# ── weibull fitting ───────────────────────────────────────────────────────────

def fit_or_load_weibull(net: nn.Module, train_loader: DataLoader,
                        fold_key: str, n_class: int, tailsize: int) -> dict:
    WEIBULL_DIR.mkdir(exist_ok=True)
    weibull_path = WEIBULL_DIR / f'weibull_model_{fold_key}.pkl'

    if weibull_path.exists():
        print(f'  [weibull] loading cached {weibull_path.name}')
        with open(weibull_path, 'rb') as f:
            return pickle.load(f)

    print(f'  [weibull] fitting on train split (tailsize={tailsize}) ...')
    net.eval()
    logits_buf, labels_buf = [], []
    with torch.no_grad():
        for x, y in tqdm(train_loader, desc='  weibull fit', leave=False):
            out  = net(x.to(DEVICE)).cpu().numpy()
            y_np = y.cpu().numpy()
            mask = (out.argmax(axis=1) == y_np)
            logits_buf.append(out[mask])
            labels_buf.append(y_np[mask])

    logits_all = np.concatenate(logits_buf)
    labels_all = np.concatenate(labels_buf)

    weibull_model = {}
    for label in range(n_class):
        cls_logits = logits_all[labels_all == label]
        if len(cls_logits) == 0:
            continue
        mean     = compute_mean_vector(cls_logits)
        distance = compute_distance_dict(mean, cls_logits)
        tail     = sorted(distance['eucos'])[-tailsize:]
        mr = libmr.MR()
        mr.fit_high(tail, len(tail))
        weibull_model[label] = {'mean': mean, 'weibull_model': mr}

    with open(weibull_path, 'wb') as f:
        pickle.dump(weibull_model, f)
    print(f'  [weibull] saved → {weibull_path}')
    return weibull_model


# ── OpenMax scoring ───────────────────────────────────────────────────────────

@torch.no_grad()
def score_loader(net: nn.Module, loader: DataLoader,
                 weibull_model: dict, alpha_rank: int, n_class: int):
    """
    Returns:
        y_true        : (N,)    integer ground-truth labels
        openmax_probs : (N, K+1) OpenMax probability per known class + unknown
        prob_unknown  : (N,)    scalar unknown-class probability
    """
    labels_range = range(n_class)
    all_y, all_probs, all_prob_u = [], [], []

    for x, y in tqdm(loader, leave=False, desc='  scoring'):
        logits_batch = net(x.to(DEVICE)).cpu().numpy()
        all_y.extend(y.tolist())

        for logits in logits_batch:
            probs, prob_u = recalibrate_scores(
                weibull_model, logits, alpha_rank, labels_range)
            all_probs.append(probs)
            all_prob_u.append(float(prob_u))

    return np.array(all_y), np.array(all_probs), np.array(all_prob_u)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Generate OpenMax scores for all splits / models / folds')
    parser.add_argument('--folds',  nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--models', nargs='+', default=list(MODELS.keys()),
                        choices=list(MODELS.keys()))
    parser.add_argument('--batch',  type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    seed_everything(42, workers=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    print(f'Device:  {DEVICE}')
    print(f'skimage: {"yes" if _HAS_SKIMAGE else "no (PIL equalize fallback)"}')
    print(f'timm:    {"yes" if _HAS_TIMM else "no (swin_b skipped)"}')
    print(f'Folds:   {args.folds}')
    print(f'Models:  {args.models}')

    df = pd.read_csv(CSV_PATH)
    df['Id'] = df['Id'].apply(
        lambda x: os.path.join(DATA_PATH, x.replace('\\', '/')))

    for fold in args.folds:
        data_fold = df[df['Fold'] == fold].reset_index(drop=True)
        train_df  = data_fold[data_fold['Split'] == 'train'].reset_index(drop=True)
        species   = sorted(train_df['Species_Name'].unique())
        s2i       = {s: i for i, s in enumerate(species)}
        K         = len(species)

        for model_name in args.models:
            if model_name == 'swin_b' and not _HAS_TIMM:
                print(f'\n[skip] swin_b fold{fold}: timm not installed')
                continue

            cfg        = MODELS[model_name]
            params     = BEST_PARAMS[model_name][fold]
            tailsize   = params['tailsize']
            alpha_rank = params['alpha_rank']
            fold_key   = f'{model_name}_{fold}_tailsize_{tailsize}_alpha_{alpha_rank}'
            out_dir    = RESULTS_DIR / model_name / f'fold{fold}'
            out_dir.mkdir(parents=True, exist_ok=True)

            try:
                ckpt = resolve_ckpt(model_name, fold)
            except FileNotFoundError as e:
                print(f'\n[skip] {model_name} fold{fold}: {e}')
                continue

            print(f'\n=== {model_name} | fold {fold} | {ckpt.name} ===')
            print(f'    tailsize={tailsize}  alpha_rank={alpha_rank}')

            try:
                if model_name == 'efficient':
                    model = load_efficientnet(ckpt, K)
                else:
                    model = load_lightning(cfg['cls'], ckpt, K)
            except Exception as e:
                print(f'  [error] model load failed: {e}')
                continue

            train_labels  = np.array([s2i[s] for s in train_df['Species_Name']])
            train_loader  = make_loader(
                train_df, train_labels, cfg['imsize'], cfg['one_ch'], args.batch)
            weibull_model = fit_or_load_weibull(
                model, train_loader, fold_key, K, tailsize)

            split_frames = []
            for split in ALL_SPLITS:
                if split == 'test':
                    merge_splits = ['test', 'tune']
                elif split == 'unknown_test':
                    merge_splits = ['unknown_test', 'unknown_tune']
                else:
                    merge_splits = [split]

                split_df = data_fold[data_fold['Split'].isin(merge_splits)].reset_index(drop=True).copy()
                if len(split_df) == 0:
                    continue

                # Relabel obsolete split names
                split_df.loc[split_df['Split'] == 'tune', 'Split'] = 'test'
                split_df.loc[split_df['Split'] == 'unknown_tune', 'Split'] = 'unknown_test'

                split_labels = np.array([s2i.get(s, K) for s in split_df['Species_Name']])
                loader = make_loader(
                    split_df, split_labels, cfg['imsize'], cfg['one_ch'], args.batch)

                y_true, openmax_probs, prob_u = score_loader(
                    model, loader, weibull_model, alpha_rank, K)

                out = split_df[['Id', 'Species_Name', 'Split']].copy().reset_index(drop=True)
                out['y_true']       = y_true
                out['y_bin']        = (y_true == K).astype(int)  # 1 = unknown, 0 = known
                out['prob_unknown'] = prob_u
                for i, sp in enumerate(species):
                    out[f'om_{sp}'] = openmax_probs[:, i]
                out['om_unknown'] = openmax_probs[:, K]
                split_frames.append(out)
                print(f'  {split:<14s}: {len(split_df)} samples')

            result_df = pd.concat(split_frames, ignore_index=True)
            save_path = out_dir / 'openmax_scores.csv'
            result_df.to_csv(save_path, index=False)
            print(f'  saved → {save_path}  ({len(result_df)} rows, '
                  f'{len(result_df.columns)} cols)')

            del model
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()

    print(f'\nDone. Results in {RESULTS_DIR}/')


if __name__ == '__main__':
    main()
