"""
common.py — Shared evaluation utilities for the open-set recognition pipeline.

Centralizes logic duplicated across eval_openset.py, eval_msp_baseline.py,
eval_openset_mc.py, and openset_per_genus.py:

  - Path constants (data, results, models)
  - Split merge logic (tune→test, unknown_tune→unknown_test)
  - Metric functions (AUROC, AUPR, F1/precision/recall at threshold)
  - Threshold search (oracle best-F1)
  - Binary confusion matrix
  - Summary-table printing
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ── path constants ──────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parent.parent.parent
DATA_DIR      = PROJECT_ROOT / 'data'
RESULTS_DIR   = PROJECT_ROOT / 'results'
CSV_PATH      = DATA_DIR / 'wings_AllFolds.csv'

MODELS = ['dinov2', 'xception', 'swin_b', 'efficient']

# ── split merge ─────────────────────────────────────────────────────────────
# The master CSV retains 6 original split labels.  At evaluation time we merge
# tune→test and unknown_tune→unknown_test (matches openmax_score_all.py L398-409).
MERGE_MAP = {
    'test':         ['test', 'tune'],
    'unknown_test': ['unknown_test', 'unknown_tune'],
}
EXCLUDE_SPLITS = {'train', 'val'}


def merge_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Merge tune/test and unknown_tune/unknown_test, relabel, drop train/val."""
    frames = []
    for target, sources in MERGE_MAP.items():
        sub = df[df['Split'].isin(sources)].copy()
        if len(sub) == 0:
            continue
        for src in sources:
            sub.loc[sub['Split'] == src, 'Split'] = target
        frames.append(sub)
    merged = pd.concat(frames, ignore_index=True) if frames else df
    return merged[~merged['Split'].isin(EXCLUDE_SPLITS)]


# ── threshold search ────────────────────────────────────────────────────────

def find_best_threshold(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """Exhaustive scan; returns threshold maximising F1 for unknown class."""
    candidates = np.unique(y_score)
    best = {'threshold': float(candidates[0]), 'f1': -1.0,
            'precision': 0.0, 'recall': 0.0,
            'precision_known': 0.0, 'recall_known': 0.0}
    for thr in candidates:
        y_pred = (y_score >= thr).astype(int)
        f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        if f1 > best['f1']:
            best['f1']        = float(f1)
            best['threshold'] = float(thr)
            best['precision'] = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
            best['recall']    = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
            best['precision_known'] = float(precision_score(y_true, y_pred, pos_label=0, zero_division=0))
            best['recall_known']    = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    return best


# ── binary metrics at a given threshold ──────────────────────────────────────

def metrics_at_threshold(y_true: np.ndarray, y_score: np.ndarray,
                         threshold: float) -> dict:
    """Binary metrics for both known (0) and unknown (1) classes."""
    y_pred = (y_score >= threshold).astype(int)
    return {
        'f1':              float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        'precision':       float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        'recall':          float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        'precision_known': float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        'recall_known':    float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
    }


def binary_cm(y_true: np.ndarray, y_score: np.ndarray,
              threshold: float) -> dict:
    """Return TN, FP, FN, TP for the binary (known=0, unknown=1) task."""
    y_pred = (y_score >= threshold).astype(int)
    return {
        'TN': int(((y_true == 0) & (y_pred == 0)).sum()),
        'FP': int(((y_true == 0) & (y_pred == 1)).sum()),
        'FN': int(((y_true == 1) & (y_pred == 0)).sum()),
        'TP': int(((y_true == 1) & (y_pred == 1)).sum()),
    }


# ── rank metrics ────────────────────────────────────────────────────────────

def rank_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """Threshold-free ranking metrics for unknown detection."""
    return {
        'auroc': float(roc_auc_score(y_true, y_score)),
        'aupr':  float(average_precision_score(y_true, y_score)),
    }


# ── summary printing ────────────────────────────────────────────────────────

def print_summary(df_out: pd.DataFrame, models: list[str],
                  header_cols: list[tuple[str, str]],
                  col_w: int = 16) -> None:
    """Print a mean ± std summary table across folds."""

    def _ms(rows, col):
        if col not in rows.columns or rows[col].isna().all():
            return 'N/A'
        m, s = rows[col].mean(), rows[col].std(ddof=0)
        return f'{m:.4f} ± {s:.4f}'

    header = f'{"Model":<12}' + ''.join(f'  {h:>{col_w}}' for h, _ in header_cols)
    print(header)
    print('-' * len(header))

    for model in models:
        rows = df_out[df_out['model'] == model]
        if rows.empty:
            continue
        line = f'{model:<12}'
        for _, col in header_cols:
            line += f'  {_ms(rows, col):>{col_w}}'
        print(line)


def print_per_class_summary(df_out: pd.DataFrame, models: list[str]) -> None:
    """Print per-class precision / recall summary."""
    def _ms(rows, col):
        if col not in rows.columns or rows[col].isna().all():
            return 'N/A'
        m, s = rows[col].mean(), rows[col].std(ddof=0)
        return f'{m:.4f} ± {s:.4f}'

    print()
    print('--- Per-class (known/unknown) precision & recall ---')
    print(f'{"Model":<12}  {"Known P":>10}  {"Known R":>10}  '
          f'{"Unknown P":>10}  {"Unknown R":>10}  {"Macro F1":>10}  {"Ratio":>8}')
    print('-' * 80)
    for model in models:
        rows = df_out[df_out['model'] == model]
        if rows.empty: continue
        p_k = _ms(rows, 'precision_known')
        r_k = _ms(rows, 'recall_known')
        p_u = _ms(rows, 'precision')
        r_u = _ms(rows, 'recall')
        f1_ = _ms(rows, 'f1')
        rat = rows['ratio_k_uk'].iloc[0] if 'ratio_k_uk' in rows.columns else '-'
        print(f'{model:<12}  {p_k:>10}  {r_k:>10}  '
              f'{p_u:>10}  {r_u:>10}  {f1_:>10}  {rat:>8}')
