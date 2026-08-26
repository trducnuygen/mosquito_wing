#!/usr/bin/env python
"""
eval_openset.py — Open-set evaluation from pre-computed OpenMax scores.

Three modes (combinable, default: all):

  rank       — Threshold-free: AUROC, AUPR.
  hardcoded  — Binary metrics at manually-chosen thresholds.
  oracle     — Best-F1 threshold on the test set (upper bound).

Known (negative, y_bin=0) : Split == 'test'
Unknown (positive, y_bin=1): Split == 'unknown_test'

Note: The tune/unknown_tune splits have been merged into test/unknown_test.

Usage (from repo root):
    conda run -n vision python scripts/eval/eval_openset.py
    conda run -n vision python scripts/eval/eval_openset.py --modes rank
    conda run -n vision python scripts/eval/eval_openset.py --models dinov2 --folds 0 1

Output:
    results/eval/openset_eval.csv
    results/<model>/fold<n>/cm_<mode>.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# Allow imports from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.eval.common import (
    RESULTS_DIR, MODELS, MERGE_MAP, merge_splits,
    find_best_threshold, metrics_at_threshold, binary_cm,
    rank_metrics, compute_oscr_curve, print_summary, print_per_class_summary,
)

ALL_MODES = ['rank', 'hardcoded', 'oracle']

# ── hardcoded thresholds (from tune_openmax.ipynb) ─────────────────────────
HARDCODED_THRESHOLDS = {
    'dinov2':    {0: 0.2,  1: 0.2,  2: 0.2,  3: 0.2,  4: 0.2},
    'xception':  {0: 0.2,  1: 0.15, 2: 0.2,  3: 0.2,  4: 0.2},
    'swin_b':    {0: 0.15, 1: 0.15, 2: 0.15, 3: 0.2,  4: 0.15},
    'efficient': {0: 0.1,  1: 0.1,  2: 0.1,  3: 0.1,  4: 0.1},
}


# ── multiclass confusion matrix ────────────────────────────────────────────

def multiclass_cm(sub_om: pd.DataFrame, pred_sub: pd.DataFrame | None,
                  threshold: float) -> pd.DataFrame:
    """(K + n_unknown_species) × (K + 1) confusion matrix.

    Rows = true species; cols = one per known species + 'unknown'.
    """
    sub = sub_om.copy()
    sub['_pred_name'] = 'unknown'

    if pred_sub is not None and not pred_sub.empty:
        species = [c[6:] for c in pred_sub.columns if c.startswith('score_')]
        merged = sub.merge(pred_sub[['Id', 'y_pred']], on='Id', how='left')
        below = merged['prob_unknown'] < threshold
        merged.loc[below, '_pred_name'] = merged.loc[below, 'y_pred'].apply(
            lambda i: species[int(i)] if pd.notna(i) and 0 <= int(i) < len(species) else 'unknown'
        )
        sub['_pred_name'] = merged['_pred_name'].values
    else:
        below = sub['prob_unknown'] < threshold
        sub.loc[below, '_pred_name'] = 'pred_known'
        species = ['pred_known']

    ct = pd.crosstab(sub['Species_Name'], sub['_pred_name'])
    all_pred_cols = species + ['unknown']
    for col in all_pred_cols:
        if col not in ct.columns:
            ct[col] = 0
    ct = ct[all_pred_cols]

    bin_map = sub.groupby('Species_Name')['y_bin'].first()
    ct.insert(0, 'y_bin', bin_map)
    ct = ct.reset_index().sort_values(['y_bin', 'Species_Name']).reset_index(drop=True)
    return ct


def print_multiclass_cm(mc: pd.DataFrame, indent: str = '    ') -> None:
    """Condensed per-species breakdown: correct / wrong_known / pred_unknown."""
    known_cols = [c for c in mc.columns if c not in ('Species_Name', 'y_bin', 'unknown')]
    has_species_cols = len(known_cols) > 0

    sp_w = max(mc['Species_Name'].str.len().max(), 12)
    hdr = (f'{indent}{"Species_Name":<{sp_w}}  {"y_bin":>5}'
           f'  {"correct":>8}  {"wrong_known":>12}  {"pred_unknown":>13}  {"total":>6}')
    print(hdr)
    print(indent + '-' * (len(hdr) - len(indent)))

    prev_bin = None
    for _, row in mc.iterrows():
        y_bin = int(row['y_bin'])
        if prev_bin is not None and y_bin != prev_bin:
            print()
        prev_bin = y_bin

        sp  = row['Species_Name']
        unk = int(row.get('unknown', 0))
        tot = int(mc.loc[mc['Species_Name'] == sp, known_cols + ['unknown']].sum(axis=1).iloc[0])

        if has_species_cols:
            if y_bin == 0:
                correct     = int(row.get(sp, 0))
                known_total = int(sum(row[c] for c in known_cols))
                wrong_known = known_total - correct
            else:
                correct     = unk
                wrong_known = int(sum(row[c] for c in known_cols))
                unk         = correct
            print(f'{indent}{sp:<{sp_w}}  {y_bin:>5}'
                  f'  {str(correct):>8}  {wrong_known:>12}  {unk:>13}  {tot:>6}')


# ── ROC curve plotting ──────────────────────────────────────────────────────

def plot_option_a_roc_curves(roc_data: dict[str, list[tuple[np.ndarray, np.ndarray]]],
                             out_dir: Path) -> None:
    """Mean ROC curve (± std band) per model, averaged across folds."""
    mean_fpr = np.linspace(0, 1, 100)
    plt.figure(figsize=(8, 6))

    for model, folds in roc_data.items():
        if not folds:
            continue

        tprs = []
        aucs = []

        for y_true, y_score in folds:
            fpr, tpr, _ = roc_curve(y_true, y_score)
            fold_auc = auc(fpr, tpr)
            aucs.append(fold_auc)

            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)

        if not tprs:
            continue

        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        mean_auc = np.mean(aucs)
        std_auc = np.std(aucs)

        plt.plot(
            mean_fpr,
            mean_tpr,
            label=f'{model} (AUROC = {mean_auc:.4f} ± {std_auc:.4f})',
            linewidth=2,
        )

    plt.plot([0, 1], [0, 1], color='grey', linestyle='--', label='Chance (AUC = 0.5000)')

    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.01])
    plt.xlabel('False positive rate', fontsize=11)
    plt.ylabel('True positive rate', fontsize=11)
    plt.title('Open-set ROC curves across models', fontsize=13)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / 'roc_comparison.tiff'
    plt.savefig(plot_path, dpi=500)
    plt.close()
    print(f'\nSaved ROC Plot → {plot_path}')


def plot_oscr_curves(oscr_data: dict[str, list[dict]], out_dir: Path) -> None:
    """Mean OSCR curve (± std band) per model, averaged across folds.

    x-axis (FPR) is log-scaled per Dhamija et al. (2018) convention, since the
    operationally relevant region is low false-positive rate.
    """
    mean_fpr = np.logspace(-4, 0, 200)  # 1e-4 .. 1.0
    plt.figure(figsize=(8, 6))

    for model, folds in oscr_data.items():
        curves = [f for f in folds if f is not None]
        if not curves:
            continue

        ccrs = []
        aucs = []
        for curve in curves:
            fpr, ccr = curve['fpr'], curve['ccr']
            # avoid log(0): clip the first (0.0) FPR point up to the grid floor
            fpr_clipped = np.clip(fpr, mean_fpr[0], 1.0)
            interp_ccr = np.interp(mean_fpr, fpr_clipped, ccr)
            ccrs.append(interp_ccr)
            aucs.append(curve['oscr_auc'])

        mean_ccr = np.mean(ccrs, axis=0)
        std_ccr  = np.std(ccrs, axis=0)
        mean_auc = np.mean(aucs)
        std_auc  = np.std(aucs)

        line, = plt.plot(
            mean_fpr, mean_ccr,
            label=f'{model} (OSCR AUC = {mean_auc:.4f} ± {std_auc:.4f})',
            linewidth=2,
        )
        plt.fill_between(mean_fpr, mean_ccr - std_ccr, mean_ccr + std_ccr,
                         color=line.get_color(), alpha=0.15)

    plt.xscale('log')
    plt.xlim([mean_fpr[0], 1.0])
    plt.ylim([-0.01, 1.01])
    plt.xlabel('False positive rate (unknown accepted as known)', fontsize=11)
    plt.ylabel('Correct classification rate', fontsize=11)
    plt.title('OSCR curves across models', fontsize=13)
    plt.legend(loc='lower right', fontsize=9)
    plt.grid(True, which='both', linestyle=':', alpha=0.6)
    plt.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / 'oscr_comparison.tiff'
    plt.savefig(plot_path, dpi=500)
    plt.close()
    print(f'\nSaved OSCR Plot → {plot_path}')


# ── main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Open-set eval from OpenMax scores')
    parser.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    parser.add_argument('--folds',  nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--modes',  nargs='+', default=ALL_MODES, choices=ALL_MODES)
    parser.add_argument('--out', default='results/eval/openset_eval.csv')
    args = parser.parse_args()

    modes = set(args.modes)
    records = []
    roc_data = {model: [] for model in args.models}
    oscr_data = {model: [] for model in args.models}

    for model in args.models:
        print(f'\n── {model} ──')
        for fold in args.folds:
            csv_path = RESULTS_DIR / model / f'fold{fold}' / 'openmax_scores.csv'
            if not csv_path.exists():
                print(f'  fold{fold}: openmax_scores.csv not found — skipping')
                continue

            df = pd.read_csv(csv_path)
            sub = merge_splits(df)

            # closed-set predictions for multi-class CM
            pred_path = csv_path.parent / 'predictions.csv'
            if pred_path.exists():
                pred_df = pd.read_csv(pred_path)
                pred_sub = pred_df[pred_df['Split'].isin(
                    set(sum(MERGE_MAP.values(), [])) | set(MERGE_MAP.keys())
                )].copy()
            else:
                print(f'  [warn] predictions.csv not found — multi-class CM binary-only')
                pred_sub = None

            if sub.empty:
                print(f'  fold{fold}: no test-split rows — skipping')
                continue

            y_true  = sub['y_bin'].to_numpy()
            y_score = sub['prob_unknown'].to_numpy()
            n_known   = int((y_true == 0).sum())
            n_unknown = int((y_true == 1).sum())

            if n_known == 0 or n_unknown == 0:
                print(f'  fold{fold}: single class (known={n_known}, unk={n_unknown}) — skipping')
                continue

            # Store predictions for ROC plotting
            roc_data[model].append((y_true, y_score))

            ratio_str = f'{n_known/n_unknown:.1f}:1'
            record = {'model': model, 'fold': fold,
                      'n_known': n_known, 'n_unknown': n_unknown,
                      'ratio_k_uk': ratio_str}

            # ── rank ──────────────────────────────────────────────────────
            rm = rank_metrics(y_true, y_score)
            record.update(rm)
            parts = [f'AUROC={rm["auroc"]:.4f}  AUPR={rm["aupr"]:.4f}']

            # ── OSCR (correct-classification-aware, complements AUROC) ──────
            oscr = compute_oscr_curve(sub, pred_sub)
            oscr_data[model].append(oscr)
            if oscr is not None:
                record['oscr_auc'] = oscr['oscr_auc']
                parts.append(f'OSCR={oscr["oscr_auc"]:.4f}')

            print(f'  fold{fold}  ' + '  |  '.join(parts) +
                  f'  (known={n_known}, unk={n_unknown}, ratio={ratio_str})')

            # ── hardcoded ─────────────────────────────────────────────────
            if 'hardcoded' in modes:
                thr = HARDCODED_THRESHOLDS[model][fold]
                m   = metrics_at_threshold(y_true, y_score, thr)
                cm  = binary_cm(y_true, y_score, thr)
                mc  = multiclass_cm(sub, pred_sub, thr)

                record.update({
                    'hard_threshold': thr, 'hard_f1': m['f1'],
                    'hard_precision': m['precision'], 'hard_recall': m['recall'],
                    'hard_precision_known': m['precision_known'],
                    'hard_recall_known': m['recall_known'],
                    'hard_TN': cm['TN'], 'hard_FP': cm['FP'],
                    'hard_FN': cm['FN'], 'hard_TP': cm['TP'],
                })

                print(f'    [hardcoded thr={thr:.2f}]  '
                      f'F1={m["f1"]:.4f}  unk: P={m["precision"]:.4f} R={m["recall"]:.4f}  '
                      f'kn: P={m["precision_known"]:.4f} R={m["recall_known"]:.4f}')
                print(f'    Multi-class CM:')
                print_multiclass_cm(mc, indent='      ')

                mc.to_csv(csv_path.parent / 'cm_hardcoded.csv', index=False)

            # ── oracle ────────────────────────────────────────────────────
            if 'oracle' in modes:
                best = find_best_threshold(y_true, y_score)
                thr  = best['threshold']
                cm   = binary_cm(y_true, y_score, thr)
                mc   = multiclass_cm(sub, pred_sub, thr)

                record.update({
                    'oracle_threshold': thr, 'oracle_f1': best['f1'],
                    'oracle_precision': best['precision'],
                    'oracle_recall': best['recall'],
                    'oracle_precision_known': best['precision_known'],
                    'oracle_recall_known': best['recall_known'],
                    'oracle_TN': cm['TN'], 'oracle_FP': cm['FP'],
                    'oracle_FN': cm['FN'], 'oracle_TP': cm['TP'],
                })

                print(f'    [oracle thr={thr:.4f}]  '
                      f'F1={best["f1"]:.4f}  unk: P={best["precision"]:.4f} R={best["recall"]:.4f}  '
                      f'kn: P={best["precision_known"]:.4f} R={best["recall_known"]:.4f}')

                mc.to_csv(csv_path.parent / 'cm_oracle.csv', index=False)

            records.append(record)

    if not records:
        print('\nNo results found. Run openmax_score_all.py first.')
        return

    df_out = pd.DataFrame(records)

    # ── summary ───────────────────────────────────────────────────────────
    print()
    print('=== Mean ± std across folds ===')

    hcols = []
    if 'rank' in modes:
        hcols += [('AUROC', 'auroc'), ('AUPR', 'aupr'), ('OSCR AUC', 'oscr_auc')]
        plot_option_a_roc_curves(roc_data, Path(args.out).parent)
        plot_oscr_curves(oscr_data, Path(args.out).parent)
    if 'hardcoded' in modes: hcols += [
        ('Hard F1', 'hard_f1'), ('Hard P(unk)', 'hard_precision'),
        ('Hard R(unk)', 'hard_recall'), ('Hard P(kn)', 'hard_precision_known'),
        ('Hard R(kn)', 'hard_recall_known'),
    ]
    if 'oracle' in modes: hcols += [
        ('Oracle F1', 'oracle_f1'), ('Oracle P(unk)', 'oracle_precision'),
        ('Oracle R(unk)', 'oracle_recall'), ('Oracle P(kn)', 'oracle_precision_known'),
        ('Oracle R(kn)', 'oracle_recall_known'),
    ]

    print_summary(df_out, args.models, hcols)

    if 'hardcoded' in modes:
        # remap column names for the per-class printer
        df_tmp = df_out.rename(columns={
            'hard_precision_known': 'precision_known',
            'hard_recall_known': 'recall_known',
            'hard_precision': 'precision',
            'hard_recall': 'recall',
            'hard_f1': 'f1',
        })
        print_per_class_summary(df_tmp, args.models)

    # ── save ──────────────────────────────────────────────────────────────
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_path, index=False)
    print(f'\nSaved → {out_path}')


if __name__ == '__main__':
    main()
