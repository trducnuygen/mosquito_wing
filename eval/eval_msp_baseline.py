#!/usr/bin/env python
"""
eval_msp_baseline.py — Maximum Softmax Probability (MSP) baseline for OSR.

Uses closed-set predictions from predict_all.py as the OOD scoring function.
MSP = 1 - max_c P(y=c|x) — lower confidence → more likely unknown.
Compares against OpenMax to measure the value of Weibull calibration.

Two modes (combinable, default: both):
  rank   — AUROC, AUPR (always computed).
  oracle — Best-F1 threshold on the test set (upper bound).

Usage (from repo root):
    conda run -n vision python scripts/eval/eval_msp_baseline.py
    conda run -n vision python scripts/eval/eval_msp_baseline.py --modes rank
    conda run -n vision python scripts/eval/eval_msp_baseline.py --models dinov2 --folds 0 1

Output:
    results/eval/msp_eval.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.eval.common import (
    RESULTS_DIR, MODELS, merge_splits,
    find_best_threshold, metrics_at_threshold, binary_cm,
    rank_metrics, print_summary,
)


def main():
    parser = argparse.ArgumentParser(description='MSP baseline for open-set recognition')
    parser.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    parser.add_argument('--folds',  nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--modes',  nargs='+', default=['rank', 'oracle'],
                        choices=['rank', 'oracle'])
    parser.add_argument('--out', default='results/eval/msp_eval.csv')
    args = parser.parse_args()

    modes = set(args.modes)
    records = []

    for model in args.models:
        print(f'\n── {model} (MSP baseline) ──')
        for fold in args.folds:
            csv_path = RESULTS_DIR / model / f'fold{fold}' / 'predictions.csv'
            if not csv_path.exists():
                print(f'  fold{fold}: predictions.csv not found — skipping')
                continue

            df = pd.read_csv(csv_path)
            sub = merge_splits(df)

            if sub.empty:
                print(f'  fold{fold}: no test-split rows — skipping')
                continue

            # MSP = 1 - max(softmax)
            score_cols = [c for c in df.columns if c.startswith('score_')]
            if not score_cols:
                print(f'  fold{fold}: no score_* columns — skipping')
                continue

            max_prob  = sub[score_cols].max(axis=1).to_numpy()
            msp_score = 1.0 - max_prob

            # y_bin: unknown_test → 1, test → 0
            y_true = (sub['Split'] == 'unknown_test').astype(int).to_numpy()

            n_known   = int((y_true == 0).sum())
            n_unknown = int((y_true == 1).sum())

            if n_known == 0 or n_unknown == 0:
                print(f'  fold{fold}: single class — skipping')
                continue

            ratio_str = f'{n_known/n_unknown:.1f}:1'
            record = {'model': model, 'fold': fold,
                      'n_known': n_known, 'n_unknown': n_unknown,
                      'ratio_k_uk': ratio_str}

            # rank
            rm = rank_metrics(y_true, msp_score)
            record.update(rm)
            print(f'  fold{fold}  AUROC={rm["auroc"]:.4f}  AUPR={rm["aupr"]:.4f}  '
                  f'(known={n_known}, unk={n_unknown}, ratio={ratio_str})')

            # oracle
            if 'oracle' in modes:
                best = find_best_threshold(y_true, msp_score)
                thr  = best['threshold']
                cm   = binary_cm(y_true, msp_score, thr)
                record.update({
                    'oracle_threshold': thr, 'oracle_f1': best['f1'],
                    'oracle_precision': best['precision'],
                    'oracle_recall': best['recall'],
                    'oracle_precision_known': best['precision_known'],
                    'oracle_recall_known': best['recall_known'],
                    'oracle_TN': cm['TN'], 'oracle_FP': cm['FP'],
                    'oracle_FN': cm['FN'], 'oracle_TP': cm['TP'],
                })
                print(f'    [oracle thr={thr:.4f}]  F1={best["f1"]:.4f}  '
                      f'unk: P={best["precision"]:.4f} R={best["recall"]:.4f}  '
                      f'kn: P={best["precision_known"]:.4f} R={best["recall_known"]:.4f}')

            records.append(record)

    if not records:
        print('\nNo results found. Run predict_all.py first.')
        return

    df_out = pd.DataFrame(records)
    print()
    print('=== Mean ± std across folds ===')

    hcols = [('AUROC', 'auroc'), ('AUPR', 'aupr')]
    if 'oracle' in modes:
        hcols += [('Oracle Thr', 'oracle_threshold'), ('Oracle F1', 'oracle_f1'),
                  ('Oracle P(unk)', 'oracle_precision'), ('Oracle R(unk)', 'oracle_recall'),
                  ('Oracle P(kn)', 'oracle_precision_known'), ('Oracle R(kn)', 'oracle_recall_known')]
    print_summary(df_out, args.models, hcols)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_path, index=False)
    print(f'\nSaved → {out_path}')


if __name__ == '__main__':
    main()
