#!/usr/bin/env python
"""
eval_openset_mc.py

Multi-class open-set evaluation from the per-fold confusion matrices produced
by eval_openset.py (cm_hardcoded.csv / cm_oracle.csv).

Each CM is (K + n_unknown_species) × (K + 1).  This script aggregates the
unknown-species rows into a single 'unknown' class, giving a square
(K+1) × (K+1) matrix, then derives standard per-class and aggregate metrics.

In addition to per-fold results, a concat CM is produced per model per mode
by summing raw counts across all folds.  Metrics computed on the concat CM
avoid the averaging-of-averages issue present in mean ± std.

Note: The tune/unknown_tune splits have been merged into test/unknown_test.

The tune mode has been removed.

Per-class metrics  (precision, recall, F1, support) are reported for every
known species plus the 'unknown' class.

Aggregate metrics:
  accuracy        — overall (all K+1 classes)
  known_accuracy  — closed-set accuracy on known samples only
  macro_f1        — unweighted mean F1 across K+1 classes
  weighted_f1     — support-weighted mean F1

Usage (from repo root):
    conda run -n vision python eval_openset_mc.py
    conda run -n vision python eval_openset_mc.py --modes oracle
    conda run -n vision python eval_openset_mc.py --models dinov2 --folds 0 1

Output:
    results/openset_mc_eval.csv              — per-fold + concat aggregate metrics
    results/openset_mc_eval_per_class.csv    — per-fold + concat per-class metrics
    results/<model>/cm_<mode>_concat.csv     — summed CM across folds per model/mode
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path('results')
MODELS      = ['dinov2', 'xception', 'swin_b', 'efficient']
ALL_MODES   = ['hardcoded', 'oracle']


# ── CM loading ─────────────────────────────────────────────────────────────────

def load_cm_square(cm_path: Path) -> pd.DataFrame | None:
    """
    Load cm_<mode>.csv and return a square (K+1) × (K+1) DataFrame.

    Rows and columns are both indexed by class name (known species + 'unknown').
    All unknown-species true rows are summed into a single 'unknown' row.
    """
    df = pd.read_csv(cm_path)

    pred_cols = [c for c in df.columns if c not in ('Species_Name', 'y_bin')]
    if not pred_cols:
        return None

    known_rows = df[df['y_bin'] == 0][['Species_Name'] + pred_cols].copy()
    unk_rows   = df[df['y_bin'] == 1][pred_cols].copy()

    if unk_rows.empty:
        return None

    unk_agg = unk_rows.sum().to_frame().T
    unk_agg.insert(0, 'Species_Name', 'unknown')

    cm_df = pd.concat([known_rows, unk_agg], ignore_index=True)
    cm_df = cm_df.set_index('Species_Name')

    if 'unknown' not in cm_df.columns:
        cm_df['unknown'] = 0

    ordered = sorted([c for c in cm_df.index if c != 'unknown']) + ['unknown']
    cm_df   = cm_df.reindex(index=ordered, columns=ordered, fill_value=0)

    return cm_df.astype(int)


# ── helpers ────────────────────────────────────────────────────────────────────

def _row_normalise(cm: pd.DataFrame) -> pd.DataFrame:
    row_sums = cm.sum(axis=1).replace(0, np.nan)
    return cm.div(row_sums, axis=0).fillna(0.0)


# ── metrics ────────────────────────────────────────────────────────────────────

def per_class_metrics(cm: pd.DataFrame) -> pd.DataFrame:
    """
    Compute precision, recall, F1, support for each class from a square CM.
    Rows = true class, columns = predicted class.
    """
    records = []
    for cls in cm.index:
        tp      = int(cm.loc[cls, cls])
        fn      = int(cm.loc[cls].sum()) - tp
        fp      = int(cm[cls].sum()) - tp
        support = int(cm.loc[cls].sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)

        records.append({
            'class':     cls,
            'precision': round(precision, 4),
            'recall':    round(recall,    4),
            'f1':        round(f1,        4),
            'support':   support,
        })

    return pd.DataFrame(records)


def aggregate_metrics(cm: pd.DataFrame) -> dict:
    """Overall accuracy, known-only accuracy, macro F1, weighted F1."""
    pc    = per_class_metrics(cm)
    total = cm.values.sum()

    accuracy = cm.values.diagonal().sum() / total if total > 0 else 0.0

    known_cls     = [c for c in cm.index if c != 'unknown']
    known_total   = cm.loc[known_cls].values.sum()
    known_correct = sum(int(cm.loc[c, c]) for c in known_cls)
    known_accuracy = known_correct / known_total if known_total > 0 else 0.0

    macro_f1    = float(pc['f1'].mean())
    weighted_f1 = float((pc['f1'] * pc['support']).sum() / pc['support'].sum()
                        if pc['support'].sum() > 0 else 0.0)

    return {
        'accuracy':       round(accuracy,       4),
        'known_accuracy': round(known_accuracy, 4),
        'macro_f1':       round(macro_f1,       4),
        'weighted_f1':    round(weighted_f1,    4),
    }


# ── console helpers ────────────────────────────────────────────────────────────

def print_per_class(pc: pd.DataFrame, indent: str = '    ') -> None:
    sp_w   = max(pc['class'].str.len().max(), 7)
    header = (f'{indent}{"class":<{sp_w}}  {"precision":>10}  '
              f'{"recall":>8}  {"f1":>8}  {"support":>8}')
    print(header)
    print(indent + '-' * (len(header) - len(indent)))

    for _, row in pc[pc['class'] != 'unknown'].iterrows():
        print(f'{indent}{row["class"]:<{sp_w}}  {row["precision"]:>10.4f}  '
              f'{row["recall"]:>8.4f}  {row["f1"]:>8.4f}  {row["support"]:>8}')

    if not pc[pc['class'] == 'unknown'].empty:
        print()
        for _, row in pc[pc['class'] == 'unknown'].iterrows():
            print(f'{indent}{row["class"]:<{sp_w}}  {row["precision"]:>10.4f}  '
                  f'{row["recall"]:>8.4f}  {row["f1"]:>8.4f}  {row["support"]:>8}')


def _process_cm(cm, model, fold_label, mode, agg_records, pc_records):
    """Compute metrics and append records for one CM (fold or concat)."""
    agg = aggregate_metrics(cm)
    pc  = per_class_metrics(cm)

    print(f'\n  {fold_label} [{mode}]  '
          f'acc={agg["accuracy"]:.4f}  '
          f'known_acc={agg["known_accuracy"]:.4f}  '
          f'macro_F1={agg["macro_f1"]:.4f}  '
          f'weighted_F1={agg["weighted_f1"]:.4f}')
    print_per_class(pc, indent='    ')

    agg_records.append({'model': model, 'fold': fold_label, 'mode': mode, **agg})
    for _, row in pc.iterrows():
        pc_records.append({
            'model':     model,
            'fold':      fold_label,
            'mode':      mode,
            'class':     row['class'],
            'precision': row['precision'],
            'recall':    row['recall'],
            'f1':        row['f1'],
            'support':   row['support'],
        })


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Multi-class open-set evaluation from confusion matrix CSVs')
    parser.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    parser.add_argument('--folds',  nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--modes',  nargs='+', default=ALL_MODES, choices=ALL_MODES)
    parser.add_argument('--out',           default='results/eval/openset_mc_eval.csv')
    parser.add_argument('--out-per-class', default='results/eval/openset_mc_eval_per_class.csv')
    args = parser.parse_args()

    agg_records = []
    pc_records  = []

    for model in args.models:
        print(f'\n── {model} ──')

        # accumulate raw CMs per mode for concat
        concat_cms: dict[str, pd.DataFrame | None] = {m: None for m in args.modes}

        for fold in args.folds:
            fold_dir = RESULTS_DIR / model / f'fold{fold}'

            for mode in args.modes:
                cm_path = fold_dir / f'cm_{mode}.csv'
                if not cm_path.exists():
                    print(f'  fold{fold} [{mode}]: cm_{mode}.csv not found — skipping')
                    continue

                cm = load_cm_square(cm_path)
                if cm is None:
                    print(f'  fold{fold} [{mode}]: could not parse CM — skipping')
                    continue

                # accumulate for concat (align on index/columns in case folds differ)
                if concat_cms[mode] is None:
                    concat_cms[mode] = cm.copy()
                else:
                    concat_cms[mode] = concat_cms[mode].add(cm, fill_value=0).astype(int)

                _process_cm(cm, model, f'fold{fold}', mode, agg_records, pc_records)

                norm_path = fold_dir / f'cm_{mode}_norm.csv'
                _row_normalise(cm).round(4).to_csv(norm_path)

        # ── concat CM per mode ─────────────────────────────────────────────────
        model_dir = RESULTS_DIR / model
        for mode in args.modes:
            cm_concat = concat_cms[mode]
            if cm_concat is None:
                continue

            print(f'\n  ── concat [{mode}] ──')
            _process_cm(cm_concat, model, 'concat', mode, agg_records, pc_records)

            concat_path = model_dir / f'cm_{mode}_concat.csv'
            cm_concat.to_csv(concat_path)
            print(f'  Saved concat CM → {concat_path}')

            concat_norm_path = model_dir / f'cm_{mode}_concat_norm.csv'
            _row_normalise(cm_concat).round(4).to_csv(concat_norm_path)
            print(f'  Saved concat norm CM → {concat_norm_path}')

    if not agg_records:
        print('\nNo CM files found. Run eval_openset.py first.')
        return

    df_agg = pd.DataFrame(agg_records)
    df_pc  = pd.DataFrame(pc_records)

    # ── summary ────────────────────────────────────────────────────────────────
    fold_rows   = df_agg[df_agg['fold'] != 'concat']
    concat_rows = df_agg[df_agg['fold'] == 'concat']

    for mode in args.modes:
        sub_mode   = fold_rows[fold_rows['mode'] == mode]
        sub_concat = concat_rows[concat_rows['mode'] == mode]
        if sub_mode.empty and sub_concat.empty:
            continue

        print(f'\n=== [{mode}] summary ===')
        print(f'{"Model":<12}  {"Mean acc":>14}  {"Mean known acc":>16}  '
              f'{"Mean macro F1":>15}  {"Concat acc":>12}  '
              f'{"Concat known acc":>18}  {"Concat macro F1":>16}')
        print('-' * 110)

        for model in args.models:
            fold_m   = sub_mode[sub_mode['model'] == model]
            concat_m = sub_concat[sub_concat['model'] == model]
            if fold_m.empty:
                continue

            def _ms(col):
                m, s = fold_m[col].mean(), fold_m[col].std(ddof=0)
                return f'{m:.4f}±{s:.4f}'

            def _cv(col):
                if concat_m.empty or col not in concat_m.columns:
                    return 'N/A'
                return f'{concat_m[col].iloc[0]:.4f}'

            print(f'{model:<12}  {_ms("accuracy"):>14}  {_ms("known_accuracy"):>16}  '
                  f'{_ms("macro_f1"):>15}  {_cv("accuracy"):>12}  '
                  f'{_cv("known_accuracy"):>18}  {_cv("macro_f1"):>16}')

    # ── save ───────────────────────────────────────────────────────────────────
    out_path    = Path(args.out)
    out_pc_path = Path(args.out_per_class)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_agg.to_csv(out_path,    index=False)
    df_pc.to_csv(out_pc_path,  index=False)
    print(f'\nSaved → {out_path}')
    print(f'Saved → {out_pc_path}')


if __name__ == '__main__':
    main()
