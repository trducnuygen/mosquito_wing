#!/usr/bin/env python
"""
eval_openset_mc_norm.py

Multi-class open-set evaluation using row-normalized confusion matrices.

Loads cm_<mode>.csv files produced by eval_openset.py, aggregates unknown-species
rows into one 'unknown' class (giving a square (K+1)×(K+1) CM), then row-normalises
so each cell represents a fraction of the true class.

Metrics are computed from the normalised values using the same TP/FN/FP formulas
as eval_openset_mc.py.  With row normalisation, row sums = 1, so:

    tp_norm  = cm_norm[cls, cls]          # = recall directly
    fn_norm  = 1.0 - tp_norm             # row sum - diagonal
    fp_norm  = cm_norm[:, cls].sum() - tp_norm  # col sum - diagonal
    support  = 1.0  (all classes equal in normalised space)

    precision = tp_norm / (tp_norm + fp_norm)
    recall    = tp_norm / (tp_norm + fn_norm)  = tp_norm
    f1        = 2 * P * R / (P + R)

Weighted F1 is omitted: with support = 1 for all classes it reduces to macro F1.

Note: The tune/unknown_tune splits have been merged into test/unknown_test.
The tune mode has been removed.

Usage (from repo root):
    conda run -n vision python eval_openset_mc_norm.py
    conda run -n vision python eval_openset_mc_norm.py --modes oracle
    conda run -n vision python eval_openset_mc_norm.py --models dinov2 --folds 0 1

Output:
    results/<model>/fold<n>/cm_<mode>_norm.csv   — row-normalised CM per fold
    results/openset_mc_eval_norm.csv             — per-fold aggregate metrics
    results/openset_mc_eval_norm_per_class.csv   — per-fold per-class metrics
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path('results')
MODELS      = ['dinov2', 'xception', 'swin_b', 'efficient']
ALL_MODES   = ['hardcoded', 'oracle']


# ── CM helpers ─────────────────────────────────────────────────────────────────

def load_cm_square(cm_path: Path) -> pd.DataFrame | None:
    """
    Load cm_<mode>.csv and return a square (K+1)×(K+1) integer DataFrame.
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
    return cm_df.reindex(index=ordered, columns=ordered, fill_value=0).astype(int)


def row_normalise(cm: pd.DataFrame) -> pd.DataFrame:
    """Divide each row by its row sum. Zero-sum rows stay zero."""
    row_sums = cm.sum(axis=1).replace(0, np.nan)
    return cm.div(row_sums, axis=0).fillna(0.0)


# ── metrics ────────────────────────────────────────────────────────────────────

def per_class_metrics(cm_norm: pd.DataFrame, cm_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Compute precision, recall, F1 from the normalised CM.
    Support is taken from the raw CM (true class size) for reporting only —
    it does not affect precision, recall, or F1.
    """
    records = []
    for cls in cm_norm.index:
        tp_norm = float(cm_norm.loc[cls, cls])
        fn_norm = 1.0 - tp_norm                          # row sum = 1
        fp_norm = float(cm_norm[cls].sum()) - tp_norm    # col sum - diag

        precision = tp_norm / (tp_norm + fp_norm) if (tp_norm + fp_norm) > 0 else 0.0
        recall    = tp_norm                               # = tp / (tp + fn) = tp / 1
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)

        records.append({
            'class':     cls,
            'precision': round(precision, 4),
            'recall':    round(recall,    4),
            'f1':        round(f1,        4),
            'support':   int(cm_raw.loc[cls].sum()),
        })
    return pd.DataFrame(records)


def aggregate_metrics(cm_norm: pd.DataFrame, cm_raw: pd.DataFrame,
                      pc: pd.DataFrame) -> dict:
    """Overall accuracy, known-only accuracy, macro F1 (no weighted F1)."""
    total   = cm_raw.values.sum()
    correct = int(np.diag(cm_raw.values).sum())
    accuracy = correct / total if total > 0 else 0.0

    known_cls     = [c for c in cm_raw.index if c != 'unknown']
    known_total   = cm_raw.loc[known_cls].values.sum()
    known_correct = sum(int(cm_raw.loc[c, c]) for c in known_cls)
    known_accuracy = known_correct / known_total if known_total > 0 else 0.0

    macro_f1 = float(pc['f1'].mean())

    return {
        'accuracy':       round(accuracy,       4),
        'known_accuracy': round(known_accuracy, 4),
        'macro_f1':       round(macro_f1,       4),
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
    print()
    for _, row in pc[pc['class'] == 'unknown'].iterrows():
        print(f'{indent}{row["class"]:<{sp_w}}  {row["precision"]:>10.4f}  '
              f'{row["recall"]:>8.4f}  {row["f1"]:>8.4f}  {row["support"]:>8}')


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Multi-class open-set eval from row-normalised confusion matrices')
    parser.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    parser.add_argument('--folds',  nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--modes',  nargs='+', default=ALL_MODES, choices=ALL_MODES)
    parser.add_argument('--out',           default='results/openset_mc_eval_norm.csv')
    parser.add_argument('--out-per-class', default='results/openset_mc_eval_norm_per_class.csv')
    args = parser.parse_args()

    agg_records = []
    pc_records  = []

    for model in args.models:
        print(f'\n── {model} ──')

        for fold in args.folds:
            fold_dir = RESULTS_DIR / model / f'fold{fold}'

            for mode in args.modes:
                cm_path = fold_dir / f'cm_{mode}.csv'
                if not cm_path.exists():
                    print(f'  fold{fold} [{mode}]: cm_{mode}.csv not found — skipping')
                    continue

                cm_raw = load_cm_square(cm_path)
                if cm_raw is None:
                    print(f'  fold{fold} [{mode}]: could not parse CM — skipping')
                    continue

                cm_norm = row_normalise(cm_raw)

                # save normalised CM
                norm_path = fold_dir / f'cm_{mode}_norm.csv'
                cm_norm.round(4).to_csv(norm_path)

                pc  = per_class_metrics(cm_norm, cm_raw)
                agg = aggregate_metrics(cm_norm, cm_raw, pc)

                print(f'\n  fold{fold} [{mode}]  '
                      f'acc={agg["accuracy"]:.4f}  '
                      f'known_acc={agg["known_accuracy"]:.4f}  '
                      f'macro_F1={agg["macro_f1"]:.4f}')
                print_per_class(pc, indent='    ')

                agg_records.append({
                    'model': model, 'fold': fold, 'mode': mode, **agg,
                })
                for _, row in pc.iterrows():
                    pc_records.append({
                        'model':     model,
                        'fold':      fold,
                        'mode':      mode,
                        'class':     row['class'],
                        'precision': row['precision'],
                        'recall':    row['recall'],
                        'f1':        row['f1'],
                        'support':   row['support'],
                    })

    if not agg_records:
        print('\nNo CM files found. Run eval_openset.py first.')
        return

    df_agg = pd.DataFrame(agg_records)
    df_pc  = pd.DataFrame(pc_records)

    # ── summary ────────────────────────────────────────────────────────────────
    print()
    print('=== Mean ± std across folds ===')

    for mode in args.modes:
        sub = df_agg[df_agg['mode'] == mode]
        if sub.empty:
            continue
        print(f'\n  [{mode}]')
        print(f'  {"Model":<12}  {"Accuracy":>14}  {"Known acc":>14}  {"Macro F1":>14}')
        print('  ' + '-' * 58)

        for model in args.models:
            rows = sub[sub['model'] == model]
            if rows.empty:
                continue

            def _ms(col):
                m, s = rows[col].mean(), rows[col].std(ddof=0)
                return f'{m:.4f} ± {s:.4f}'

            print(f'  {model:<12}  {_ms("accuracy"):>14}  '
                  f'{_ms("known_accuracy"):>14}  {_ms("macro_f1"):>14}')

    # ── save ───────────────────────────────────────────────────────────────────
    out_path    = Path(args.out)
    out_pc_path = Path(args.out_per_class)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_agg.to_csv(out_path,    index=False)
    df_pc.to_csv(out_pc_path,  index=False)
    print(f'\nSaved → {out_path}')
    print(f'Saved → {out_pc_path}')
    print(f'Normalised CMs saved → results/<model>/fold<n>/cm_<mode>_norm.csv')


if __name__ == '__main__':
    main()
