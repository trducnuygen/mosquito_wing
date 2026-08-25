#!/usr/bin/env python
"""
eval_summary.py

Summarise evaluation metrics across three experimental regimes:

  1. Closed-set   — known-species classification on the test split
                    (accuracy, macro F1)
  2. Novelty det. — binary known/unknown detection with OpenMax
                    (AUROC, AUPR, F1, precision, recall at hardcoded threshold)
  3. Open-set     — full (K+1)-class recognition with hardcoded threshold
                    (accuracy, macro F1)

All metrics are reported as mean ± std across 5-fold cross-validation.

Sources:
  results/<model>/fold<n>/predictions.csv   → closed-set
  results/openset_eval.csv                  → novelty detection
  results/openset_mc_eval.csv               → open-set

Usage (from repo root):
    conda run -n vision python eval_summary.py
    conda run -n vision python eval_summary.py --models dinov2 xception

Output:
    results/eval_summary.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

RESULTS_DIR = Path('results')
MODELS      = ['dinov2', 'xception', 'swin_b', 'efficient']
FOLDS       = list(range(5))


# ── closed-set ─────────────────────────────────────────────────────────────────

def closed_set_metrics(df_test: pd.DataFrame) -> dict | None:
    if df_test.empty:
        return None
    acc      = accuracy_score(df_test['y_true'], df_test['y_pred'])
    macro_f1 = f1_score(df_test['y_true'], df_test['y_pred'],
                        average='macro', zero_division=0)
    return {'cs_accuracy': acc, 'cs_macro_f1': macro_f1}

def plot_and_save_confusion_matrix(y_true: list | np.ndarray, 
                                   y_pred: list | np.ndarray, 
                                   model_name: str, 
                                   output_dir: Path):
    """
    Plots and exports aggregated row-normalized ('true') confusion matrix for a model across folds.
    
    Args:
        y_true: Combined ground truth labels across all folds.
        y_pred: Combined predicted labels across all folds.
        model_name: Name of the model (for titles and filenames).
        output_dir: Directory where the figure will be saved.
    """
    labels = sorted(list(set(y_true) | set(y_pred)))
    
    # Force row-wise normalization ('true') for recall per class
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize='true')
    
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    
    disp.plot(cmap='Blues', ax=ax, values_format='.2f', colorbar=True)
    
    ax.set_title(f'Closed-Set Confusion Matrix — {model_name} (Normalized)', fontsize=12, pad=10)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    save_path = output_dir / f'{model_name}_closed_set_cm.pdf'
    plt.savefig(save_path, dpi=800)
    plt.close()
    print(f' Saved CM → {save_path}')


# ── helpers ────────────────────────────────────────────────────────────────────

def _ms(values: pd.Series) -> str:
    return f'{values.mean():.4f} ± {values.std(ddof=0):.4f}'


def _fmt_row(model, cs, nd, os_):
    return {
        'model':          model,
        # closed-set
        'cs_accuracy':    f'{cs["cs_accuracy"].mean():.4f}',
        'cs_accuracy_std':f'{cs["cs_accuracy"].std(ddof=0):.4f}',
        'cs_macro_f1':    f'{cs["cs_macro_f1"].mean():.4f}',
        'cs_macro_f1_std':f'{cs["cs_macro_f1"].std(ddof=0):.4f}',
        # novelty detection
        'nd_auroc':       f'{nd["auroc"].mean():.4f}',
        'nd_auroc_std':   f'{nd["auroc"].std(ddof=0):.4f}',
        'nd_aupr':        f'{nd["aupr"].mean():.4f}',
        'nd_aupr_std':    f'{nd["aupr"].std(ddof=0):.4f}',
        'nd_f1':          f'{nd["hard_f1"].mean():.4f}',
        'nd_f1_std':      f'{nd["hard_f1"].std(ddof=0):.4f}',
        'nd_precision':   f'{nd["hard_precision"].mean():.4f}',
        'nd_precision_std':f'{nd["hard_precision"].std(ddof=0):.4f}',
        'nd_recall':      f'{nd["hard_recall"].mean():.4f}',
        'nd_recall_std':  f'{nd["hard_recall"].std(ddof=0):.4f}',
        'nd_precision_known':   f'{nd["hard_precision_known"].mean():.4f}',
        'nd_precision_known_std':f'{nd["hard_precision_known"].std(ddof=0):.4f}',
        'nd_recall_known':      f'{nd["hard_recall_known"].mean():.4f}',
        'nd_recall_known_std':  f'{nd["hard_recall_known"].std(ddof=0):.4f}',
        # open-set
        'os_accuracy':    f'{os_["accuracy"].mean():.4f}',
        'os_accuracy_std':f'{os_["accuracy"].std(ddof=0):.4f}',
        'os_macro_f1':    f'{os_["macro_f1"].mean():.4f}',
        'os_macro_f1_std':f'{os_["macro_f1"].std(ddof=0):.4f}',
    }


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Summarise closed-set / novelty-detection / open-set metrics')
    parser.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    parser.add_argument('--folds',  nargs='+', type=int, default=FOLDS)
    parser.add_argument('--out', default='results/eval/eval_summary.csv')
    args = parser.parse_args()

    nd_all = pd.read_csv(RESULTS_DIR / 'eval' / 'openset_eval.csv')
    # backward compat: also try old location
    if nd_all.empty:
        nd_all = pd.read_csv(RESULTS_DIR / 'openset_eval.csv')
    nd_all['hard_accuracy'] = (
        (nd_all['hard_TN'] + nd_all['hard_TP']) /
        (nd_all['hard_TN'] + nd_all['hard_FP'] + nd_all['hard_FN'] + nd_all['hard_TP'])
    )
    os_all = pd.read_csv(RESULTS_DIR / 'eval' / 'openset_mc_eval.csv')
    if os_all.empty:
        os_all = pd.read_csv(RESULTS_DIR / 'openset_mc_eval.csv')

    records  = []
    cs_store = {}   # model → list of dicts

    for model in args.models:
        cs_rows = []
        all_y_true = []
        all_y_pred = []

        for fold in args.folds:
            pred_path = RESULTS_DIR / model / f'fold{fold}' / 'predictions.csv'
            if not pred_path.exists():
                print(f'  {model} fold{fold}: predictions.csv not found — skipping')
                continue
            
            df = pd.read_csv(pred_path)
            test_df = df[df['Split'] == 'test']
            
            m = closed_set_metrics(test_df)
            if m:
                cs_rows.append(m)
                # Accumulate predictions across folds for pooled confusion matrix
                all_y_true.extend(test_df['y_true'].tolist())
                all_y_pred.extend(test_df['y_pred'].tolist())

        cs_store[model] = cs_rows

        # Generate and save row-normalized confusion matrix for current model
        print('Debug')
        print(len(all_y_true), len(all_y_pred))
        if all_y_true and all_y_pred:
            plot_and_save_confusion_matrix(
                y_true=all_y_true,
                y_pred=all_y_pred,
                model_name=model,
                output_dir=Path(args.out).parent
            )

    # ── print & collect ───────────────────────────────────────────────────────
    col_w = 24
    sep   = '-' * (len(args.models) * col_w + 14)

    # (display label, internal key, source column in CSV)
    sections = [
        ('Closed-set',        [('Accuracy',  'cs_accuracy',   'cs_accuracy'),
                                ('Macro F1',  'cs_macro_f1',   'cs_macro_f1')]),
        ('Novelty detection', [('AUROC',       'nd_auroc',       'auroc'),
                                ('AUPR',        'nd_aupr',        'aupr'),
                                ('Accuracy',    'nd_accuracy',    'hard_accuracy'),
                                ('F1',          'nd_f1',          'hard_f1'),
                                ('Precision (unk)',  'nd_precision',       'hard_precision'),
                                ('Recall (unk)',     'nd_recall',          'hard_recall'),
                                ('Precision (known)','nd_precision_known', 'hard_precision_known'),
                                ('Recall (known)',   'nd_recall_known',    'hard_recall_known'),
                                ('Test ratio k:uk', None, None)]),
        ('Open-set',          [('Accuracy',   'os_accuracy',   'accuracy'),
                                ('Macro F1',  'os_macro_f1',   'macro_f1')]),
    ]

    # build per-model series for printing
    model_cs = {}
    model_nd = {}
    model_os = {}
    for model in args.models:
        model_cs[model] = pd.DataFrame(cs_store[model])
        model_nd[model] = nd_all[nd_all['model'] == model]
        model_os[model] = os_all[
            (os_all['model'] == model) &
            (os_all['mode']  == 'hardcoded') &
            (os_all['fold']  != 'concat')
        ]

    # header
    header = f'{"Metric":<20}' + ''.join(f'{m:>{col_w}}' for m in args.models)
    print(header)
    print(sep)

    raw_records = {m: {} for m in args.models}

    for section_name, metrics in sections:
        print(f'\n  {section_name}')
        for label, key, src_col in metrics:
            row = f'  {label:<18}'
            for model in args.models:
                if key is None:
                    # Special entry: display the known/unknown ratio from openset_eval
                    nd  = model_nd[model]
                    if not nd.empty and 'ratio_k_uk' in nd.columns:
                        rat = nd['ratio_k_uk'].iloc[0]
                    else:
                        nk = int(nd['n_known'].sum()) if not nd.empty else 0
                        nu = int(nd['n_unknown'].sum()) if not nd.empty else 1
                        rat = f'{nk/nu:.1f}:1' if nu > 0 else 'N/A'
                    cell = f'{rat:>16}'
                    row += f'{cell:>{col_w}}'
                elif key.startswith('cs_'):
                    cs  = model_cs[model]
                    val = cs[src_col].mean() if not cs.empty else float('nan')
                    std = cs[src_col].std(ddof=0) if not cs.empty else float('nan')
                    cell = f'{val:.4f} ± {std:.4f}'
                    row += f'{cell:>{col_w}}'
                    raw_records[model][key]          = val
                    raw_records[model][key + '_std'] = std
                elif key.startswith('nd_'):
                    nd  = model_nd[model]
                    val = nd[src_col].mean() if not nd.empty else float('nan')
                    std = nd[src_col].std(ddof=0) if not nd.empty else float('nan')
                    cell = f'{val:.4f} ± {std:.4f}'
                    row += f'{cell:>{col_w}}'
                    raw_records[model][key]          = val
                    raw_records[model][key + '_std'] = std
                else:
                    os_ = model_os[model]
                    val = os_[src_col].mean() if not os_.empty else float('nan')
                    std = os_[src_col].std(ddof=0) if not os_.empty else float('nan')
                    cell = f'{val:.4f} ± {std:.4f}'
                    row += f'{cell:>{col_w}}'
                    raw_records[model][key]          = val
                    raw_records[model][key + '_std'] = std

            print(row)

    print()

    # ── save CSV ──────────────────────────────────────────────────────────────
    all_keys = [k for _, metrics in sections for label, k, _ in metrics if k is not None]
    csv_cols = ['model']
    for k in all_keys:
        csv_cols += [k, k + '_std']

    out_rows = []
    for model in args.models:
        row = {'model': model}
        row.update(raw_records[model])
        out_rows.append(row)

    df_out = pd.DataFrame(out_rows, columns=csv_cols)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_path, index=False)
    print(f'Saved → {out_path}')


if __name__ == '__main__':
    main()
