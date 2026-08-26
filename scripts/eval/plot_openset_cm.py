#!/usr/bin/env python
"""
plot_openset_cm.py

Generate confusion matrix figures for both Closed-set and Open-set regimes.

1. Closed-set:
   Constructed by pooling 'test' predictions from results/<model>/fold<n>/predictions.csv
   across all folds (0–4).

2. Open-set:
   Loaded from per-model concatenated CMs produced by eval_openset_mc.py
   (results/<model>/cm_<mode>_concat.csv).

Two figures are saved per model for each regime/mode:
  <model>_<mode>_raw.png   — raw sample counts
  <model>_<mode>_norm.png  — row-normalised (cell = % of true class, 0–100)

Usage (from repo root):
    conda run -n vision python plot_openset_cm.py
    conda run -n vision python plot_openset_cm.py --eval-types closed_set
    conda run -n vision python plot_openset_cm.py --modes oracle
    conda run -n vision python plot_openset_cm.py --models dinov2 --fmt pdf

Output:
    results/figure/closedset_cm_all_models_raw.<fmt>
    results/figure/closedset_cm_all_models_norm.<fmt>
    results/figure/<model>_<mode>_raw.<fmt>
    results/figure/<model>_<mode>_norm.<fmt>
"""
import argparse
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

RESULTS_DIR = Path('results')
FIGURE_DIR  = RESULTS_DIR / 'figure'
MODELS      = ['dinov2', 'xception', 'swin_b', 'efficient']
ALL_MODES   = ['hardcoded', 'oracle']
FOLDS       = list(range(5))

# Abbreviated scientific names keyed by the raw species name in CM files.
# Index order (alphabetical known + unknown last) matches the caption numbering.
SPECIES_ABBREV: dict[str, str] = {
    'aedes_aegypti':                    'Ae. aegypti',
    'aedes_albopictus':                 'Ae. albopictus',
    'aedes_annulipes-group':            'Ae. annulipes gr.',
    'aedes_cataphylla':                 'Ae. cataphylla',
    'aedes_cinereus-geminus-pair':      'Ae. cinereus/geminus',
    'aedes_communis-punctor-pair':      'Ae. communis/punctor',
    'aedes_japonicus':                  'Ae. japonicus',
    'aedes_koreicus':                   'Ae. koreicus',
    'aedes_rusticus':                   'Ae. rusticus',
    'aedes_sticticus':                  'Ae. sticticus',
    'aedes_vexans':                     'Ae. vexans',
    'anopheles_claviger-petragnani-pair': 'An. claviger/petragnani',
    'anopheles_maculipennis s.l':       'An. maculipennis s.l.',
    'anopheles_messeae':                'An. messeae',
    'anopheles_stephensi':              'An. stephensi',
    'coquillettidia_richiardii':        'Cq. richiardii',
    'culex_modestus':                   'Cx. modestus',
    'culex_pipiens s.l.-torrentium-pair': 'Cx. pipiens s.l./torrentium',
    'culex_quinquefasciatus':           'Cx. quinquefasciatus',
    'culex_torrentium':                 'Cx. torrentium',
    'culex_tritaeniorhynchus':          'Cx. tritaeniorhynchus',
    'culex_vishnui-group':              'Cx. vishnui gr.',
    'culiseta_morsitans-fumipennis-pair': 'Cs. morsitans/fumipennis',
    'unknown':                          'Unknown',
}

# Index-keyed species names (matches predictions.csv y_true/y_pred integer labels),
# used for the closed-set confusion matrix built from pooled predictions.csv.
SPECIES_IDX_DICT = {
    0: '(0) Ae. aegypti',
    1: '(1) Ae. albopictus',
    2: '(2) Ae. annulipes-group',
    3: '(3) Ae. cataphylla',
    4: '(4) Ae. cinereus-geminus-pair',
    5: '(5) Ae. communis-punctor-pair',
    6: '(6) Ae. japonicus',
    7: '(7) Ae. koreicus',
    8: '(8) Ae. rusticus',
    9: '(9) Ae. sticticus',
    10: '(10) Ae. vexans',
    11: '(11) An. claviger-petragnani-pair',
    12: '(12) An. maculipennis s.l',
    13: '(13) An. messeae',
    14: '(14) An. stephensi',
    15: '(15) Cq. richiardii',
    16: '(16) Cx. modestus',
    17: '(17) Cx. pipiens s.l.-torrentium-pair',
    18: '(18) Cx. quinquefasciatus',
    19: '(19) Cx. torrentium',
    20: '(20) Cx. tritaeniorhynchus',
    21: '(21) Cx. vishnui-group',
    22: '(22) Cs. morsitans-fumipennis-pair',
    23: '(23) Unknown',
}

# Strip out the leading '(n) ' prefix to keep only the clean species name
SPECIES_CLEAN_MAP = {
    k: re.sub(r'^\(\d+\)\s*', '', v) for k, v in SPECIES_IDX_DICT.items()
}


def make_tick_labels(labels: list[str]) -> list[str]:
    """Return 'idx Abbrev' tick strings, e.g. '0 Ae. aegypti', '23 Unknown'."""
    result = []
    for i, name in enumerate(labels):
        abbrev = SPECIES_ABBREV.get(name, name)
        result.append(f'{i} {abbrev}')
    return result


# ── CM loading ─────────────────────────────────────────────────────────────────

def load_closed_set_cm(model: str, folds: list[int]) -> pd.DataFrame | None:
    """Pool predictions.csv across folds for test split and aggregate closed-set CM."""
    all_y_true = []
    all_y_pred = []

    for fold in folds:
        pred_path = RESULTS_DIR / model / f'fold{fold}' / 'predictions.csv'
        if not pred_path.exists():
            continue

        df = pd.read_csv(pred_path)
        test_df = df[df['Split'] == 'test']
        if not test_df.empty:
            all_y_true.extend(test_df['y_true'].tolist())
            all_y_pred.extend(test_df['y_pred'].tolist())

    if not all_y_true:
        return None

    def to_clean_name(label):
        try:
            idx = int(label)
            return SPECIES_CLEAN_MAP.get(idx, str(label))
        except (ValueError, TypeError):
            return re.sub(r'^\(\d+\)\s*', '', str(label))

    clean_y_true = [to_clean_name(y) for y in all_y_true]
    clean_y_pred = [to_clean_name(y) for y in all_y_pred]

    # 23 known species (indices 0..22)
    ordered_labels = [SPECIES_CLEAN_MAP[i] for i in range(23)
                       if SPECIES_CLEAN_MAP[i] in set(clean_y_true) | set(clean_y_pred)]

    cm_arr = confusion_matrix(clean_y_true, clean_y_pred, labels=ordered_labels)
    cm_df = pd.DataFrame(cm_arr, index=ordered_labels, columns=ordered_labels)
    return cm_df.astype(int)


def plot_combined_closed_set_cms(models_cms: dict[str, pd.DataFrame],
                                 normalised: bool,
                                 save_path: Path) -> None:
    """Plot confusion matrices for all 4 models in a single 2x2 grid figure."""
    fig, axes = plt.subplots(2, 2, figsize=(28, 26))
    axes = axes.flatten()

    vmin, vmax = (0, 100) if normalised else (0, None)
    cmap = plt.cm.Blues

    # Get tick labels from the first available dataframe
    first_df = next(iter(models_cms.values()))
    tick_labels = make_tick_labels(list(first_df.index))
    n = len(tick_labels)

    im = None
    for idx, model_name in enumerate(MODELS):
        ax = axes[idx]
        if model_name not in models_cms:
            ax.axis('off')
            continue

        cm_df = models_cms[model_name]
        matrix = (row_normalise(cm_df).values * 100) if normalised else cm_df.values.astype(float)

        im = ax.imshow(matrix, interpolation='nearest', cmap=cmap, vmin=vmin, vmax=vmax)

        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels(tick_labels, fontsize=8)
        ax.set_yticklabels(tick_labels, fontsize=8)
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')

        ax.set_title(f'{model_name.upper()}', fontsize=14, fontweight='bold', pad=10)
        ax.set_xlabel('Predicted label', fontsize=10)
        ax.set_ylabel('True label', fontsize=10)

        # Annotate cells
        thresh = matrix.max() / 2.0 if matrix.max() > 0 else 1.0
        for i in range(n):
            for j in range(n):
                val = matrix[i, j]
                text = f'{val:.1f}' if normalised else str(int(val))
                ax.text(j, i, text, ha='center', va='center', fontsize=6,
                        color='white' if val > thresh else 'black')

    # Add shared colorbar
    fig.subplots_adjust(right=0.92, hspace=0.3, wspace=0.25)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.02, 0.7])
    if im is not None:
        fig.colorbar(im, cax=cbar_ax)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=500, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved Combined Closed-Set CM → {save_path}')


def load_cm_square(cm_path: Path) -> pd.DataFrame | None:
    """
    Load cm_<mode>_concat.csv and return a square (K+1)×(K+1) integer DataFrame.
    All unknown-species true rows are summed into a single 'unknown' row.
    """
    df = pd.read_csv(cm_path)

    # concat CM saved by eval_openset_mc.py: Species_Name as first col, no y_bin
    # raw per-fold CM from eval_openset.py: has both Species_Name and y_bin
    if 'y_bin' in df.columns:
        # raw per-fold format — aggregate unknown rows
        pred_cols  = [c for c in df.columns if c not in ('Species_Name', 'y_bin')]
        known_rows = df[df['y_bin'] == 0][['Species_Name'] + pred_cols].copy()
        unk_rows   = df[df['y_bin'] == 1][pred_cols].copy()

        if unk_rows.empty:
            return None

        unk_agg = unk_rows.sum().to_frame().T
        unk_agg.insert(0, 'Species_Name', 'unknown')

        cm_df = pd.concat([known_rows, unk_agg], ignore_index=True)
        cm_df = cm_df.set_index('Species_Name')
    else:
        # already-square format (first column is the row index / Species_Name)
        cm_df = df.set_index(df.columns[0])

    if 'unknown' not in cm_df.columns:
        cm_df['unknown'] = 0

    ordered = sorted([c for c in cm_df.index if c != 'unknown']) + ['unknown']
    cm_df   = cm_df.reindex(index=ordered, columns=ordered, fill_value=0)
    return cm_df.astype(int)


def row_normalise(cm: pd.DataFrame) -> pd.DataFrame:
    row_sums = cm.sum(axis=1).replace(0, np.nan)
    return cm.div(row_sums, axis=0).fillna(0.0)


# ── plotting ───────────────────────────────────────────────────────────────────

def plot_cm(matrix: np.ndarray, tick_labels: list[str],
            normalised: bool, save_path: Path,
            figsize: tuple = (22, 20)) -> None:
    """
    Plot a square confusion matrix and save to disk.

    Rows = true class (y-axis), columns = predicted class (x-axis).
    For normalised figures, matrix values should already be in % (0–100).
    """
    fig, ax = plt.subplots(figsize=figsize)

    vmin, vmax = (0, 100) if normalised else (None, None)
    cmap = plt.cm.Blues
    im   = ax.imshow(matrix, interpolation='nearest', cmap=cmap,
                     vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    n = len(tick_labels)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(tick_labels, fontsize=9)
    ax.set_yticklabels(tick_labels, fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')

    ax.set_xlabel('Predicted label', fontsize=13)
    ax.set_ylabel('True label',      fontsize=13)

    # annotate cells
    thresh = matrix.max() / 2.0
    for i in range(n):
        for j in range(n):
            val  = matrix[i, j]
            text = f'{val:.1f}' if normalised else str(int(val))
            ax.text(j, i, text,
                    ha='center', va='center', fontsize=8,
                    color='white' if val > thresh else 'black')

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {save_path}')


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Plot closed-set and open-set confusion matrices per model/mode')
    parser.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    parser.add_argument('--modes',  nargs='+', default=ALL_MODES, choices=ALL_MODES)
    parser.add_argument('--eval-types', nargs='+', default=['closed_set', 'open_set'],
                        choices=['closed_set', 'open_set'],
                        help='Which confusion matrices to generate (default: both)')
    parser.add_argument('--folds',  nargs='+', type=int, default=FOLDS)
    parser.add_argument('--fmt',    default='png', choices=['png', 'pdf', 'svg', 'tiff'],
                        help='Output figure format (default: png)')
    args = parser.parse_args()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Closed-set CMs (combined 2x2 grid across models) ──
    if 'closed_set' in args.eval_types:
        print('\n── Generating combined closed-set CMs (2x2 grid) ──')
        cs_models_store = {}
        for model in args.models:
            cm_cs = load_closed_set_cm(model, args.folds)
            if cm_cs is not None:
                cs_models_store[model] = cm_cs

        if cs_models_store:
            plot_combined_closed_set_cms(
                models_cms=cs_models_store,
                normalised=False,
                save_path=FIGURE_DIR / f'closedset_cm_all_models_raw.{args.fmt}',
            )
            plot_combined_closed_set_cms(
                models_cms=cs_models_store,
                normalised=True,
                save_path=FIGURE_DIR / f'closedset_cm_all_models_norm.{args.fmt}',
            )

    # ── 2. Open-set CMs (individual figures, per model/mode) ──
    if 'open_set' in args.eval_types:
        for model in args.models:
            print(f'\n── Open-set {model} ──')

            for mode in args.modes:
                cm_path = RESULTS_DIR / model / f'cm_{mode}_concat.csv'
                if not cm_path.exists():
                    print(f'  [{mode}]: cm_{mode}_concat.csv not found — skipping')
                    print(f'           Run eval_openset_mc.py first.')
                    continue

                cm = load_cm_square(cm_path)
                if cm is None:
                    print(f'  [{mode}]: could not parse CM — skipping')
                    continue

                tick_labels = make_tick_labels(list(cm.index))
                cm_raw      = cm.values.astype(float)
                cm_norm_pct = row_normalise(cm).values * 100  # 0–100 %

                # raw counts
                plot_cm(
                    matrix      = cm_raw,
                    tick_labels = tick_labels,
                    normalised  = False,
                    save_path   = FIGURE_DIR / f'{model}_{mode}_raw.{args.fmt}',
                )

                # row-normalised (%)
                plot_cm(
                    matrix      = cm_norm_pct,
                    tick_labels = tick_labels,
                    normalised  = True,
                    save_path   = FIGURE_DIR / f'{model}_{mode}_norm.{args.fmt}',
                )

    print(f'\nAll requested figures saved to {FIGURE_DIR}/')


if __name__ == '__main__':
    main()
