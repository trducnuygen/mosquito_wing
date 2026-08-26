#!/usr/bin/env python
"""
openset_per_genus.py -- Per-genus breakdown of Unknown-class recall and precision.

Problem (from review):
  The Unknown class pools all unseen taxa into one category, and the unknown
  split is dominated by Anopheles (N=490 out of 1004). Unknown-class recall
  figures are not comparable across architectures if the unknown composition
  is held constant but the known-class feature spaces differ per architecture.

This script:
  1. Reads openmax_scores.csv (all folds, all models).
  2. Extracts genus from the Id path for unknown_test samples.
  3. For known test samples, maps Species_Name -> genus via the AllFolds CSV.
  4. Computes per-genus Unknown recall, precision, F1, and support for each
     model/fold at the chosen threshold (hardcoded or oracle).
  5. Outputs summary CSVs: results/openset_per_genus.csv

Note: The tune/unknown_tune splits have been merged into test/unknown_test.
The test set now includes both original test and tune samples.

Usage (from WSL where conda environment is available):
    conda run -n vision python openset_per_genus.py
    conda run -n vision python openset_per_genus.py --mode oracle
    conda run -n vision python openset_per_genus.py --models dinov2 efficient

    Note: conda is available in WSL, not in Windows PowerShell/cmd.
    The script uses only numpy + csv (no sklearn/pandas dependency),
    so it can also run with any Python 3 with numpy installed.

Output:
    results/openset_per_genus.csv           # Per-fold, per-genus metrics
    results/openset_per_genus_summary.csv   # Mean +/- std across folds
"""

import argparse
import csv
from pathlib import Path

import numpy as np

RESULTS_DIR = Path("results")
MODELS = ["dinov2", "xception", "swin_b", "efficient"]
GENUS_NAMES = [
    "aedes", "anopheles", "culex", "coquillettidia",
    "culiseta", "mansonia", "armigeres", "toxorhynchites", "uranotaenia",
]
UNKNOWN_GENERA = GENUS_NAMES  # all 9 appear in unknown_test

HARDCODED_THRESHOLDS = {
    "dinov2":    {0: 0.2, 1: 0.2, 2: 0.2, 3: 0.2, 4: 0.2},
    "xception":  {0: 0.2, 1: 0.15, 2: 0.2, 3: 0.2, 4: 0.2},
    "swin_b":    {0: 0.15, 1: 0.15, 2: 0.15, 3: 0.2, 4: 0.15},
    "efficient": {0: 0.1, 1: 0.1, 2: 0.1, 3: 0.1, 4: 0.1},
}

TEST_SPLITS = {"test", "unknown_test"}


# ── file I/O helpers (no pandas) ──────────────────────────────────────────

def _read_csv(path):
    """Read CSV as list of dicts."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def _write_csv(path, records):
    """Write list of dicts to CSV, creating parent dirs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        if records:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
    print(f"  Saved -> {path}")


def _filter_split(rows, splits):
    return [r for r in rows if r["Split"] in splits]


# ── genus extraction ──────────────────────────────────────────────────────

def extract_genus_from_path(filepath):
    """Extract genus name from a path like 'small_wing\\aedes\\aegypti\\...'."""
    p = filepath.replace("\\", "/")
    parts = p.split("/")
    for part in parts:
        if part in GENUS_NAMES:
            return part
    return "other"


def build_species_to_genus_map(allfolds_path):
    """Build {Species_Name -> genus} from the master CSV."""
    mapping = {}
    with open(allfolds_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sp = row["Species_Name"]
            genus = row["Genus_Name"]
            if sp not in mapping:
                mapping[sp] = genus
    return mapping


# ── binary classification metrics (numpy-only) ────────────────────────────

def _precision(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def _recall(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def _f1(y_true, y_pred):
    p = _precision(y_true, y_pred)
    r = _recall(y_true, y_pred)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def evaluate_at_threshold(y_true, y_score, threshold):
    y_pred = (y_score >= threshold).astype(int)
    return {
        "precision": _precision(y_true, y_pred),
        "recall": _recall(y_true, y_pred),
        "f1": _f1(y_true, y_pred),
    }


def compute_per_genus_metrics(y_true, y_score, genera, threshold, genus_list):
    """
    For each genus in genus_list, compute precision, recall, F1 for
    unknown detection (pos_label=1).
    """
    y_pred = (y_score >= threshold).astype(int)
    metrics = {}
    for genus in genus_list:
        mask = np.array([g == genus for g in genera], dtype=bool)
        n = int(mask.sum())
        if n == 0:
            metrics[genus] = {"support": 0, "unknown_support": 0,
                              "precision": None, "recall": None, "f1": None}
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        n_unknown = int(yt.sum())
        if n_unknown == 0:
            metrics[genus] = {"support": n, "unknown_support": 0,
                              "precision": None, "recall": None, "f1": None}
            continue
        metrics[genus] = {"support": n, "unknown_support": n_unknown,
                          "precision": _precision(yt, yp),
                          "recall": _recall(yt, yp),
                          "f1": _f1(yt, yp)}
    return metrics


def best_threshold_on_set(y_true, y_score):
    """Sweep all unique scores, return threshold maximising F1."""
    candidates = np.unique(y_score)
    best_f1v, best_thr = -1.0, float(candidates[0])
    for thr in candidates:
        yp = (y_score >= thr).astype(int)
        f1v = _f1(y_true, yp)
        if f1v > best_f1v:
            best_f1v = f1v
            best_thr = float(thr)
    return best_thr


# ── main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Per-genus Unknown-class recall and precision breakdown")
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--mode", default="hardcoded",
                        choices=["hardcoded", "oracle"],
                        help="Threshold mode (default: hardcoded)")
    parser.add_argument("--out", default="results/eval/openset_per_genus.csv")
    parser.add_argument("--out-summary", default="results/eval/openset_per_genus_summary.csv")
    args = parser.parse_args()

    sp2genus = build_species_to_genus_map("data/wings_AllFolds.csv")
    records = []

    for model in args.models:
        print(f"\n{'='*60}")
        print(f"  {model}")
        print(f"{'='*60}")

        for fold in args.folds:
            csv_path = RESULTS_DIR / model / f"fold{fold}" / "openmax_scores.csv"
            if not csv_path.exists():
                print(f"  fold{fold}: openmax_scores.csv not found -- skip")
                continue

            df = _read_csv(str(csv_path))

            # --- Determine threshold ---
            if args.mode == "hardcoded":
                threshold = HARDCODED_THRESHOLDS[model][fold]
            elif args.mode == "oracle":
                sub = _filter_split(df, TEST_SPLITS)
                if not sub:
                    print(f"  fold{fold}: test split empty -- skip")
                    continue
                y_t = np.array([float(r["y_bin"]) for r in sub])
                s_t = np.array([float(r["prob_unknown"]) for r in sub])
                threshold = best_threshold_on_set(y_t, s_t)
            else:
                raise ValueError(f"Unknown mode: {args.mode}")

            # --- Build test set with genus annotation ---
            sub = _filter_split(df, TEST_SPLITS)
            if not sub:
                print(f"  fold{fold}: no test rows -- skip")
                continue

            genera = []
            for r in sub:
                if int(float(r["y_bin"])) == 0:
                    g = sp2genus.get(r["Species_Name"],
                                     r["Species_Name"].split("_")[0])
                else:
                    g = extract_genus_from_path(r["Id"])
                genera.append(g)

            y_true = np.array([float(r["y_bin"]) for r in sub], dtype=float)
            y_score = np.array([float(r["prob_unknown"]) for r in sub], dtype=float)

            # Pooled metrics
            pooled = evaluate_at_threshold(y_true, y_score, threshold)
            n_known = int((y_true == 0).sum())
            n_unknown = int((y_true == 1).sum())

            print(f"  Fold {fold} | thr={threshold:.4f} | "
                  f"Pooled: P={pooled['precision']:.4f} R={pooled['recall']:.4f} F1={pooled['f1']:.4f} "
                  f"(known={n_known}, unk={n_unknown})")

            # Per-genus metrics
            per_genus = compute_per_genus_metrics(
                y_true, y_score, genera, threshold, UNKNOWN_GENERA
            )

            for genus in UNKNOWN_GENERA:
                m = per_genus.get(genus, {})
                rec = {
                    "model": model,
                    "fold": fold,
                    "mode": args.mode,
                    "threshold": threshold,
                    "genus": genus,
                    "group": "unknown_test",
                    "support": m.get("support", 0),
                    "unknown_support": m.get("unknown_support", 0),
                    "unknown_precision": m.get("precision"),
                    "unknown_recall": m.get("recall"),
                    "unknown_f1": m.get("f1"),
                    "pooled_unknown_precision": pooled["precision"],
                    "pooled_unknown_recall": pooled["recall"],
                    "pooled_unknown_f1": pooled["f1"],
                }
                records.append(rec)

                if genus in ("anopheles", "aedes", "culex", "armigeres",
                             "coquillettidia", "culiseta"):
                    s = m.get("support", 0)
                    if s > 0:
                        pv = m.get("precision")
                        rv = m.get("recall")
                        fv = m.get("f1")
                        p_str = f"{pv:.4f}" if pv is not None else "N/A"
                        r_str = f"{rv:.4f}" if rv is not None else "N/A"
                        f_str = f"{fv:.4f}" if fv is not None else "N/A"
                        print(f"    {genus:>15s} unk: P={p_str} R={r_str} F1={f_str} (n={s})")
                    else:
                        print(f"    {genus:>15s} unk: N/A (n=0)")

            print()

    if not records:
        print("\nNo results. Run openmax_score_all.py first.")
        return

    _write_csv(args.out, records)

    # ── Summary: mean +/- std across folds ─────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Summary (mean +/- std across folds) -- {args.mode} threshold")
    print(f"{'='*60}")

    def _mean_std(vals):
        clean = [v for v in vals if v is not None]
        if not clean:
            return "N/A"
        m = float(np.mean(clean))
        s = float(np.std(clean, ddof=0))
        return f"{m:.4f} +/- {s:.4f}"

    summary_rows = []
    for model in args.models:
        model_recs = [r for r in records if r["model"] == model]
        for genus in UNKNOWN_GENERA:
            genus_recs = [r for r in model_recs if r["genus"] == genus]
            if not genus_recs:
                continue

            sup_total = sum(r["unknown_support"] for r in genus_recs)
            row = {
                "model": model,
                "genus": genus,
                "total_unknown_support": sup_total,
                "precision": _mean_std([r["unknown_precision"] for r in genus_recs]),
                "recall": _mean_std([r["unknown_recall"] for r in genus_recs]),
                "f1": _mean_std([r["unknown_f1"] for r in genus_recs]),
            }
            summary_rows.append(row)

        # Pooled row
        pooled_vals = {k: [r[f"pooled_unknown_{k}"] for r in model_recs]
                       for k in ("precision", "recall", "f1")}
        sup_avg = int(sum(r["unknown_support"] for r in model_recs) / 5)
        summary_rows.append({
            "model": model,
            "genus": "ALL (pooled)",
            "total_unknown_support": sup_avg,
            "precision": f"{np.mean(pooled_vals['precision']):.4f}",
            "recall": f"{np.mean(pooled_vals['recall']):.4f}",
            "f1": f"{np.mean(pooled_vals['f1']):.4f}",
        })

    _write_csv(args.out_summary, summary_rows)

    # Pretty table
    col_w = 14
    header = (f"{'Model':<10}  {'Genus':<18}  {'Support':>8}  "
              f"{'Precision':>{col_w}}  {'Recall':>{col_w}}  {'F1':>{col_w}}")
    print()
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        sup_str = str(int(row["total_unknown_support"]))
        print(f"{row['model']:<10}  {row['genus']:<18}  {sup_str:>8}  "
              f"{row['precision']:>{col_w}}  {row['recall']:>{col_w}}  {row['f1']:>{col_w}}")

    print(f"\nSaved -> {args.out_summary}")


if __name__ == "__main__":
    main()
