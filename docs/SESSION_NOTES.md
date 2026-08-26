# Session Notes — OpenMax / Open-Set Recognition
_Date: 2026-06-08_

---

## What we covered

### 1. Weibull model — how it's calculated

Located in `src/openmax/evt_fitting.py` and `src/openmax/openmax.py`.

Pipeline (per class, per model, per fold):
1. Run trained classifier on **train split**, keep only **correctly classified** samples
2. Compute **mean activation vector** per class
3. Compute **eucos distance** (euclidean/200 + cosine) from each sample to its class mean
4. Take the **largest `tailsize` distances** (the tail)
5. Fit a Weibull distribution via `libmr.MR().fit_high(tail, len(tail))`
6. Cache to `weibull_models/weibull_model_{fold_key}.pkl`

**Fold key convention** (from `tune_openmax.ipynb`):
```
f'{model_name}_{fold}_tailsize_{tailsize}_alpha_{alpha_rank}'
```
So it's **per model + per fold + per hyperparameter combo** — each unique combination gets its own pickle.

**Data split used for fitting**: `train` only.

---

### 2. Closed-set accuracy results (from `results/<model>/fold<n>/predictions.csv`)

Test split — 5-fold mean ± std:

| Model      | Accuracy         | Macro F1         |
|------------|------------------|------------------|
| EfficientNet | 97.00% ± 0.62% | 95.29% ± 0.89%  |
| DINOv2     | 96.70% ± 0.46%   | 94.88% ± 0.71%  |
| Xception   | 96.06% ± 0.67%   | 94.07% ± 1.18%  |
| Swin-B     | 95.91% ± 0.41%   | 93.88% ± 0.92%  |

Train accuracy ~99%+ for all models. Gap between accuracy and macro F1 reflects per-class imbalance.

---

### 3. OpenMax score — what it is

Defined in `src/openmax/openmax.py` → `recalibrate_scores()`.

For each input logit vector:
1. Rank classes by logit, assign **alpha weights** to top `alpha_rank` classes (scaled by 0.5)
2. Per known class: compute eucos distance to class mean → get Weibull CDF score (`w_score`)
3. Revise logit downward: `modified = logit[c] * (1 - w_score * alpha_weight[c])`
4. Accumulate removed mass: `unknown_contribution[c] = logit[c] - modified`
5. Softmax over `[modified_scores..., sum(unknown_contributions)]`
6. **`prob_unknown`** = last element = probability assigned to the unknown class

Output: probability vector of length **K+1** (K known classes + 1 unknown).  
`prob_unknown ∈ [0, 1]` — higher = more likely out-of-distribution.

---

### 4. Scripts created

#### `openmax_score_all.py`
Generates and saves OpenMax scores for **all splits** across all models and folds.

```bash
conda run -n vision python openmax_score_all.py
conda run -n vision python openmax_score_all.py --folds 0 1 --models dinov2 xception
```

Output per model/fold → `results/<model>/fold<n>/openmax_scores.csv`:

| Column | Description |
|---|---|
| `Id, Species_Name, Split` | sample identity |
| `y_true` | integer label (K = unknown) |
| `y_bin` | **1 = unknown, 0 = known** |
| `prob_unknown` | OpenMax unknown-class probability (the OSR score) |
| `om_<species>` | per-known-class OpenMax probability (K cols) |
| `om_unknown` | same as `prob_unknown`, named consistently |

**Tuned hyperparams** (from `tune_openmax.ipynb`):
```python
BEST_PARAMS = {
    'dinov2':   {0: tail=25/α=10, 1: tail=25/α=5, 2: tail=20/α=5, 3: tail=25/α=5, 4: tail=25/α=5},
    'xception': all folds: tail=25/α=10,
    'swin_b':   {0: tail=20/α=10, 1-4: tail=25/α=10},
    'efficient': all folds: tail=20/α=10,
}
```

Weibull models cached to `weibull_models/` and reused if present.

---

#### `eval_openset.py`
Evaluates open-set recognition using saved `openmax_scores.csv`.

```bash
conda run -n vision python eval_openset.py
conda run -n vision python eval_openset.py --models dinov2 xception --folds 0 1
```

- **Known (negative)**: `Split == 'test'`, `y_bin = 0`
- **Unknown (positive)**: `Split == 'unknown_test'`, `y_bin = 1`
- **Metrics**: AUROC, AUPR
- **Aggregation**: per-fold, then mean ± std across 5 folds
- **Output**: console table + `results/openset_eval.csv`

---

### 5. Binary label convention

**unknown = 1, known = 0** (Option A).

- Matches existing `get_bin_labels()` in `openmax_utils.py`
- `prob_unknown` is used directly as the positive-class score — no inversion needed
- Evaluation: `roc_auc_score(y_bin, prob_unknown)`, `average_precision_score(y_bin, prob_unknown)`

---

### 6. Why AUPR < AUROC

Class imbalance: ~1426 known vs ~207 unknown per fold (ratio ~7:1).

- **AUROC** — FPR denominator is the large known class, so false positives on known samples barely move FPR. Also equivalent to P(score_unknown > score_known) — a pure ranking metric unaffected by class ratio.
- **AUPR** — Precision = TP/(TP+FP). To achieve high recall you lower the threshold, letting known samples through as FP. With 1426 known samples in the pool, even a modest FP rate floods the precision denominator and tanks AUPR.
- **Baseline**: random AUROC = 0.50; random AUPR = prevalence ≈ 0.13. So AUPR=0.60 is ~47 pp above random; AUROC=0.89 is ~39 pp above random — the model is relatively more impressive on AUPR.

AUPR is the more honest metric for OSR: it measures how often the model is correct when it raises an unknown alarm.

---

## Key files

| File | Purpose |
|---|---|
| `src/openmax/evt_fitting.py` | Weibull tail fitting (`weibull_tail_fitting`) |
| `src/openmax/openmax.py` | `create_model`, `recalibrate_scores`, `OpenMaxModel` |
| `src/openmax/openmax_utils.py` | Distance, scoring helpers, `get_bin_labels` |
| `tune_openmax.ipynb` | Tuning notebook — source of `BEST_PARAMS` |
| `predict_all.py` | Closed-set prediction for all models/folds |
| `openmax_score_all.py` | **[new]** Generate OpenMax scores for all splits |
| `eval_openset.py` | **[new]** Open-set AUROC/AUPR evaluation |
| `results/<model>/fold<n>/predictions.csv` | Closed-set predictions + softmax scores |
| `results/<model>/fold<n>/openmax_scores.csv` | OpenMax scores (needs `openmax_score_all.py` run) |
| `results/openset_eval.csv` | Open-set eval summary (needs `eval_openset.py` run) |
| `wings_AllFolds.csv` | Master CSV with Fold/Split/Species_Name columns |
