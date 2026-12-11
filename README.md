# Open-set recognition for fine-grained mosquito species identification from wing images

Code for closed-set training and open-set evaluation (OpenMax [1] vs. maximum softmax probability, MSP [2]) of four backbones on a mosquito wing-image dataset: Xception [3], EfficientNet-B0 [4], Swin-B [5] and DINOv2-B [6].
Open-set performance is reported as novelty-detection AUROC, OSCR [7, 8] and macro-averaged F1 / precision / recall, as mean ± SD over five cross-validation folds.

Tuning / open-set evaluation scripts: *add later*.

## Installation

Python 3.10 and a CUDA GPU are required (the Lightning scripts use `accelerator="gpu"` with 16-bit mixed precision).

```bash
conda create -n wing python=3.10 -y
conda activate wing
pip install torch torchvision pytorch-lightning torchmetrics timm transformers \
            albumentations scikit-image scikit-learn scipy pandas numpy matplotlib \
            opencv-python pillow tqdm easydict libmr
# only needed for background removal / legacy modules: rembg, torcheval
```

`libmr` (Weibull fitting for OpenMax) compiles a C/C++ extension, so a build toolchain must be available. Exact package versions: **TODO** (add the output of `pip freeze`).

## Data

* Images are background-removed wing PNGs under `./wing/`.
* `wings_annotation.csv` has one row per image. The scripts use the columns `Id` (image path relative to `wing/`), `Specimen_Id`, `Genus_Name`, `Species_Name`, `Subspecies_Name`, `Block`, `Fold` (0-4) and `Split`.
* Within each fold, `Split` is one of `train`, `val`, `test` (known classes) and `tune` (held-out set used to tune OpenMax / MSP). The 20 known classes and the unknown class (taxa with at most 80 images) are listed in S1 File, Table A.

## Closed-set training

The Lightning scripts read their hyperparameters from `configs/wing_config.py`, which selects them with `config.model_name`. **Before every run, edit the config** so that it matches the run: set `config.model_name` (`"xception"`, `"swin_b"` or `"dinov2"`) and `FOLD`, then pass the same fold on the command line.

```bash
# example: DINOv2-B, fold 0
#   in configs/wing_config.py:  config.model_name = "dinov2";  FOLD = 0
python dino_wing.py --seed 42 --fold 0

# same pattern for the others
python xception_wing.py --seed 42 --fold 0
python swin_wing.py     --seed 42 --fold 0
```

Repeat for folds 0-4. Checkpoints are written to `checkpoints/<model>_wing_fold<k>/` (the two best checkpoints by validation macro-F1, plus the last one; early stopping is not active).

EfficientNet-B0 has its own script with its own hardcoded settings (32 epochs, lr 5e-4, 192×384 single-channel input). The EfficientNet entries in `wing_config.py` are placeholders and are not used:

```bash
mkdir -p results
python effnet_train_closedtest.py --seed 42 --fold 0            # train, then closed-set test
python effnet_train_closedtest.py --seed 42 --fold 0 --no_train # test only, from checkpoints/efficient/cnn_weight_fold0.pth
```

This writes `results/effnet_wing_fold<k>_closed_test_results.csv` (accuracy, macro-F1, precision, recall). The closed-set test CSVs of the other three models *will be uploaded soon*.
The full training configuration of each backbone is in S1 File, Table B (Panel A).

## Open-set tuning and evaluation
To run tuning and evaluation on open-set settings, runs `final_{model_name}.py`.

The procedure implemented there, per fold and architecture (details in S1 File, Table B, Panels B and C):

1. OpenMax [1] statistics are built from the logits of correctly classified training images (class-wise mean activation vectors; Weibull tail fitted with `libmr`).
2. On the `tune` split, (tail size, alpha rank) is selected over tail ∈ {5, 10, 20, 30, 40, 80} × alpha ∈ {1, 2, 3, 5, 10} by highest OSCR (open-set recognition) and, separately, by highest AUROC (novelty detection).
3. The rejection threshold τ\* is selected by highest macro-F1 on the `tune` split: τ ∈ {0.1, ..., 0.9} for OpenMax, τ ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999} for MSP.
4. All reported numbers are computed once on the held-out `test` split (known + unknown images) with the selected settings.

## Results

All values are percentages, mean ± SD (n-1) over the five folds. Bold marks the best value in each row (in the open-set tables, across both methods). The per-fold values are in S1 File, Table C.

### Closed-set classification

| Metric | Xception | EfficientNet-B0 | Swin-B | DINOv2-B |
|---|---|---|---|---|
| Accuracy | 97.58 ± 0.51 | **98.72 ± 0.22** | 96.63 ± 0.45 | 98.36 ± 0.27 |
| Macro-F1 | 96.97 ± 0.33 | **98.05 ± 0.31** | 95.46 ± 0.63 | 97.64 ± 0.45 |
| Macro-precision | 96.83 ± 0.39 | **97.73 ± 0.33** | 96.19 ± 0.29 | 97.55 ± 0.41 |
| Macro-recall | 97.20 ± 0.52 | **98.47 ± 0.34** | 95.20 ± 0.87 | 97.84 ± 0.72 |

### Novelty detection and open-set recognition: OpenMax

| Metric | Xception | EfficientNet-B0 | Swin-B | DINOv2-B |
|---|---|---|---|---|
| Novelty AUROC | 84.23 ± 3.33 | **93.07 ± 1.02** | 91.65 ± 2.59 | 92.40 ± 2.38 |
| OSCR | 82.64 ± 3.47 | **92.09 ± 0.87** | 90.30 ± 2.79 | 91.28 ± 2.52 |
| Macro-F1 @ τ\* | 89.59 ± 1.55 | **93.82 ± 0.86** | 92.61 ± 0.87 | 93.08 ± 0.80 |
| Macro-precision @ τ\* | 91.55 ± 0.80 | **93.77 ± 0.73** | **93.77 ± 0.24** | 92.68 ± 0.57 |
| Macro-recall @ τ\* | 89.27 ± 2.93 | 94.30 ± 1.37 | 92.20 ± 1.48 | 93.95 ± 0.95 |

### Novelty detection and open-set recognition: MSP baseline

| Metric | Xception | EfficientNet-B0 | Swin-B | DINOv2-B |
|---|---|---|---|---|
| Novelty AUROC | 82.91 ± 2.12 | 80.94 ± 2.85 | 79.61 ± 4.74 | 72.75 ± 4.36 |
| OSCR | 82.12 ± 2.29 | 80.29 ± 2.77 | 78.89 ± 4.84 | 72.07 ± 4.17 |
| Macro-F1 @ τ\* | 91.08 ± 0.52 | 93.56 ± 0.82 | 90.75 ± 0.77 | 91.94 ± 0.50 |
| Macro-precision @ τ\* | 90.59 ± 0.71 | 93.05 ± 0.74 | 91.02 ± 0.90 | 91.29 ± 0.43 |
| Macro-recall @ τ\* | 92.35 ± 1.04 | **94.49 ± 0.98** | 91.21 ± 1.13 | 93.77 ± 0.69 |

AUROC and OSCR do not depend on a rejection threshold. Macro-F1, precision and recall are computed at the threshold τ\* selected on the tune split of each fold.

## Reproducibility notes

* Seed 42 is used everywhere (`--seed 42`). `xception_wing.py` and `swin_wing.py` run with `deterministic=True`; `dino_wing.py` does not, so DINOv2 results can vary slightly between runs.
* Xception has no learning-rate schedule (constant lr); EfficientNet-B0 differs from the other three in input size, normalization, precision and model selection (final-epoch weights). See S1 File, Table B, Panel A.
* The tuning grids hit their boundaries in some folds (e.g. OpenMax τ = 0.1 for DINOv2 and EfficientNet, τ = 0.9 for Xception), so wider grids might change individual numbers.

## References

1. Bendale A, Boult TE. Towards open set deep networks. CVPR 2016, pp. 1563-1572. arXiv:1511.06233.
2. Hendrycks D, Gimpel K. A baseline for detecting misclassified and out-of-distribution examples in neural networks. ICLR 2017. arXiv:1610.02136.
3. Chollet F. Xception: deep learning with depthwise separable convolutions. CVPR 2017, pp. 1251-1258. arXiv:1610.02357.
4. Tan M, Le QV. EfficientNet: rethinking model scaling for convolutional neural networks. ICML 2019, PMLR 97:6105-6114. arXiv:1905.11946.
5. Liu Z, Lin Y, Cao Y, Hu H, Wei Y, Zhang Z, et al. Swin Transformer: hierarchical vision transformer using shifted windows. ICCV 2021, pp. 10012-10022. arXiv:2103.14030.
6. Oquab M, Darcet T, Moutakanni T, Vo H, Szafraniec M, Khalidov V, et al. DINOv2: learning robust visual features without supervision. Transactions on Machine Learning Research, 2024. arXiv:2304.07193.
7. Dhamija AR, Günther M, Boult TE. Reducing network agnostophobia. NeurIPS 2018. arXiv:1811.04110.
8. Vaze S, Han K, Vedaldi A, Zisserman A. Open-set recognition: a good closed-set classifier is all you need? ICLR 2022. arXiv:2110.06207.
9. Scheirer WJ, Jain LP, Boult TE. Probability models for open set recognition. IEEE Transactions on Pattern Analysis and Machine Intelligence 2014;36(11):2317-2324.
10. Loshchilov I, Hutter F. Decoupled weight decay regularization. ICLR 2019. arXiv:1711.05101.
11. Zuiderveld K. Contrast limited adaptive histogram equalization. In: Graphics Gems IV. Academic Press; 1994, pp. 474-485.
12. Buslaev A, Iglovikov VI, Khvedchenya E, Parinov A, Druzhinin M, Kalinin AA. Albumentations: fast and flexible image augmentations. Information 2020;11(2):125.
13. Paszke A, Gross S, Massa F, Lerer A, Bradbury J, Chanan G, et al. PyTorch: an imperative style, high-performance deep learning library. NeurIPS 2019. arXiv:1912.01703.
14. Wolf T, Debut L, Sanh V, Chaumond J, Delangue C, Moi A, et al. Transformers: state-of-the-art natural language processing. EMNLP 2020 (System Demonstrations), pp. 38-45. arXiv:1910.03771.
15. Wightman R. PyTorch Image Models (timm). GitHub repository, 2019. https://github.com/huggingface/pytorch-image-models
16. Falcon W, The PyTorch Lightning team. PyTorch Lightning. https://github.com/Lightning-AI/pytorch-lightning
