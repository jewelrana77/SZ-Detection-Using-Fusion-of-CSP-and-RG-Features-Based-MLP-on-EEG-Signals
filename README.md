# Schizophrenia detection from EEG using fused CSP and Riemannian geometry features with an MLP

Code for the manuscript

> Rana MJ, Ria MNT, Mahim SM, Aman N, Ayadi M, Ksibi A. *Schizophrenia detection using fusion of common spatial pattern and Riemannian geometry features based multi layer perceptron on electroencephalography signals.* Under review at Frontiers in Neuroscience.

The repository contains the notebooks that produce the feature extraction, classification and evaluation results reported in the manuscript for three public EEG datasets of patients with schizophrenia (SZ) and healthy controls (HC).

## Method in brief

1. **Preprocessing.** Band-pass filter (0.5-63.5 Hz), average reference, segmentation into non-overlapping epochs (20 s, 16 s and 1 s for Datasets 1, 2 and 3).
2. **Features.** For each epoch, 6 log-variance features from common spatial patterns (CSP) and C(C+1)/2 tangent-space features from the epoch covariance matrix (C = number of channels). The tangent space is taken at the affine-invariant Riemannian mean of the training-fold covariances.
3. **Fusion.** The two feature sets are concatenated (142, 196 and 216 features for Datasets 1, 2 and 3) and standardized with a scaler fitted on the training folds.
4. **Classifier.** MLP with two hidden layers (128 and 64 units, ReLU, batch normalization, dropout 0.3, L2 0.001) and a softmax output. Adam (learning rate 0.001), up to 50 epochs, batch size 32, early stopping (patience 15), learning-rate reduction (factor 0.5). Trained from scratch with the Keras default initialization. Random state 42.
5. **Baselines.** Logistic regression, random forest, SVM, KNN, XGBoost and CatBoost on the same fused features, with default hyperparameters.

## Evaluation protocol

* **Subject-independent 5-fold cross-validation.** All epochs of a subject belong to the same fold, so no subject contributes to both training and testing. For Dataset-2 (28 subjects) the five test folds contain 6, 6, 6, 6 and 4 subjects.
* **Leakage control.** The CSP filters, the Riemannian mean and the feature scaler are fitted on the training folds only and then applied unchanged to the test fold.
* **Metrics are epoch-level.** The accuracy, precision, specificity, recall, F1-score and Cohen's kappa in the manuscript treat every epoch as one sample and pool the test epochs of the five folds. They are not subject-level diagnostic metrics.
* **Subject-level metrics.** `evaluation/subject_level_evaluation.py` aggregates the test predictions of each held-out subject (majority vote or mean probability) and reports subject-level accuracy, sensitivity, specificity, balanced accuracy and AUC.
* Leave-one-subject-out validation is not part of the protocol.

## Datasets

The datasets are public and are **not** redistributed here. Download them from the original sources and set the data path in the first cells of the corresponding notebook.

| Dataset in the paper | Source | Subjects (HC / SZ) | Channels | Sampling rate | Epoch length | Epochs |
|---|---|---|---|---|---|---|
| Dataset-1: Moscow adolescent EEG | [Moscow Research Institute of Psychiatry (2003)](http://brain.bio.msu.ru/eeg_schizophrenia.htm) | 39 / 45 | 16 | 128 Hz | 20 s | 252 |
| Dataset-2: Poland (RepOD) | [Olejarczyk and Jernajczyk (2017), doi:10.18150/repod.0107441](https://doi.org/10.18150/repod.0107441) | 14 / 14 | 19 | 250 Hz | 16 s | 1,790 |
| Dataset-3: ASZED | [Mosaku et al. (2024), doi:10.5281/zenodo.14178398](https://doi.org/10.5281/zenodo.14178398) | 77 / 76 | 20 | 256 Hz | 1 s | 17,795 |

Please cite the dataset publications when you use these data:

* Moscow Research Institute of Psychiatry (2003). *EEG Dataset for Schizophrenia Research.* http://brain.bio.msu.ru/eeg_schizophrenia.htm
* Olejarczyk E, Jernajczyk W (2017). *EEG in schizophrenia.* RepOD, V1. https://doi.org/10.18150/repod.0107441. Related article: Olejarczyk E, Jernajczyk W (2017). Graph-based analysis of brain connectivity in schizophrenia. *PLoS ONE* 12(11): e0188629.
* Mosaku KS, Olateju EO, Ayodele KP, Akinsulore A, Ajiboye PO, Ayorinde A, Agboola O, Obayiuwana E, Akinwale OB, Oyekunle WA (2024). *ASZED - The African Schizophrenia EEG Dataset.* Zenodo. https://doi.org/10.5281/zenodo.14178398

## Repository contents

| File or folder | Content |
|---|---|
| `CSP_riemann_dataset_1_final.ipynb` | Dataset-1 (Moscow): CSP and Riemannian features, fusion, MLP and baselines |
| `csp_rg_dataset_2_final.ipynb` | Dataset-2 (Poland): same pipeline |
| `csp_rg_dataset_3_final.ipynb` | Dataset-3 (ASZED): same pipeline |
| `csp_rieman_combination_data2.ipynb`, `csp_riemann_combination_data3.ipynb` | CSP-only, RG-only and fused feature experiments for Datasets 2 and 3 |
| `CSP_riemann.ipynb`, `dataset_1_poland_csp_rg_combine.ipynb` | Earlier development notebooks |
| `evaluation/subject_level_evaluation.py` | Epoch-level and subject-level metrics from saved predictions |
| `results/` | Fold assignment and epoch-level test predictions per dataset |

## Reproducing the results

```bash
git clone https://github.com/jewelrana77/SZ-Detection-Using-Fusion-of-CSP-and-RG-Features-Based-MLP-on-EEG-Signals.git
cd SZ-Detection-Using-Fusion-of-CSP-and-RG-Features-Based-MLP-on-EEG-Signals
pip install -r requirements.txt
```

1. Download the dataset you want to reproduce (links above).
2. Open the matching `*_final.ipynb` notebook, set the data path in the first cells and run all cells.
3. The notebook writes `results/fold_assignment_dataset*.csv` (subject to fold) and `results/epoch_predictions_dataset*.csv` (one row per test epoch).
4. Compute epoch-level and subject-level metrics:

```bash
python evaluation/subject_level_evaluation.py results/epoch_predictions_dataset1.csv --out results/subject_level_dataset1.csv
```

The exact package versions are listed in `requirements.txt`. Results may differ slightly between runs and machines because of the stochastic training of the MLP.

## Citation

If you use this code, please cite the manuscript (see `CITATION.cff`):

```bibtex
@unpublished{rana2026sz,
  author = {Rana, Md. Jewel and Ria, Most Nusrat Tasnim and Mahim, S M and Aman, Nakib and Ayadi, Manel and Ksibi, Amel},
  title  = {Schizophrenia detection using fusion of common spatial pattern and Riemannian geometry features based multi layer perceptron on electroencephalography signals},
  note   = {Manuscript under review, Frontiers in Neuroscience},
  year   = {2026}
}
```

## License

Released under the MIT License (see `LICENSE`). The datasets are governed by the terms of their original sources.

## Contact

Md. Jewel Rana (mfz26008@adab.umpsa.edu.my). Corresponding author of the manuscript: Amel Ksibi (amelksibi@pnu.edu.sa).
