# Phishing Detection with Explainable Machine Learning

A small research project that detects phishing websites from 30 website features, compares three classifiers, and uses **SHAP** to show which features each prediction relies on.

Phishing is a core email and cloud-security problem. A detector that only says "phishing" or "safe" is hard to trust, so this project also explains *why*.

## Research question

Which website features best separate phishing sites from legitimate ones, and how well do simple classifiers detect phishing on unseen data?

## Dataset

[UCI Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites) (Mohammad & McCluskey, DOI [10.24432/C51W2X](https://doi.org/10.24432/C51W2X)): 11,055 websites, 30 features, label `-1` = phishing and `1` = legitimate. License: CC BY 4.0. Details are in [data/README.md](data/README.md).

## What the pipeline does

1. Loads `data/phishing.csv` and audits missing values, **5,206 exact duplicate rows (47.1%)**, and **64 conflicting feature vectors**.
2. Splits the deduplicated dataset (`5,849` unique records) 80/20 with **`StratifiedGroupKFold`** grouped by the 30-feature signature hash (`random_state=42`) so identical feature vectors never cross between train, CV folds, and test.
3. Benchmarks a naive majority baseline (`DummyClassifier`), standardized `LogisticRegression`, `RandomForest`, and `XGBoost` with **5-fold `StratifiedGroupKFold` cross-validation and `GridSearchCV` tuning on the training set only**.
4. Evaluates all models once on the held-out test set (`1,169` unique records) with **1,000-sample bootstrap 95% confidence intervals**: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, and Brier score.
5. Quantifies duplicate leakage against a raw-row UCI split and evaluates decision thresholds from `0.2` to `0.8`.
6. Explains the best tree-based model (**XGBoost**) with SHAP `TreeExplainer`, 10-repeat permutation importance, and local SHAP plots of the worst false negative and false positive.
7. Writes everything to [REPORT.md](REPORT.md) and [results/](results).

## Headline Results

Full tables, plots, duplicate-leakage audit, threshold analysis, and error case studies are in **[REPORT.md](REPORT.md)**.

| Model | CV F1 (5-fold) | Accuracy | Precision | Recall | F1 [95% CI] | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|---|
| Dummy (majority) | 0.681 ± 0.000 | 0.516 | 0.516 | 1.000 | 0.681 [0.656, 0.705] | 0.500 | 0.516 | 0.484 |
| Logistic Regression | 0.922 ± 0.006 | 0.921 | 0.935 | 0.910 | 0.923 [0.907, 0.938] | 0.979 | 0.981 | 0.057 |
| Random Forest | 0.955 ± 0.008 | 0.960 | 0.970 | 0.952 | 0.961 [0.948, 0.971] | 0.994 | 0.995 | 0.033 |
| **XGBoost** | **0.955 ± 0.008** | **0.962** | **0.973** | **0.954** | **0.963 [0.952, 0.973]** | **0.995** | **0.995** | **0.029** |

Machine-readable outputs in `results/`:

- `results/metrics.csv`: CV, test metrics, and bootstrap 95% CIs for every model
- `results/leakage_audit.csv`: leak-free group split vs. raw duplicated UCI split
- `results/threshold_analysis.csv`: precision/recall/F1 and FN/FP counts across thresholds `0.2`–`0.8`
- `results/top_features.csv`: all 30 features ranked by mean abs(SHAP) and permutation importance
- `results/*.png`: `model_comparison.png`, `roc_pr_calibration.png`, `confusion_matrix.png`, `shap_summary.png`, `shap_bar.png`, `shap_error_cases.png`

## How to run

```bash
git clone https://github.com/shayadfakir/phishing-detection-shap.git
cd phishing-detection-shap
pip install -r requirements-dev.txt

python download_data.py     # creates data/phishing.csv  (manual option: see data/README.md)
python phishing.py          # trains, tunes, evaluates, explains, writes REPORT.md and results/
pytest -v                   # runs unit and end-to-end smoke tests
```

Useful options: `python phishing.py --seed 7 --test-size 0.25 --target Result --phishing-value -1 --no-dedup --no-tune`

## Project structure

```
phishing-detection-shap/
├── download_data.py       # downloads the UCI dataset (or converts a manual ARFF download)
├── phishing.py            # dedup, group CV tuning, evaluation, SHAP, error analysis, report
├── tests/
│   └── test_phishing.py   # unit and end-to-end smoke tests
├── REPORT.md              # generated report with full tables and plots
├── results/               # generated CSV tables and PNG diagnostic plots
├── data/                  # dataset goes here (not committed)
│   └── README.md
├── docs/
│   └── references.md      # papers, dataset and tool references
├── requirements.txt       # pinned compatible runtime dependencies
├── requirements-dev.txt   # runtime + pytest
└── LICENSE
```

## Design choices

- **No duplicate or test-set leakage.** Exact duplicates are removed, splits respect 30-feature groups (`StratifiedGroupKFold`), and tuning/selection happen strictly on the training set.
- **Recall, calibration, and threshold trade-offs.** Missing a phishing site (false negative) is costlier than a false alarm, so F1, recall, PR-AUC, Brier score, and threshold sensitivity are reported alongside accuracy.
- **Explainability cross-checked.** Global SHAP `TreeExplainer` rankings are cross-checked with test-set permutation importance, plus local SHAP attributions on the worst false negative and false positive.
- **Reproducible.** Fixed seed, pinned compatible dependency versions, automated `pytest` checks, and exact runtime library versions recorded in [REPORT.md](REPORT.md).

## Limitations

- One benchmark dataset (donated to UCI in 2015) with 30 pre-extracted heuristic features. Real-world phishing evolves rapidly, so live traffic performance may differ.
- Stratified by feature-vector group rather than chronological timestamp, so temporal drift is not measured.
- 64 feature vectors appear with conflicting labels in the raw UCI file, representing irreducible Bayes error for these 30 discrete features.
- SHAP measures what the model relies on, not causal mechanisms of phishing.

The full list, including checks that depend on your run, is in [REPORT.md](REPORT.md).

## References

Full list in [docs/references.md](docs/references.md). Key sources:

- R. M. Mohammad, F. Thabtah, L. McCluskey. *An assessment of features related to phishing websites using an automated technique.* ICITST 2012.
- R. Mohammad, L. McCluskey. *Phishing Websites* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51W2X
- S. M. Lundberg, S.-I. Lee. *A unified approach to interpreting model predictions.* NeurIPS 2017. https://arxiv.org/abs/1705.07874
- T. Chen, C. Guestrin. *XGBoost: A scalable tree boosting system.* KDD 2016. https://arxiv.org/abs/1603.02754

## License

Code: MIT (see [LICENSE](LICENSE)). The dataset has its own license (CC BY 4.0) and must be credited to its creators.
