# Phishing Detection with Explainable Machine Learning

A small research project that detects phishing websites from 30 website features, compares three classifiers, and uses **SHAP** to show which features each prediction relies on.

Phishing is a core email and cloud-security problem. A detector that only says "phishing" or "safe" is hard to trust, so this project also explains *why*.

## Research question

Which website features best separate phishing sites from legitimate ones, and how well do simple classifiers detect phishing on unseen data?

## Dataset

[UCI Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites) (Mohammad & McCluskey, DOI [10.24432/C51W2X](https://doi.org/10.24432/C51W2X)): 11,055 websites, 30 features, label `-1` = phishing and `1` = legitimate. License: CC BY 4.0. Details are in [data/README.md](data/README.md).

## What the pipeline does

1. Loads the dataset and checks for missing values and duplicates.
2. Splits it 80/20 with a stratified split (`random_state=42`).
3. Chooses the best of Logistic Regression, Random Forest and XGBoost with **5-fold cross-validation on the training set only**.
4. Evaluates all models once on the held-out test set: accuracy, precision, recall, F1 and ROC-AUC.
5. Explains the best tree-based model with SHAP (global ranking and direction of each feature).
6. Compares false positives and false negatives.
7. Writes everything to [REPORT.md](REPORT.md) and the [results/](results) folder.

## Results

All numbers, plots and the error analysis are in **[REPORT.md](REPORT.md)**. Machine-readable results:

- `results/metrics.csv`: cross-validation and test metrics for every model
- `results/top_features.csv`: all features ranked by mean |SHAP|
- `results/*.png`: model comparison, confusion matrix and SHAP plots

## How to run

```bash
git clone <this-repo-url>
cd phishing-detection-shap
pip install -r requirements.txt

python download_data.py     # creates data/phishing.csv  (manual option: see data/README.md)
python phishing.py          # trains, evaluates, explains, writes REPORT.md and results/
```

Useful options: `python phishing.py --seed 7 --test-size 0.25 --target Result --phishing-value -1`

## Project structure

```
phishing-detection-shap/
├── download_data.py   # downloads the UCI dataset (or converts a manual ARFF download)
├── phishing.py        # CV model selection, evaluation, SHAP, error analysis, report
├── REPORT.md          # generated report
├── results/           # generated metrics, feature ranking and plots
├── data/              # dataset goes here (not committed)
│   └── README.md
├── docs/
│   └── references.md  # papers, dataset and tool references
├── requirements.txt
└── LICENSE
```

## Design choices

- **No test-set leakage.** Model selection uses cross-validation on the training set. The test set is used only for the final evaluation.
- **Recall and F1 are reported with accuracy.** Missing a phishing site (false negative) is the costly error, so accuracy alone is not enough.
- **Explainability by default.** SHAP is run on the selected tree model, and the error analysis compares the top features for correct and wrong predictions.
- **Reproducible.** Fixed seed, pinned split, and the library versions are written into the report.

## Limitations

- One dataset, a snapshot from 2015, with pre-extracted features. Phishing techniques change, so real-world performance is likely lower.
- Default model settings, no hyperparameter tuning, and a random (not time-based) split.
- SHAP shows what the model uses, not what causes phishing.

The full list, including checks that depend on your run, is in [REPORT.md](REPORT.md).

## References

Full list in [docs/references.md](docs/references.md). Key sources:

- R. M. Mohammad, F. Thabtah, L. McCluskey. *An assessment of features related to phishing websites using an automated technique.* ICITST 2012.
- R. Mohammad, L. McCluskey. *Phishing Websites* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51W2X
- S. M. Lundberg, S.-I. Lee. *A unified approach to interpreting model predictions.* NeurIPS 2017. https://arxiv.org/abs/1705.07874
- T. Chen, C. Guestrin. *XGBoost: A scalable tree boosting system.* KDD 2016. https://arxiv.org/abs/1603.02754

## License

Code: MIT (see [LICENSE](LICENSE)). The dataset has its own license (CC BY 4.0) and must be credited to its creators.
