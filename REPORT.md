# Phishing Detection with Explainable Machine Learning

**Author:** Shayad Fakir · **Year:** 2026

## Summary

On the UCI Phishing Websites dataset, after auditing and removing **5206 exact duplicate rows** (47.1% of the raw file) and enforcing a leak-free group-aware split, **XGBoost** was selected by 5-fold cross-validation on the training set. On the held-out test set (1169 unique website records) it achieved **accuracy 0.962**, **precision 0.973**, **recall 0.954**, **F1 0.963** (95% CI [0.952, 0.973]), **ROC-AUC 0.995** (95% CI [0.992, 0.997]), **PR-AUC 0.995**, and **Brier score 0.029**. According to SHAP on XGBoost, the strongest predictors are `url_of_anchor`, `sslfinal_state` and `web_traffic`.

## 1. Research question

Which website features best separate phishing sites from legitimate ones, and how reliably do tuned classifiers generalize to unseen websites once duplicate leakage is removed?

## 2. Background

Phishing websites imitate trusted domains to steal credentials. Mohammad, Thabtah, and McCluskey compiled 30 structural, SSL/domain, and page-behavior indicators [1][2] and later studied rule-based and neural classifiers on this benchmark [3][4]. This project establishes naive (`DummyClassifier`) and linear (`LogisticRegression`) baselines alongside tuned tree ensembles (`RandomForest`, `XGBoost` [6][7]), evaluates calibration and decision-threshold trade-offs, and applies SHAP [5] plus permutation importance to explain both global feature drivers and individual misclassifications.

## 3. Dataset & Data Quality Audit

- **Source:** UCI Phishing Websites, UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/327/phishing+websites), DOI 10.24432/C51W2X
- **Creators:** Rami Mohammad, Lee McCluskey (donated 2015). License: CC BY 4.0.
- **Raw file:** 11055 rows, 30 numeric features, 0 missing values.
- **Duplicate audit:** 5206 exact duplicate rows (47.1%), 5270 feature-vector duplicates, and 64 feature vectors appearing with both phishing and legitimate labels.
- **Modeled dataset:** 5849 records (`result` where `-1` = phishing). Class balance: 3019 phishing (51.6%) and 2830 legitimate (48.4%).

## 4. Method

1. **Leak-free splitting:** Removed 5206 exact duplicate rows (keeping 5849 unique records) and used `StratifiedGroupKFold` grouped by the 30-feature signature hash (`random_state=42`) so zero identical feature vectors appear in both train and test.
2. **Baselines & Tuning:** Evaluated a naive majority baseline (`DummyClassifier`), standardized `LogisticRegression`, `RandomForest`, and `XGBoost` using 5-fold cross-validation (`StratifiedGroupKFold`) on the training set only (no test-set leakage).
3. **Final evaluation:** Fitted each selected model on the full training set and evaluated once on the held-out test set with 1,000-sample percentile bootstrap 95% confidence intervals.
4. **Threshold & calibration analysis:** Inspected ROC, Precision-Recall, reliability calibration curves, and classification thresholds from `0.2` to `0.8`.
5. **Explainability:** Ran SHAP `TreeExplainer` on XGBoost together with 10-repeat permutation importance on the held-out test set, plus local SHAP explanations of the highest-confidence false negative and false positive.

**Selected hyperparameters (train-CV only):**

| Model | Selected hyperparameters |
|---|---|
| Dummy (majority) | default |
| Logistic Regression | `{'clf__C': 1.0}` |
| Random Forest | `{'max_depth': None, 'min_samples_leaf': 1, 'n_estimators': 200}` |
| XGBoost | `{'learning_rate': 0.1, 'max_depth': 8, 'n_estimators': 300, 'subsample': 1.0}` |

## 5. Results

| Model | CV F1 (5-fold) | Accuracy | Precision | Recall | F1 [95% CI] | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|---|
| Dummy (majority) | 0.681 ± 0.000 | 0.516 | 0.516 | 1.000 | 0.681 [0.656, 0.705] | 0.500 | 0.516 | 0.484 |
| Logistic Regression | 0.922 ± 0.006 | 0.921 | 0.935 | 0.910 | 0.923 [0.907, 0.938] | 0.979 | 0.981 | 0.057 |
| Random Forest | 0.955 ± 0.008 | 0.960 | 0.970 | 0.952 | 0.961 [0.948, 0.971] | 0.994 | 0.995 | 0.033 |
| XGBoost | 0.955 ± 0.008 | 0.962 | 0.973 | 0.954 | 0.963 [0.952, 0.973] | 0.995 | 0.995 | 0.029 |

Test-set evaluation uses 1169 held-out records. Selected model: **XGBoost**.

![Model comparison](results/model_comparison.png)

![ROC, PR, and Calibration curves](results/roc_pr_calibration.png)

**Confusion matrix (XGBoost, threshold = 0.50, test set):**

|  | Predicted legitimate | Predicted phishing |
|---|---|---|
| Actually legitimate | 550 | 16 |
| Actually phishing | 28 | 575 |

![Confusion matrix](results/confusion_matrix.png)

### Duplicate Leakage Audit

Randomly splitting the raw 11,055-row UCI file allows exact duplicates to appear in both train and test sets, artificially inflating performance:

| Split regime | Rows | Test n | CV F1 | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|---|---|
| Deduplicated + Group Split (leak-free) | 5849 | 1169 | 0.9554 | 0.9631 | 0.9946 | 0.9951 |
| Raw UCI (with duplicates) | 11055 | 2211 | 0.9636 | 0.9733 | 0.9967 | 0.9967 |

### Decision Threshold Sensitivity (XGBoost)

In phishing detection, a false negative (sending a user to a malicious site) is typically much costlier than a false positive (warning on a safe site). Lowering the decision threshold trades a modest increase in false positives for higher phishing recall:

| Threshold | Precision | Recall | F1 | False negatives | False positives |
|---|---|---|---|---|---|
| 0.2 | 0.941 | 0.977 | 0.959 | 14 | 37 |
| 0.3 | 0.954 | 0.969 | 0.961 | 19 | 28 |
| 0.4 | 0.968 | 0.964 | 0.966 | 22 | 19 |
| 0.5 | 0.973 | 0.954 | 0.963 | 28 | 16 |
| 0.6 | 0.974 | 0.944 | 0.959 | 34 | 15 |
| 0.7 | 0.979 | 0.925 | 0.951 | 45 | 12 |
| 0.8 | 0.986 | 0.909 | 0.946 | 55 | 8 |

## 6. Explainability with SHAP & Permutation Importance

Top 10 features for XGBoost ranked by mean absolute SHAP value (all 30 features are in `results/top_features.csv`):

| Rank | Feature | Mean abs(SHAP) | Perm. Importance (F1) | Direction |
|---|---|---|---|---|
| 1 | `url_of_anchor` | 2.7286 | 0.1115 | higher value -> legitimate |
| 2 | `sslfinal_state` | 2.5553 | 0.0989 | higher value -> legitimate |
| 3 | `web_traffic` | 0.6709 | 0.0158 | higher value -> legitimate |
| 4 | `having_sub_domain` | 0.6650 | 0.0133 | higher value -> legitimate |
| 5 | `prefix_suffix` | 0.6337 | 0.0243 | higher value -> legitimate |
| 6 | `links_in_tags` | 0.5534 | 0.0173 | higher value -> legitimate |
| 7 | `having_ip_address` | 0.5336 | 0.0125 | higher value -> legitimate |
| 8 | `sfh` | 0.5158 | 0.0129 | higher value -> legitimate |
| 9 | `links_pointing_to_page` | 0.4681 | 0.0152 | higher value -> legitimate |
| 10 | `google_index` | 0.3147 | 0.0074 | higher value -> legitimate |

![SHAP summary plot](results/shap_summary.png)

![SHAP feature importance](results/shap_bar.png)

## 7. Error Analysis

- **False negatives** (phishing predicted safe): **28** on the test set at threshold 0.50.
- **False positives** (safe predicted phishing): **16** on the test set at threshold 0.50.
- **Worst false negative** (predicted P(phishing) = 0.007): top drivers pushing away from phishing were `sslfinal_state`=1 (SHAP -2.491), `url_of_anchor`=1 (SHAP -2.220), `having_sub_domain`=1 (SHAP -1.398).
- **Worst false positive** (predicted P(phishing) = 0.992): top drivers pushing toward phishing were `sslfinal_state`=-1 (SHAP +2.971), `redirect`=1 (SHAP +1.290), `url_of_anchor`=0 (SHAP -0.954).

Mean values of the top 3 SHAP features across prediction outcomes:

| Group | n | mean `url_of_anchor` | mean `sslfinal_state` | mean `web_traffic` |
|---|---|---|---|---|
| False negatives (phishing predicted safe) | 28 | 0.11 | 0.46 | 0.61 |
| True positives | 575 | -0.62 | -0.51 | 0.00 |
| True negatives | 550 | 0.42 | 0.86 | 0.41 |
| False positives (safe predicted phishing) | 16 | 0.06 | 0.06 | 0.56 |

![Local SHAP error cases](results/shap_error_cases.png)

## 8. Limitations

- This is one benchmark dataset (donated to UCI in 2015) with 30 pre-extracted heuristic features. Modern phishing campaigns evolve rapidly, so performance on live traffic may differ.
- The split is stratified by feature-vector group rather than chronological timestamp, so temporal drift is not measured.
- Exact duplicate audit: the raw file contains 5206 exact duplicate rows and 64 feature vectors with conflicting labels (both phishing and legitimate). Because 30 discrete features cannot distinguish two distinct URLs that share the same feature signature, those conflicting pairs represent irreducible Bayes error.
- SHAP attributions measure what the trained model relies on under its feature distribution, not causal mechanisms of phishing.

## 9. Reproducibility

- Seed: 42. Test fraction: 0.2. Deduplication enabled: True. Hyperparameter tuning enabled: True.
- Python 3.13.6, scikit-learn 1.9.1, XGBoost 3.4.1, SHAP 0.54.1, pandas 3.1.2, NumPy 2.5.5.
- Re-run with `python download_data.py` then `python phishing.py`. Automated tests: `pytest`.

## 10. References

[1] R. M. Mohammad, F. Thabtah, L. McCluskey. *An assessment of features related to phishing websites using an automated technique.* ICITST 2012, IEEE, London, pp. 492–497. http://eprints.hud.ac.uk/id/eprint/16229/
[2] R. Mohammad, L. McCluskey. *Phishing Websites* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51W2X
[3] R. M. Mohammad, F. Thabtah, L. McCluskey. *Intelligent rule-based phishing websites classification.* IET Information Security 8(3):153–160, 2014.
[4] R. M. Mohammad, F. Thabtah, L. McCluskey. *Predicting phishing websites based on self-structuring neural network.* Neural Computing and Applications 25(2):443–458, 2014.
[5] S. M. Lundberg, S.-I. Lee. *A unified approach to interpreting model predictions.* NeurIPS 30, pp. 4765–4774, 2017. https://arxiv.org/abs/1705.07874
[6] T. Chen, C. Guestrin. *XGBoost: A scalable tree boosting system.* KDD 2016. https://arxiv.org/abs/1603.02754
[7] L. Breiman. *Random forests.* Machine Learning 45(1):5–32, 2001.
[8] F. Pedregosa et al. *Scikit-learn: Machine learning in Python.* JMLR 12:2825–2830, 2011.
