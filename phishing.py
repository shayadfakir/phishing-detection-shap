"""
Phishing detection with explainable ML.

What this script does:
  1. Loads the UCI Phishing Websites dataset (data/phishing.csv) and audits
     missing values, exact duplicate rows, and conflicting feature vectors.
  2. Performs a leak-free stratified group split (grouping by 30-feature vector
     signature after exact deduplication) so identical feature vectors never cross
     between train, CV folds, and the held-out test set.
  3. Compares a naive majority baseline (DummyClassifier), Logistic Regression,
     Random Forest, and XGBoost using 5-fold CV (and optional GridSearchCV tuning)
     on the training set only.
  4. Evaluates all models once on the held-out test set with 95% bootstrap
     confidence intervals (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier).
  5. Quantifies duplicate leakage by comparing against a raw-row split, and
     evaluates threshold sensitivity (cost of false negatives vs false positives).
  6. Explains the best tree-based model with SHAP (global ranking, permutation
     importance cross-check, and local error case studies).
  7. Writes REPORT.md, CSV tables, and diagnostic plots under results/.

Run:
  python download_data.py     # once, to create data/phishing.csv
  python phishing.py
"""

from __future__ import annotations

import argparse
import os
import platform
import time
from dataclasses import dataclass
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DATASET_NAME = "UCI Phishing Websites"
DATASET_URL = "https://archive.ics.uci.edu/dataset/327/phishing+websites"
UCI_ROWS, UCI_FEATURES = 11055, 30
TREE_MODELS = ("Random Forest", "XGBoost")


@dataclass
class DatasetBundle:
    """Prepared dataset arrays and data-quality audit statistics."""

    X: pd.DataFrame
    y: pd.Series
    groups: np.ndarray | None
    feature_names: list[str]
    target_col: str
    n_rows_raw: int
    n_rows_used: int
    n_missing: int
    n_missing_dropped: int
    n_exact_dupes: int
    n_feature_dupes: int
    n_conflicting_vectors: int
    n_phish: int
    n_legit: int


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Format headers and rows as a GitHub-flavored Markdown table."""
    head = "| " + " | ".join(headers) + " |"
    sep = "|" + "|".join("---" for _ in headers) + "|"
    body = ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join([head, sep] + body)


def resolve_target_column(df: pd.DataFrame, target: str) -> str:
    """Resolve target column by exact match, case-insensitive match, or fallback."""
    if target in df.columns:
        return target
    lower_map = {c.lower(): c for c in df.columns}
    if target.lower() in lower_map:
        return lower_map[target.lower()]
    fallback = df.columns[-1]
    print(f"WARNING: column '{target}' not found. Using '{fallback}' as the label.")
    return fallback


def prepare_dataset(
    df: pd.DataFrame,
    target: str = "Result",
    phishing_value: int = -1,
    deduplicate: bool = True,
) -> DatasetBundle:
    """Clean, audit duplicates/missing values, and build feature/target arrays."""
    target_col = resolve_target_column(df, target)
    n_rows_raw = len(df)
    n_missing = int(df.isna().sum().sum())

    work = df.copy()
    n_missing_dropped = 0
    if n_missing > 0:
        # Drop rows with missing target; impute any missing numeric features via median
        # after splitting if needed, or drop incomplete rows if rare. Here we drop
        # rows missing the target and report count clearly.
        before = len(work)
        work = work.dropna(subset=[target_col]).reset_index(drop=True)
        n_missing_dropped = before - len(work)

    drop_cols = [
        c for c in work.columns
        if c != target_col and c.lower() in ("id", "index", "unnamed: 0")
    ]
    if drop_cols:
        print("Dropping id-like columns:", drop_cols)

    feature_df = work.drop(columns=[target_col] + drop_cols).select_dtypes(include="number")
    feature_names = list(feature_df.columns)

    n_exact_dupes = int(work.duplicated(subset=feature_names + [target_col]).sum())
    n_feature_dupes = int(work.duplicated(subset=feature_names).sum())
    label_cardinality = work.groupby(feature_names, dropna=False)[target_col].nunique()
    n_conflicting_vectors = int((label_cardinality > 1).sum())

    if deduplicate and n_exact_dupes > 0:
        work = work.drop_duplicates(subset=feature_names + [target_col]).reset_index(drop=True)

    X = work[feature_names].copy()
    y = (work[target_col] == phishing_value).astype(int)
    groups = (
        pd.util.hash_pandas_object(X, index=False).to_numpy()
        if deduplicate
        else None
    )

    n_phish = int(y.sum())
    n_legit = int(len(y) - n_phish)

    return DatasetBundle(
        X=X,
        y=y,
        groups=groups,
        feature_names=feature_names,
        target_col=target_col,
        n_rows_raw=n_rows_raw,
        n_rows_used=len(X),
        n_missing=n_missing,
        n_missing_dropped=n_missing_dropped,
        n_exact_dupes=n_exact_dupes,
        n_feature_dupes=n_feature_dupes,
        n_conflicting_vectors=n_conflicting_vectors,
        n_phish=n_phish,
        n_legit=n_legit,
    )


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray | None,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, np.ndarray | None]:
    """Split into train and test sets while respecting feature-vector groups if present."""
    if groups is not None:
        n_splits = max(2, int(round(1.0 / test_size)))
        if abs(1.0 / n_splits - test_size) < 1e-6 and len(np.unique(groups)) >= n_splits:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            tr_idx, te_idx = next(splitter.split(X, y, groups))
        else:
            splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            tr_idx, te_idx = next(splitter.split(X, y, groups))
        return (
            X.iloc[tr_idx].copy(),
            X.iloc[te_idx].copy(),
            y.iloc[tr_idx].copy(),
            y.iloc[te_idx].copy(),
            groups[tr_idx],
        )

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    return X_tr, X_te, y_tr, y_te, None


def build_model_specs(seed: int, tune: bool = True) -> dict[str, tuple[Any, dict[str, list[Any]] | None]]:
    """Return candidate estimators and optional hyperparameter search grids."""
    lr_pipe = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=seed))]
    )
    rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    xgb = XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=-1)

    specs: dict[str, tuple[Any, dict[str, list[Any]] | None]] = {
        "Dummy (majority)": (DummyClassifier(strategy="most_frequent"), None),
        "Logistic Regression": (lr_pipe, {"clf__C": [0.1, 1.0, 10.0]} if tune else None),
        "Random Forest": (
            rf,
            {
                "n_estimators": [200, 300],
                "max_depth": [None, 16, 24],
                "min_samples_leaf": [1, 2],
            }
            if tune
            else None,
        ),
        "XGBoost": (
            xgb,
            {
                "n_estimators": [150, 300],
                "max_depth": [4, 6, 8],
                "learning_rate": [0.05, 0.1],
                "subsample": [0.8, 1.0],
            }
            if tune
            else None,
        ),
    }
    return specs


def fit_and_select_models(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    groups_tr: np.ndarray | None,
    seed: int,
    tune: bool = True,
    n_splits: int = 5,
) -> tuple[dict[str, Any], dict[str, tuple[float, float]], dict[str, dict[str, Any]], dict[str, float]]:
    """Run train-only CV (with optional GridSearchCV) and fit final models on full train set."""
    if groups_tr is not None:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    specs = build_model_specs(seed=seed, tune=tune)
    fitted: dict[str, Any] = {}
    cv_f1: dict[str, tuple[float, float]] = {}
    best_params: dict[str, dict[str, Any]] = {}
    fit_seconds: dict[str, float] = {}

    for name, (estimator, grid) in specs.items():
        t0 = time.perf_counter()
        if grid:
            gs = GridSearchCV(estimator, grid, cv=cv, scoring="f1", n_jobs=-1, refit=True)
            gs.fit(X_tr, y_tr, groups=groups_tr)
            best_idx = gs.best_index_
            cv_mean = float(gs.cv_results_["mean_test_score"][best_idx])
            cv_std = float(gs.cv_results_["std_test_score"][best_idx])
            fitted[name] = gs.best_estimator_
            best_params[name] = dict(gs.best_params_)
        else:
            scores = cross_val_score(clone(estimator), X_tr, y_tr, cv=cv, groups=groups_tr, scoring="f1")
            cv_mean = float(scores.mean())
            cv_std = float(scores.std())
            est = clone(estimator)
            est.fit(X_tr, y_tr)
            fitted[name] = est
            best_params[name] = {}

        fit_seconds[name] = round(time.perf_counter() - t0, 2)
        cv_f1[name] = (cv_mean, cv_std)
        print(f"CV F1  {name:20s}: {cv_mean:.4f} +/- {cv_std:.4f} ({fit_seconds[name]:.2f}s)")

    return fitted, cv_f1, best_params, fit_seconds


def bootstrap_ci(
    y_true: np.ndarray,
    values: np.ndarray,
    metric_fn: Any,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute percentile 95% bootstrap confidence interval for a binary metric."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        stats.append(float(metric_fn(yt, values[idx])))
    if not stats:
        val = float(metric_fn(y_true, values))
        return val, val
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def evaluate_models(
    fitted: dict[str, Any],
    X_te: pd.DataFrame,
    y_te: pd.Series,
    seed: int = 42,
    n_boot: int = 1000,
) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Evaluate all fitted models once on the held-out test set."""
    y_arr = y_te.to_numpy()
    test_rows: dict[str, dict[str, float]] = {}
    preds: dict[str, np.ndarray] = {}
    probas: dict[str, np.ndarray] = {}

    for name, model in fitted.items():
        p = model.predict(X_te)
        proba = model.predict_proba(X_te)[:, 1]
        preds[name] = p
        probas[name] = proba

        f1_lo, f1_hi = bootstrap_ci(y_arr, p, lambda yt, yp: f1_score(yt, yp, zero_division=0), n_boot=n_boot, seed=seed)
        auc_lo, auc_hi = bootstrap_ci(y_arr, proba, roc_auc_score, n_boot=n_boot, seed=seed)

        test_rows[name] = {
            "accuracy": float(accuracy_score(y_arr, p)),
            "precision": float(precision_score(y_arr, p, zero_division=0)),
            "recall": float(recall_score(y_arr, p, zero_division=0)),
            "f1": float(f1_score(y_arr, p, zero_division=0)),
            "f1_ci_low": f1_lo,
            "f1_ci_high": f1_hi,
            "roc_auc": float(roc_auc_score(y_arr, proba)),
            "roc_auc_ci_low": auc_lo,
            "roc_auc_ci_high": auc_hi,
            "pr_auc": float(average_precision_score(y_arr, proba)),
            "brier": float(brier_score_loss(y_arr, proba)),
        }
        r = test_rows[name]
        print(
            f"TEST {name:20s}: acc={r['accuracy']:.3f}, prec={r['precision']:.3f}, "
            f"rec={r['recall']:.3f}, f1={r['f1']:.3f} [{r['f1_ci_low']:.3f}, {r['f1_ci_high']:.3f}], "
            f"roc={r['roc_auc']:.3f}, pr={r['pr_auc']:.3f}, brier={r['brier']:.3f}"
        )

    return test_rows, preds, probas


def compute_threshold_table(
    y_true: np.ndarray,
    proba: np.ndarray,
    thresholds: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
) -> pd.DataFrame:
    """Evaluate precision, recall, F1, FN, and FP across decision thresholds."""
    rows = []
    for t in thresholds:
        p = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, p, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": t,
                "precision": round(float(precision_score(y_true, p, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, p, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, p, zero_division=0)), 4),
                "false_negatives": int(fn),
                "false_positives": int(fp),
                "true_positives": int(tp),
                "true_negatives": int(tn),
            }
        )
    return pd.DataFrame(rows)


def run_raw_leakage_audit(
    df: pd.DataFrame,
    target: str,
    phishing_value: int,
    best_model_name: str,
    best_model_estimator: Any,
    test_size: float,
    seed: int,
) -> pd.DataFrame:
    """Compare leak-free deduplicated evaluation vs naive raw-row split to measure duplicate leakage."""
    raw_bundle = prepare_dataset(df, target=target, phishing_value=phishing_value, deduplicate=False)
    X_tr_raw, X_te_raw, y_tr_raw, y_te_raw, _ = split_data(
        raw_bundle.X, raw_bundle.y, None, test_size=test_size, seed=seed
    )
    est = clone(best_model_estimator)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(clone(est), X_tr_raw, y_tr_raw, cv=cv, scoring="f1")
    est.fit(X_tr_raw, y_tr_raw)
    p = est.predict(X_te_raw)
    pr = est.predict_proba(X_te_raw)[:, 1]

    return pd.DataFrame(
        [
            {
                "split_regime": "Raw UCI (with duplicates)",
                "model": best_model_name,
                "n_rows": len(raw_bundle.X),
                "n_test": len(y_te_raw),
                "cv_f1_mean": round(float(cv_scores.mean()), 4),
                "test_f1": round(float(f1_score(y_te_raw, p)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_te_raw, pr)), 4),
                "test_pr_auc": round(float(average_precision_score(y_te_raw, pr)), 4),
            }
        ]
    )


def normalize_shap_values(sv: Any) -> np.ndarray:
    """Normalize SHAP output across versions/estimators to a 2D array (n_samples, n_features) for class 1."""
    if isinstance(sv, list):
        arr = np.asarray(sv[1] if len(sv) > 1 else sv[0])
    else:
        arr = np.asarray(sv)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    return arr


def compute_direction(col_values: np.ndarray, shap_col: np.ndarray) -> str:
    """Summarize whether higher feature values push predictions toward phishing or legitimate."""
    col = np.asarray(col_values, dtype=float)
    sv = np.asarray(shap_col, dtype=float)
    if np.std(col) == 0 or np.std(sv) == 0:
        return "no clear direction"
    r = float(np.corrcoef(col, sv)[0, 1])
    if abs(r) < 0.05:
        return "mixed / non-linear"
    return "higher value -> phishing" if r > 0 else "higher value -> legitimate"


def compute_shap_and_permutation(
    tree_model: Any,
    tree_model_name: str,
    X_te: pd.DataFrame,
    y_te: pd.Series,
    feature_names: list[str],
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Compute SHAP values and permutation importance on the held-out test set."""
    explainer = shap.TreeExplainer(tree_model)
    # RandomForest with many unpruned trees can take several minutes for exact TreeSHAP;
    # approximate=True keeps runtime sub-second while preserving global/local structure.
    if isinstance(tree_model, RandomForestClassifier):
        sv_raw = explainer.shap_values(X_te, approximate=True)
    else:
        sv_raw = explainer.shap_values(X_te)
    sv = normalize_shap_values(sv_raw)

    mean_abs = np.abs(sv).mean(axis=0)
    perm = permutation_importance(
        tree_model, X_te, y_te, scoring="f1", n_repeats=10, random_state=seed, n_jobs=-1
    )
    order = np.argsort(mean_abs)[::-1]

    top_df = pd.DataFrame(
        {
            "rank": range(1, len(feature_names) + 1),
            "feature": [feature_names[i] for i in order],
            "mean_abs_shap": [round(float(mean_abs[i]), 4) for i in order],
            "perm_importance_f1": [round(float(perm.importances_mean[i]), 4) for i in order],
            "direction": [compute_direction(X_te.iloc[:, i].to_numpy(), sv[:, i]) for i in order],
        }
    )
    return sv, top_df


def extract_error_case_details(
    X_te: pd.DataFrame,
    y_te: pd.Series,
    preds_best: np.ndarray,
    proba_best: np.ndarray,
    sv: np.ndarray,
    feature_names: list[str],
    top_k: int = 5,
) -> dict[str, dict[str, Any]]:
    """Extract highest-confidence false negative and false positive examples with local SHAP drivers."""
    y_arr = y_te.to_numpy()
    cases: dict[str, dict[str, Any]] = {}

    fn_idx = np.where((y_arr == 1) & (preds_best == 0))[0]
    if len(fn_idx) > 0:
        # Worst FN: lowest predicted phishing probability among actual phishing sites
        pos = int(fn_idx[np.argmin(proba_best[fn_idx])])
        order = np.argsort(np.abs(sv[pos]))[::-1][:top_k]
        cases["false_negative"] = {
            "pos": pos,
            "proba": float(proba_best[pos]),
            "drivers": [
                (feature_names[i], float(X_te.iloc[pos, i]), float(sv[pos, i]))
                for i in order
            ],
        }

    fp_idx = np.where((y_arr == 0) & (preds_best == 1))[0]
    if len(fp_idx) > 0:
        # Worst FP: highest predicted phishing probability among actual legitimate sites
        pos = int(fp_idx[np.argmax(proba_best[fp_idx])])
        order = np.argsort(np.abs(sv[pos]))[::-1][:top_k]
        cases["false_positive"] = {
            "pos": pos,
            "proba": float(proba_best[pos]),
            "drivers": [
                (feature_names[i], float(X_te.iloc[pos, i]), float(sv[pos, i]))
                for i in order
            ],
        }

    return cases


def save_plots(
    res_dir: str,
    test_rows: dict[str, dict[str, float]],
    y_te: pd.Series,
    preds: dict[str, np.ndarray],
    probas: dict[str, np.ndarray],
    best_name: str,
    best_tree_name: str,
    X_te: pd.DataFrame,
    sv: np.ndarray,
    error_cases: dict[str, dict[str, Any]],
) -> None:
    """Generate and save all evaluation, calibration, and SHAP plots."""
    y_arr = y_te.to_numpy()
    non_dummy = [m for m in test_rows if not m.startswith("Dummy")]

    # 1) Model comparison bar chart
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    width = 0.8 / len(non_dummy)
    for i, name in enumerate(non_dummy):
        r = test_rows[name]
        ax.bar(np.arange(len(metric_keys)) + i * width, [r[k] for k in metric_keys], width, label=name)
    ax.set_xticks(np.arange(len(metric_keys)) + width * (len(non_dummy) - 1) / 2)
    ax.set_xticklabels(metric_labels)
    lo = min(min(test_rows[n][k] for k in metric_keys) for n in non_dummy)
    ax.set_ylim(max(0.0, lo - 0.05), 1.005)
    ax.set_ylabel("Score (held-out test set)")
    ax.set_title("Model comparison on leak-free held-out test set")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "model_comparison.png"), dpi=150)
    plt.close()

    # 2) Confusion matrix of the selected model
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ConfusionMatrixDisplay.from_predictions(
        y_arr, preds[best_name], display_labels=["Legitimate", "Phishing"], ax=ax, colorbar=False
    )
    ax.set_title(f"{best_name} (test set)")
    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    # 3) ROC, Precision-Recall, and Calibration curves
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    for name in non_dummy:
        pr = probas[name]
        fpr, tpr, _ = roc_curve(y_arr, pr)
        axes[0].plot(fpr, tpr, label=f"{name} ({test_rows[name]['roc_auc']:.3f})")
        prec, rec, _ = precision_recall_curve(y_arr, pr)
        axes[1].plot(rec, prec, label=f"{name} ({test_rows[name]['pr_auc']:.3f})")
        frac_pos, mean_pred = calibration_curve(y_arr, pr, n_bins=10, strategy="uniform")
        axes[2].plot(mean_pred, frac_pos, marker="o", label=f"{name} (Brier {test_rows[name]['brier']:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].grid(alpha=0.3)

    axes[2].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfectly calibrated")
    axes[2].set_xlabel("Mean predicted probability")
    axes[2].set_ylabel("Fraction of positives")
    axes[2].set_title("Calibration Curve")
    axes[2].legend(loc="upper left", fontsize=8)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "roc_pr_calibration.png"), dpi=150)
    plt.close()

    # 4) SHAP global beeswarm summary
    plt.figure()
    shap.summary_plot(sv, X_te, max_display=15, show=False)
    plt.title(f"SHAP Summary ({best_tree_name})")
    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "shap_summary.png"), dpi=150)
    plt.close()

    # 5) SHAP bar chart
    plt.figure()
    shap.summary_plot(sv, X_te, plot_type="bar", max_display=15, show=False)
    plt.title(f"Top 15 Features by Mean |SHAP| ({best_tree_name})")
    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "shap_bar.png"), dpi=150)
    plt.close()

    # 6) Local SHAP error case studies (worst FN and worst FP)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for ax, key, title_prefix in [
        (axes[0], "false_negative", "Worst False Negative (Phishing missed)"),
        (axes[1], "false_positive", "Worst False Positive (Legit flagged)"),
    ]:
        if key in error_cases:
            info = error_cases[key]
            drivers = info["drivers"][::-1]
            labels = [f"{f}={v:g}" for f, v, _ in drivers]
            vals = [s for _, _, s in drivers]
            colors = ["#d62728" if s > 0 else "#1f77b4" for s in vals]
            ax.barh(labels, vals, color=colors)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("SHAP value (log-odds impact on phishing)")
            ax.set_title(f"{title_prefix}\nP(phishing) = {info['proba']:.3f}")
            ax.grid(axis="x", linestyle="--", alpha=0.3)
        else:
            ax.text(0.5, 0.5, f"No {key.replace('_', ' ')}s in test set", ha="center", va="center")
            ax.set_axis_off()

    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "shap_error_cases.png"), dpi=150)
    plt.close()


def run_pipeline(
    csv_path: str = "data/phishing.csv",
    target: str = "Result",
    phishing_value: int = -1,
    seed: int = 42,
    test_size: float = 0.2,
    deduplicate: bool = True,
    tune: bool = True,
    res_dir: str = "results",
    report_path: str = "REPORT.md",
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Execute the full training, validation, explainability, and reporting pipeline."""
    os.makedirs(res_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    bundle = prepare_dataset(df, target=target, phishing_value=phishing_value, deduplicate=deduplicate)

    X_tr, X_te, y_tr, y_te, groups_tr = split_data(
        bundle.X, bundle.y, bundle.groups, test_size=test_size, seed=seed
    )

    fitted, cv_f1, best_params, fit_seconds = fit_and_select_models(
        X_tr, y_tr, groups_tr, seed=seed, tune=tune, n_splits=5
    )

    non_dummy = [m for m in fitted if not m.startswith("Dummy")]
    best_name = max(non_dummy, key=lambda k: cv_f1[k][0])
    best_tree_name = max(TREE_MODELS, key=lambda k: cv_f1[k][0])
    print("Selected by CV:", best_name, "| tree model for SHAP:", best_tree_name)

    test_rows, preds, probas = evaluate_models(fitted, X_te, y_te, seed=seed, n_boot=n_boot)

    metrics_df = pd.DataFrame(
        [
            {
                "model": n,
                "cv_f1_mean": cv_f1[n][0],
                "cv_f1_std": cv_f1[n][1],
                **test_rows[n],
                "fit_seconds": fit_seconds[n],
                "best_params": str(best_params[n]) if best_params[n] else "default",
            }
            for n in fitted
        ]
    )
    metrics_df.round(4).to_csv(os.path.join(res_dir, "metrics.csv"), index=False)

    y_arr = y_te.to_numpy()
    tn, fp, fn, tp = confusion_matrix(y_arr, preds[best_name], labels=[0, 1]).ravel()

    thresh_df = compute_threshold_table(y_arr, probas[best_name])
    thresh_df.to_csv(os.path.join(res_dir, "threshold_analysis.csv"), index=False)

    # Leakage audit: compare selected model on leak-free split vs raw split with duplicates
    raw_audit_df = run_raw_leakage_audit(
        df,
        target=target,
        phishing_value=phishing_value,
        best_model_name=best_name,
        best_model_estimator=fitted[best_name],
        test_size=test_size,
        seed=seed,
    )
    dedup_audit_row = pd.DataFrame(
        [
            {
                "split_regime": "Deduplicated + Group Split (leak-free)" if deduplicate else "Current Split",
                "model": best_name,
                "n_rows": bundle.n_rows_used,
                "n_test": len(y_te),
                "cv_f1_mean": round(cv_f1[best_name][0], 4),
                "test_f1": round(test_rows[best_name]["f1"], 4),
                "test_roc_auc": round(test_rows[best_name]["roc_auc"], 4),
                "test_pr_auc": round(test_rows[best_name]["pr_auc"], 4),
            }
        ]
    )
    leakage_df = pd.concat([dedup_audit_row, raw_audit_df], ignore_index=True)
    leakage_df.to_csv(os.path.join(res_dir, "leakage_audit.csv"), index=False)

    sv, top_df = compute_shap_and_permutation(
        fitted[best_tree_name], best_tree_name, X_te, y_te, bundle.feature_names, seed=seed
    )
    top_df.to_csv(os.path.join(res_dir, "top_features.csv"), index=False)

    error_cases = extract_error_case_details(
        X_te, y_te, preds[best_name], probas[best_name], sv, bundle.feature_names
    )

    save_plots(
        res_dir=res_dir,
        test_rows=test_rows,
        y_te=y_te,
        preds=preds,
        probas=probas,
        best_name=best_name,
        best_tree_name=best_tree_name,
        X_te=X_te,
        sv=sv,
        error_cases=error_cases,
    )

    # Error group feature means
    top3 = list(top_df["feature"].head(3))
    pred_best = preds[best_name]
    masks = {
        "False negatives (phishing predicted safe)": (y_arr == 1) & (pred_best == 0),
        "True positives": (y_arr == 1) & (pred_best == 1),
        "True negatives": (y_arr == 0) & (pred_best == 0),
        "False positives (safe predicted phishing)": (y_arr == 0) & (pred_best == 1),
    }
    err_rows = []
    for gname, m in masks.items():
        n = int(m.sum())
        vals = [f"{X_te.loc[X_te.index[m], f].mean():.2f}" if n else "n/a" for f in top3]
        err_rows.append([gname, n] + vals)

    b = test_rows[best_name]
    n_test = len(y_te)

    res_rows = [
        [
            n,
            f"{cv_f1[n][0]:.3f} ± {cv_f1[n][1]:.3f}",
            f"{r['accuracy']:.3f}",
            f"{r['precision']:.3f}",
            f"{r['recall']:.3f}",
            f"{r['f1']:.3f} [{r['f1_ci_low']:.3f}, {r['f1_ci_high']:.3f}]",
            f"{r['roc_auc']:.3f}",
            f"{r['pr_auc']:.3f}",
            f"{r['brier']:.3f}",
        ]
        for n, r in test_rows.items()
    ]

    top10_rows = [
        [int(r.rank), f"`{r.feature}`", f"{r.mean_abs_shap:.4f}", f"{r.perm_importance_f1:.4f}", r.direction]
        for r in top_df.head(10).itertuples()
    ]

    leakage_rows = [
        [
            r.split_regime,
            r.n_rows,
            r.n_test,
            f"{r.cv_f1_mean:.4f}",
            f"{r.test_f1:.4f}",
            f"{r.test_roc_auc:.4f}",
            f"{r.test_pr_auc:.4f}",
        ]
        for r in leakage_df.itertuples()
    ]

    thresh_rows = [
        [
            f"{r.threshold:.1f}",
            f"{r.precision:.3f}",
            f"{r.recall:.3f}",
            f"{r.f1:.3f}",
            r.false_negatives,
            r.false_positives,
        ]
        for r in thresh_df.itertuples()
    ]

    tuned_rows = [
        [n, f"`{best_params[n]}`" if best_params[n] else "default"]
        for n in fitted
    ]

    error_case_notes = []
    if "false_negative" in error_cases:
        fn_case = error_cases["false_negative"]
        drivers_txt = ", ".join(f"`{f}`={v:g} (SHAP {s:+.3f})" for f, v, s in fn_case["drivers"][:3])
        error_case_notes.append(
            f"- **Worst false negative** (predicted P(phishing) = {fn_case['proba']:.3f}): top drivers pushing away from phishing were {drivers_txt}."
        )
    if "false_positive" in error_cases:
        fp_case = error_cases["false_positive"]
        drivers_txt = ", ".join(f"`{f}`={v:g} (SHAP {s:+.3f})" for f, v, s in fp_case["drivers"][:3])
        error_case_notes.append(
            f"- **Worst false positive** (predicted P(phishing) = {fp_case['proba']:.3f}): top drivers pushing toward phishing were {drivers_txt}."
        )
    error_case_md = "\n".join(error_case_notes) if error_case_notes else "- No misclassifications occurred on the test set."

    limits = [
        "This is one benchmark dataset (donated to UCI in 2015) with 30 pre-extracted heuristic features. "
        "Modern phishing campaigns evolve rapidly, so performance on live traffic may differ.",
        "The split is stratified by feature-vector group rather than chronological timestamp, so temporal drift is not measured.",
        f"Exact duplicate audit: the raw file contains {bundle.n_exact_dupes} exact duplicate rows and "
        f"{bundle.n_conflicting_vectors} feature vectors with conflicting labels (both phishing and legitimate). "
        "Because 30 discrete features cannot distinguish two distinct URLs that share the same feature signature, "
        "those conflicting pairs represent irreducible Bayes error.",
        "SHAP attributions measure what the trained model relies on under its feature distribution, not causal mechanisms of phishing.",
    ]
    limits_md = "\n".join(f"- {l}" for l in limits)
    size_note = "" if bundle.n_rows_raw == UCI_ROWS else f" (UCI documents {UCI_ROWS})"

    split_desc = (
        f"Removed {bundle.n_exact_dupes} exact duplicate rows (keeping {bundle.n_rows_used} unique records) and used "
        f"`StratifiedGroupKFold` grouped by the 30-feature signature hash (`random_state={seed}`) so zero identical "
        "feature vectors appear in both train and test."
        if deduplicate
        else f"Split the raw {bundle.n_rows_used} rows with `stratify=y` (`random_state={seed}`)."
    )

    report = f"""# Phishing Detection with Explainable Machine Learning

**Author:** Shayad Fakir · **Year:** 2026

## Summary

On the {DATASET_NAME} dataset, after auditing and removing **{bundle.n_exact_dupes} exact duplicate rows** ({100 * bundle.n_exact_dupes / bundle.n_rows_raw:.1f}% of the raw file) and enforcing a leak-free group-aware split, **{best_name}** was selected by 5-fold cross-validation on the training set. On the held-out test set ({n_test} unique website records) it achieved **accuracy {b['accuracy']:.3f}**, **precision {b['precision']:.3f}**, **recall {b['recall']:.3f}**, **F1 {b['f1']:.3f}** (95% CI [{b['f1_ci_low']:.3f}, {b['f1_ci_high']:.3f}]), **ROC-AUC {b['roc_auc']:.3f}** (95% CI [{b['roc_auc_ci_low']:.3f}, {b['roc_auc_ci_high']:.3f}]), **PR-AUC {b['pr_auc']:.3f}**, and **Brier score {b['brier']:.3f}**. According to SHAP on {best_tree_name}, the strongest predictors are `{top3[0]}`, `{top3[1]}` and `{top3[2]}`.

## 1. Research question

Which website features best separate phishing sites from legitimate ones, and how reliably do tuned classifiers generalize to unseen websites once duplicate leakage is removed?

## 2. Background

Phishing websites imitate trusted domains to steal credentials. Mohammad, Thabtah, and McCluskey compiled 30 structural, SSL/domain, and page-behavior indicators [1][2] and later studied rule-based and neural classifiers on this benchmark [3][4]. This project establishes naive (`DummyClassifier`) and linear (`LogisticRegression`) baselines alongside tuned tree ensembles (`RandomForest`, `XGBoost` [6][7]), evaluates calibration and decision-threshold trade-offs, and applies SHAP [5] plus permutation importance to explain both global feature drivers and individual misclassifications.

## 3. Dataset & Data Quality Audit

- **Source:** {DATASET_NAME}, UCI Machine Learning Repository ({DATASET_URL}), DOI 10.24432/C51W2X
- **Creators:** Rami Mohammad, Lee McCluskey (donated 2015). License: CC BY 4.0.
- **Raw file:** {bundle.n_rows_raw} rows{size_note}, {len(bundle.feature_names)} numeric features, {bundle.n_missing} missing values.
- **Duplicate audit:** {bundle.n_exact_dupes} exact duplicate rows ({100 * bundle.n_exact_dupes / bundle.n_rows_raw:.1f}%), {bundle.n_feature_dupes} feature-vector duplicates, and {bundle.n_conflicting_vectors} feature vectors appearing with both phishing and legitimate labels.
- **Modeled dataset:** {bundle.n_rows_used} records (`{bundle.target_col}` where `{phishing_value}` = phishing). Class balance: {bundle.n_phish} phishing ({100 * bundle.n_phish / bundle.n_rows_used:.1f}%) and {bundle.n_legit} legitimate ({100 * bundle.n_legit / bundle.n_rows_used:.1f}%).

## 4. Method

1. **Leak-free splitting:** {split_desc}
2. **Baselines & Tuning:** Evaluated a naive majority baseline (`DummyClassifier`), standardized `LogisticRegression`, `RandomForest`, and `XGBoost` using 5-fold cross-validation (`{'StratifiedGroupKFold' if deduplicate else 'StratifiedKFold'}`) on the training set only (no test-set leakage).
3. **Final evaluation:** Fitted each selected model on the full training set and evaluated once on the held-out test set with 1,000-sample percentile bootstrap 95% confidence intervals.
4. **Threshold & calibration analysis:** Inspected ROC, Precision-Recall, reliability calibration curves, and classification thresholds from `0.2` to `0.8`.
5. **Explainability:** Ran SHAP `TreeExplainer` on {best_tree_name} together with 10-repeat permutation importance on the held-out test set, plus local SHAP explanations of the highest-confidence false negative and false positive.

**Selected hyperparameters (train-CV only):**

{md_table(["Model", "Selected hyperparameters"], tuned_rows)}

## 5. Results

{md_table(["Model", "CV F1 (5-fold)", "Accuracy", "Precision", "Recall", "F1 [95% CI]", "ROC-AUC", "PR-AUC", "Brier"], res_rows)}

Test-set evaluation uses {n_test} held-out records. Selected model: **{best_name}**.

![Model comparison](results/model_comparison.png)

![ROC, PR, and Calibration curves](results/roc_pr_calibration.png)

**Confusion matrix ({best_name}, threshold = 0.50, test set):**

{md_table(["", "Predicted legitimate", "Predicted phishing"], [["Actually legitimate", tn, fp], ["Actually phishing", fn, tp]])}

![Confusion matrix](results/confusion_matrix.png)

### Duplicate Leakage Audit

Randomly splitting the raw 11,055-row UCI file allows exact duplicates to appear in both train and test sets, artificially inflating performance:

{md_table(["Split regime", "Rows", "Test n", "CV F1", "Test F1", "Test ROC-AUC", "Test PR-AUC"], leakage_rows)}

### Decision Threshold Sensitivity ({best_name})

In phishing detection, a false negative (sending a user to a malicious site) is typically much costlier than a false positive (warning on a safe site). Lowering the decision threshold trades a modest increase in false positives for higher phishing recall:

{md_table(["Threshold", "Precision", "Recall", "F1", "False negatives", "False positives"], thresh_rows)}

## 6. Explainability with SHAP & Permutation Importance

Top 10 features for {best_tree_name} ranked by mean absolute SHAP value (all {len(bundle.feature_names)} features are in `results/top_features.csv`):

{md_table(["Rank", "Feature", "Mean abs(SHAP)", "Perm. Importance (F1)", "Direction"], top10_rows)}

![SHAP summary plot](results/shap_summary.png)

![SHAP feature importance](results/shap_bar.png)

## 7. Error Analysis

- **False negatives** (phishing predicted safe): **{fn}** on the test set at threshold 0.50.
- **False positives** (safe predicted phishing): **{fp}** on the test set at threshold 0.50.
{error_case_md}

Mean values of the top 3 SHAP features across prediction outcomes:

{md_table(["Group", "n"] + [f"mean `{f}`" for f in top3], err_rows)}

![Local SHAP error cases](results/shap_error_cases.png)

## 8. Limitations

{limits_md}

## 9. Reproducibility

- Seed: {seed}. Test fraction: {test_size}. Deduplication enabled: {deduplicate}. Hyperparameter tuning enabled: {tune}.
- Python {platform.python_version()}, scikit-learn {sklearn.__version__}, XGBoost {getattr(xgboost, '__version__', 'n/a')}, SHAP {getattr(shap, '__version__', 'n/a')}, pandas {pd.__version__}, NumPy {np.__version__}.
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
"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\nWrote {report_path} and files in {res_dir}/:")
    for fn_ in sorted(os.listdir(res_dir)):
        print("  ", fn_)

    return {
        "best_name": best_name,
        "best_tree_name": best_tree_name,
        "metrics_df": metrics_df,
        "top_df": top_df,
        "leakage_df": leakage_df,
        "thresh_df": thresh_df,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phishing website detection with explainable ML (SHAP).")
    parser.add_argument("--csv", default="data/phishing.csv", help="path to the dataset CSV")
    parser.add_argument("--target", default="Result", help="name of the label column (case-insensitive)")
    parser.add_argument("--phishing-value", type=int, default=-1, help="label value meaning phishing (UCI: -1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--no-dedup", action="store_true", help="keep exact duplicate rows instead of deduplicating")
    parser.add_argument("--no-tune", action="store_true", help="use default model hyperparameters without GridSearchCV")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        csv_path=args.csv,
        target=args.target,
        phishing_value=args.phishing_value,
        seed=args.seed,
        test_size=args.test_size,
        deduplicate=not args.no_dedup,
        tune=not args.no_tune,
    )
