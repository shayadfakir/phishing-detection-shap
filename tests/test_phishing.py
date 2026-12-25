"""Unit and integration tests for phishing.py."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import phishing


def _make_synthetic_df(n_rows: int = 120, seed: int = 0, with_dupes: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.choice([-1, 0, 1], size=(n_rows, 8))
    # Strong signal in f0 and f1 so models learn non-trivial separation
    score = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.4 * X[:, 2]
    y = np.where(score >= 0, -1, 1)
    cols = [f"feat_{i}" for i in range(8)]
    df = pd.DataFrame(X, columns=cols)
    df["result"] = y
    if with_dupes:
        df = pd.concat([df, df.iloc[:15]], ignore_index=True)
    return df


def test_resolve_target_column_variants():
    df = pd.DataFrame({"a": [1, 2], "result": [-1, 1]})
    assert phishing.resolve_target_column(df, "result") == "result"
    assert phishing.resolve_target_column(df, "Result") == "result"
    assert phishing.resolve_target_column(df, "missing_col") == "result"


def test_prepare_dataset_deduplicates_and_drops_ids():
    df = _make_synthetic_df(60, seed=1, with_dupes=True)
    df.insert(0, "id", range(len(df)))
    bundle = phishing.prepare_dataset(df, target="Result", phishing_value=-1, deduplicate=True)

    assert "id" not in bundle.feature_names
    assert len(bundle.feature_names) == 8
    assert bundle.n_rows_raw == 75
    assert bundle.n_exact_dupes >= 15
    assert bundle.n_rows_used == bundle.n_rows_raw - bundle.n_exact_dupes
    assert bundle.groups is not None
    assert set(bundle.y.unique()).issubset({0, 1})


def test_split_data_has_zero_feature_overlap():
    df = _make_synthetic_df(100, seed=2, with_dupes=False)
    # Inject a conflicting label for an existing feature vector
    conflicting = df.iloc[[0]].copy()
    conflicting["result"] = -conflicting["result"]
    df = pd.concat([df, conflicting], ignore_index=True)

    bundle = phishing.prepare_dataset(df, target="result", phishing_value=-1, deduplicate=True)
    X_tr, X_te, y_tr, y_te, groups_tr = phishing.split_data(
        bundle.X, bundle.y, bundle.groups, test_size=0.2, seed=42
    )

    tr_sigs = set(map(tuple, X_tr.to_numpy()))
    te_sigs = set(map(tuple, X_te.to_numpy()))
    assert tr_sigs.isdisjoint(te_sigs)
    assert len(X_tr) + len(X_te) == len(bundle.X)
    assert groups_tr is not None and len(groups_tr) == len(X_tr)


def test_normalize_shap_values_shapes():
    arr_2d = np.ones((10, 5))
    assert phishing.normalize_shap_values(arr_2d).shape == (10, 5)

    arr_list = [np.zeros((10, 5)), np.ones((10, 5))]
    out_list = phishing.normalize_shap_values(arr_list)
    assert out_list.shape == (10, 5)
    assert np.all(out_list == 1)

    arr_3d = np.stack([np.zeros((10, 5)), np.full((10, 5), 2.0)], axis=-1)
    out_3d = phishing.normalize_shap_values(arr_3d)
    assert out_3d.shape == (10, 5)
    assert np.all(out_3d == 2.0)


def test_compute_direction_and_bootstrap_ci():
    x = np.array([-1, -1, 0, 1, 1], dtype=float)
    assert phishing.compute_direction(x, x * 0.5) == "higher value -> phishing"
    assert phishing.compute_direction(x, -x * 0.5) == "higher value -> legitimate"
    assert phishing.compute_direction(np.ones(5), x) == "no clear direction"

    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 1, 0, 1, 0, 0, 1, 0])
    lo, hi = phishing.bootstrap_ci(y_true, y_pred, lambda yt, yp: (yt == yp).mean(), n_boot=50, seed=42)
    assert 0.0 <= lo <= hi <= 1.0


def test_run_pipeline_end_to_end_smoke(tmp_path: Path):
    df = _make_synthetic_df(160, seed=7, with_dupes=True)
    csv_path = tmp_path / "synthetic.csv"
    res_dir = tmp_path / "results"
    report_path = tmp_path / "REPORT.md"
    df.to_csv(csv_path, index=False)

    out = phishing.run_pipeline(
        csv_path=str(csv_path),
        target="Result",
        phishing_value=-1,
        seed=42,
        test_size=0.2,
        deduplicate=True,
        tune=False,
        res_dir=str(res_dir),
        report_path=str(report_path),
        n_boot=50,
    )

    assert out["best_name"] in ("Logistic Regression", "Random Forest", "XGBoost")
    assert report_path.exists()
    expected_files = [
        "metrics.csv",
        "top_features.csv",
        "threshold_analysis.csv",
        "leakage_audit.csv",
        "model_comparison.png",
        "confusion_matrix.png",
        "roc_pr_calibration.png",
        "shap_summary.png",
        "shap_bar.png",
        "shap_error_cases.png",
    ]
    for fname in expected_files:
        fpath = res_dir / fname
        assert fpath.exists(), f"Missing output file: {fname}"
        assert os.path.getsize(fpath) > 0
