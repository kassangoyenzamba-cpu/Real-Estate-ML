"""
Unit tests for src/trainer.py and src/evaluator.py.
Run with:  pytest tests/
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_regression

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.trainer import split_data, train_linear_regression, train_random_forest
from src.evaluator import compute_metrics, best_model_by_mae
from config import TARGET


@pytest.fixture
def regression_df():
    X, y = make_regression(n_samples=150, n_features=4, noise=5.0, random_state=42)
    df = pd.DataFrame(X, columns=["year_sold", "beds", "sqft", "property_type_Condo"])
    df["property_type_Condo"] = (df["property_type_Condo"] > 0).astype(int)
    df[TARGET] = y
    return df


def test_split_data_respects_test_size(regression_df):
    x_train, x_test, y_train, y_test = split_data(regression_df, test_size=0.2, random_state=1)
    assert len(x_test) == 30
    assert len(x_train) == 120


def test_split_data_excludes_target_from_features(regression_df):
    x_train, x_test, y_train, y_test = split_data(regression_df, test_size=0.2, random_state=1)
    assert TARGET not in x_train.columns
    assert TARGET not in x_test.columns


def test_split_data_with_stratify_column(regression_df):
    x_train, x_test, y_train, y_test = split_data(
        regression_df, test_size=0.2, random_state=1, stratify_col="property_type_Condo"
    )
    # proportions of the stratify column should be roughly preserved
    full_ratio = regression_df["property_type_Condo"].mean()
    train_ratio = x_train["property_type_Condo"].mean()
    assert abs(full_ratio - train_ratio) < 0.15


def test_split_data_with_none_stratify_string(regression_df):
    """The sidebar passes the literal string 'None' when no stratify
    column is selected, this should behave the same as passing no
    stratify column at all rather than raising an error."""
    x_train, x_test, y_train, y_test = split_data(regression_df, test_size=0.2, random_state=1, stratify_col="None")
    assert len(x_train) + len(x_test) == len(regression_df)


def test_train_linear_regression_returns_fitted_model(regression_df):
    x_train, x_test, y_train, y_test = split_data(regression_df, test_size=0.2, random_state=1)
    model = train_linear_regression(x_train, y_train)
    preds = model.predict(x_test)
    assert len(preds) == len(x_test)


def test_train_random_forest_max_depth_zero_means_none(regression_df):
    x_train, x_test, y_train, y_test = split_data(regression_df, test_size=0.2, random_state=1)
    model = train_random_forest(x_train, y_train, n_estimators=10, max_depth=0, random_state=1)
    assert model.max_depth is None


def test_compute_metrics_returns_expected_keys(regression_df):
    x_train, x_test, y_train, y_test = split_data(regression_df, test_size=0.2, random_state=1)
    model = train_linear_regression(x_train, y_train)
    preds = model.predict(x_test)
    result = compute_metrics(y_test, preds)
    assert set(result.keys()) == {"MAE", "RMSE", "R2"}
    assert result["MAE"] >= 0
    assert result["RMSE"] >= 0


def test_compute_metrics_perfect_prediction_has_zero_error():
    y_true = [100, 200, 300]
    result = compute_metrics(y_true, y_true)
    assert result["MAE"] == 0
    assert result["RMSE"] == 0
    assert result["R2"] == 1


def test_best_model_by_mae_picks_lower_mae():
    metrics = {
        "Linear Regression": {"MAE": 90000, "RMSE": 100000, "R2": 0.5},
        "Random Forest": {"MAE": 45000, "RMSE": 60000, "R2": 0.8},
    }
    assert best_model_by_mae(metrics) == "Random Forest"
