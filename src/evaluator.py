"""
Evaluation metric helpers for regression models. Pure scikit-learn, no Streamlit.
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


def best_model_by_mae(metrics_by_model: dict) -> str:
    """Given {model_name: metrics_dict}, return the name of the model with
    the lowest MAE."""
    return min(metrics_by_model, key=lambda name: metrics_by_model[name]["MAE"])
