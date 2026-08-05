"""
Model training logic: split and fit. Pure scikit-learn, no Streamlit.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from config import TARGET


def split_data(df: pd.DataFrame, test_size: float, random_state: int, stratify_col: str = None):
    x = df.drop(columns=[TARGET])
    y = df[TARGET]
    stratify_arr = df[stratify_col] if stratify_col and stratify_col != "None" else None
    return train_test_split(x, y, test_size=test_size, random_state=random_state, stratify=stratify_arr)


def train_linear_regression(x_train, y_train) -> LinearRegression:
    model = LinearRegression()
    model.fit(x_train, y_train)
    return model


def train_random_forest(x_train, y_train, n_estimators: int = 200, criterion: str = "squared_error",
                         max_depth: int = 0, random_state: int = 42) -> RandomForestRegressor:
    depth = None if max_depth == 0 else max_depth
    model = RandomForestRegressor(
        n_estimators=n_estimators, criterion=criterion, max_depth=depth, random_state=random_state
    )
    model.fit(x_train, y_train)
    return model
