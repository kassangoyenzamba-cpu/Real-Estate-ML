"""
Reusable Streamlit input widgets. UI only, delegates all logic to src/.
"""

import streamlit as st

from src.data_loader import load_csv
from src.preprocessor import classify_features, default_value_for


def sidebar_data_source(filename: str, key_prefix: str = "data"):
    """Radio plus uploader for choosing a CSV source. Returns a DataFrame or None."""
    src = st.sidebar.radio("Data source", [f"Use {filename} in folder", "Upload CSV"], key=f"{key_prefix}_src")
    if src == f"Use {filename} in folder":
        try:
            return load_csv(filename)
        except FileNotFoundError:
            st.sidebar.warning(f"`{filename}` not found next to this script. Upload it instead.")
            return None
    uploaded = st.sidebar.file_uploader("Upload CSV", type="csv", key=f"{key_prefix}_upload")
    return load_csv(uploaded) if uploaded is not None else None


def sidebar_split_settings(feature_cols: list, default_stratify_col: str, default_test_size: float, default_random_state: int):
    test_size = st.sidebar.slider("Test size", 0.1, 0.5, default_test_size, 0.05)

    stratify_options = ["None"] + feature_cols
    default_idx = stratify_options.index(default_stratify_col) if default_stratify_col in stratify_options else 0
    stratify_col = st.sidebar.selectbox("Stratify by (optional)", stratify_options, index=default_idx)

    random_state = st.sidebar.number_input("Random state", value=default_random_state, step=1)
    return test_size, stratify_col, int(random_state)


def sidebar_rf_settings(default_n_estimators: int, default_criterion: str, default_max_depth: int):
    n_estimators = st.sidebar.slider("n_estimators", 50, 500, default_n_estimators, 50)
    criterion = st.sidebar.selectbox(
        "criterion", ["squared_error", "absolute_error", "friedman_mse", "poisson"],
        index=["squared_error", "absolute_error", "friedman_mse", "poisson"].index(default_criterion),
    )
    max_depth = st.sidebar.slider("max_depth (0 = None)", 0, 50, default_max_depth, 1)
    return n_estimators, criterion, max_depth


def property_form(df, feature_cols: list, key_prefix: str = "predict") -> dict:
    """Render one widget per feature, matched to the true nature of that
    column (binary selector, integer stepper, or float input) rather than
    defaulting every field to a float. This is what keeps a field like
    year_sold or beds showing a clean whole number instead of something
    like 2007.02."""
    kinds = classify_features(df, feature_cols)
    values = {}

    n_cols = 3
    cols = st.columns(n_cols)
    for i, col in enumerate(feature_cols):
        kind = kinds[col]
        series = df[col]
        default = default_value_for(series, kind)

        with cols[i % n_cols]:
            if kind == "binary":
                values[col] = st.selectbox(col, [0, 1], index=default, key=f"{key_prefix}_{col}")
            elif kind == "integer":
                values[col] = st.number_input(
                    col, value=int(default), step=1,
                    min_value=int(series.min()), max_value=int(series.max() * 2) if series.max() > 0 else 100,
                    key=f"{key_prefix}_{col}",
                )
            else:
                values[col] = st.number_input(
                    col, value=float(default),
                    min_value=float(series.min()), max_value=float(series.max()) * 2,
                    key=f"{key_prefix}_{col}",
                )
    return values
