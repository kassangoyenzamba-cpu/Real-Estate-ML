"""
Real Estate Price Prediction — Interactive ML Dashboard (modular)
=====================================================================
Entry point: layout, navigation, sidebar. All data and ML logic lives in
src/, all reusable UI pieces live in components/.

Run with:
    streamlit run app.py

Place `final.csv` in this folder, or upload it from the sidebar.
"""

import pandas as pd
import streamlit as st

import config
from src.trainer import split_data, train_linear_regression, train_random_forest
from src.evaluator import compute_metrics, best_model_by_mae
from src.predictor import make_bundle, serialize_bundle, load_bundle_from_bytes, predict_price
from components.inputs import sidebar_data_source, sidebar_split_settings, sidebar_rf_settings, property_form
from components.charts import (
    correlation_heatmap, target_correlation_bar, distribution_chart, scatter_vs_target,
    coefficients_bar, feature_importance_bar, predicted_vs_actual,
)

# --------------------------------------------------------------------------
st.set_page_config(page_title="Real Estate ML Dashboard", page_icon="🏠", layout="wide")

for key, default in {
    "df": None,
    "x_train": None, "x_test": None, "y_train": None, "y_test": None,
    "lr_model": None, "rf_model": None,
    "lr_metrics": None, "rf_metrics": None,
    "trained": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# --------------------------------------------------------------------------
# Sidebar, data loading
# --------------------------------------------------------------------------
st.sidebar.title("🏠 Real Estate ML")
st.sidebar.markdown("### 1. Load data")

df = sidebar_data_source(config.CSV_PATH, "re")
if df is not None:
    st.session_state.df = df

if st.session_state.df is None:
    st.title(" Real Estate Price Prediction — ML Dashboard")
    st.info("Load `final.csv` (or upload your own CSV) from the sidebar to get started.")
    st.stop()

df = st.session_state.df
TARGET = config.TARGET

if TARGET not in df.columns:
    st.error(f"Dataset must contain a '{TARGET}' column as the prediction target.")
    st.stop()

feature_cols = [c for c in df.columns if c != TARGET]

# --------------------------------------------------------------------------
# Sidebar, split and model settings
# --------------------------------------------------------------------------
st.sidebar.markdown("### 2. Train/test split")
test_size, stratify_col, random_state = sidebar_split_settings(
    feature_cols, config.DEFAULT_STRATIFY_COL, config.DEFAULT_TEST_SIZE, config.DEFAULT_RANDOM_STATE
)

st.sidebar.markdown("### 3. Random Forest settings")
n_estimators, criterion, max_depth = sidebar_rf_settings(
    config.DEFAULT_RF_N_ESTIMATORS, config.DEFAULT_RF_CRITERION, config.DEFAULT_RF_MAX_DEPTH
)

train_clicked = st.sidebar.button("Train / Retrain models", type="primary", use_container_width=True)

# --------------------------------------------------------------------------
st.title(" Real Estate Price Prediction: Interactive ML Dashboard")
st.caption(
    "Reproduces the workflow from `Real_Estate.ipynb`: EDA, Linear Regression, Random Forest, "
    "evaluation, prediction, pickle save/load."
)

tab_overview, tab_eda, tab_train, tab_predict, tab_model = st.tabs(
    ["Data Overview", "EDA", "Model Training & Evaluation", "Predict a Price", "Save / Load Model"]
)

# ==========================================================================
with tab_overview:
    st.subheader("Dataset preview")
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Head**")
        st.dataframe(df.head(), use_container_width=True)
    with c2:
        st.write("**Tail**")
        st.dataframe(df.tail(), use_container_width=True)

    st.write(f"**Shape:** {df.shape[0]} rows by {df.shape[1]} columns")

    st.subheader("Column info")
    info_df = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "unique": df.nunique(),
    })
    st.dataframe(info_df, use_container_width=True)

    st.subheader("Summary statistics")
    st.dataframe(df.describe().T, use_container_width=True)

# ==========================================================================
with tab_eda:
    st.subheader("Correlation with target")
    corr = correlation_heatmap(df)

    st.subheader(f"Feature correlation with `{TARGET}`")
    target_correlation_bar(corr, TARGET)

    st.subheader("Distribution explorer")
    numeric_cols = [c for c in df.columns if df[c].dtype != "object"]
    col_choice = st.selectbox("Choose a column", numeric_cols, index=numeric_cols.index(TARGET))
    distribution_chart(df[col_choice])

    st.subheader(f"{TARGET} vs. another feature")
    other_col = st.selectbox("Compare price against", [c for c in numeric_cols if c != TARGET])
    hue_col = config.DEFAULT_STRATIFY_COL if config.DEFAULT_STRATIFY_COL in df.columns else None
    scatter_vs_target(df, other_col, TARGET, hue_col)

# ==========================================================================
with tab_train:
    st.subheader("Train models")
    st.markdown(
        "Mirrors the notebook: split data, fit **Linear Regression**, fit **Random Forest**, "
        "compare Mean Absolute Error (target: MAE under $70,000)."
    )

    if train_clicked:
        x_train, x_test, y_train, y_test = split_data(df, test_size, random_state, stratify_col)

        lr = train_linear_regression(x_train, y_train)
        lr_train_pred = lr.predict(x_train)
        lr_test_pred = lr.predict(x_test)

        rf = train_random_forest(x_train, y_train, n_estimators, criterion, max_depth, random_state)
        rf_train_pred = rf.predict(x_train)
        rf_test_pred = rf.predict(x_test)

        st.session_state.x_train, st.session_state.x_test = x_train, x_test
        st.session_state.y_train, st.session_state.y_test = y_train, y_test
        st.session_state.lr_model, st.session_state.rf_model = lr, rf
        st.session_state.lr_metrics = {
            "train": compute_metrics(y_train, lr_train_pred),
            "test": compute_metrics(y_test, lr_test_pred),
        }
        st.session_state.rf_metrics = {
            "train": compute_metrics(y_train, rf_train_pred),
            "test": compute_metrics(y_test, rf_test_pred),
        }
        st.session_state.trained = True
        st.success("Models trained successfully.")

    if not st.session_state.trained:
        st.info("Configure settings in the sidebar and click **Train / Retrain models**.")
    else:
        st.markdown(f"Train size: **{st.session_state.x_train.shape[0]}** rows. "
                     f"Test size: **{st.session_state.x_test.shape[0]}** rows.")

        col_lr, col_rf = st.columns(2)

        with col_lr:
            st.markdown("### Linear Regression")
            m = st.session_state.lr_metrics
            c1, c2, c3 = st.columns(3)
            c1.metric("Test MAE", f"${m['test']['MAE']:,.0f}")
            c2.metric("Test RMSE", f"${m['test']['RMSE']:,.0f}")
            c3.metric("Test R2", f"{m['test']['R2']:.3f}")

            st.markdown("**Coefficients**")
            coefficients_bar(st.session_state.lr_model.coef_, st.session_state.x_train.columns)
            st.caption(f"Intercept: {st.session_state.lr_model.intercept_:,.2f}")

        with col_rf:
            st.markdown("### Random Forest")
            m = st.session_state.rf_metrics
            c1, c2, c3 = st.columns(3)
            c1.metric("Test MAE", f"${m['test']['MAE']:,.0f}")
            c2.metric("Test RMSE", f"${m['test']['RMSE']:,.0f}")
            c3.metric("Test R2", f"{m['test']['R2']:.3f}")

            st.markdown("**Feature importance**")
            feature_importance_bar(st.session_state.rf_model.feature_importances_, st.session_state.x_train.columns)

        st.markdown("---")
        st.subheader("Model comparison")
        comp_df = pd.DataFrame({
            "Linear Regression (test)": st.session_state.lr_metrics["test"],
            "Random Forest (test)": st.session_state.rf_metrics["test"],
        }).T
        st.dataframe(comp_df.style.format("{:,.2f}"), use_container_width=True)

        best_name = best_model_by_mae({
            "Linear Regression": st.session_state.lr_metrics["test"],
            "Random Forest": st.session_state.rf_metrics["test"],
        })
        st.success(f"Best model on test MAE: **{best_name}**")

        st.markdown("**Predicted vs. Actual (test set), Random Forest**")
        rf_test_pred_plot = st.session_state.rf_model.predict(st.session_state.x_test)
        target_range = [df[TARGET].min(), df[TARGET].max()]
        predicted_vs_actual(st.session_state.y_test, rf_test_pred_plot, target_range)

# ==========================================================================
with tab_predict:
    st.subheader("Predict the price of a property")

    if not st.session_state.trained:
        st.info("Train the models in the **Model Training & Evaluation** tab first.")
    else:
        model_choice = st.radio("Model to use", ["Random Forest", "Linear Regression"], horizontal=True)
        model = st.session_state.rf_model if model_choice == "Random Forest" else st.session_state.lr_model
        bundle = make_bundle(model, list(st.session_state.x_train.columns))

        st.markdown("Enter property details:")
        values = property_form(df, feature_cols, key_prefix="predict")

        if st.button("Predict price", type="primary"):
            price = predict_price(bundle, values)
            st.metric(f"Predicted price ({model_choice})", f"${price:,.0f}")

# ==========================================================================
with tab_model:
    st.subheader("Save trained model to disk (pickle)")
    if not st.session_state.trained:
        st.info("Train the models first in the **Model Training & Evaluation** tab.")
    else:
        save_choice = st.radio("Which model to export?", ["Random Forest", "Linear Regression"], horizontal=True, key="save_choice")
        model_to_save = st.session_state.rf_model if save_choice == "Random Forest" else st.session_state.lr_model
        bundle = make_bundle(model_to_save, list(st.session_state.x_train.columns))
        buffer = serialize_bundle(bundle)

        st.download_button(
            label=f"Download {save_choice} as {config.MODEL_FILENAME}",
            data=buffer, file_name=config.MODEL_FILENAME, mime="application/octet-stream",
        )
        st.caption(
            "Equivalent to the notebook's `pickle.dump(model, open('RE_Model','wb'))`, this button "
            "serializes the model the same way, bundled with its feature column order."
        )

    st.markdown("---")
    st.subheader("Load a previously saved model bundle and predict")
    uploaded_model = st.file_uploader("Upload a pickled model bundle (.pkl)", type=["pkl", "pickle"], key="model_uploader")

    if uploaded_model is not None:
        loaded_bundle = load_bundle_from_bytes(uploaded_model.getvalue())
        st.success("Model loaded. Enter feature values to test a prediction.")

        load_values = property_form(df, loaded_bundle["feature_columns"], key_prefix="load")
        if st.button("Predict with loaded model"):
            price = predict_price(loaded_bundle, load_values)
            st.metric("Predicted price (loaded model)", f"${price:,.0f}")

st.sidebar.markdown("---")
st.sidebar.caption("Built from Real_Estate.ipynb. Modular architecture. scikit-learn.")
