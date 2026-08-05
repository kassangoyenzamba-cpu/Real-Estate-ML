"""
Reusable chart rendering functions. Each takes data in and calls st.pyplot.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st


def correlation_heatmap(df: pd.DataFrame):
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, cbar_kws={"shrink": 0.7})
    st.pyplot(fig)
    return corr


def target_correlation_bar(corr: pd.DataFrame, target: str):
    target_corr = corr[target].drop(target).sort_values(key=abs, ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    target_corr.plot(kind="barh", ax=ax, color=np.where(target_corr > 0, "#2a9d8f", "#e76f51"))
    ax.set_xlabel(f"Correlation with {target}")
    ax.invert_yaxis()
    st.pyplot(fig)


def distribution_chart(series: pd.Series):
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(series, kde=True, ax=ax, color="#264653")
    st.pyplot(fig)


def scatter_vs_target(df: pd.DataFrame, x: str, target: str, hue_col: str = None):
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(data=df, x=x, y=target, hue=hue_col, alpha=0.6, ax=ax, palette="viridis")
    st.pyplot(fig)


def coefficients_bar(coefficients, index):
    coef = pd.Series(coefficients, index=index).sort_values(key=abs, ascending=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    coef.plot(kind="barh", ax=ax, color="#457b9d")
    ax.invert_yaxis()
    st.pyplot(fig)


def feature_importance_bar(importances, index):
    imp = pd.Series(importances, index=index).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    imp.plot(kind="barh", ax=ax, color="#2a9d8f")
    ax.invert_yaxis()
    st.pyplot(fig)


def predicted_vs_actual(y_true, y_pred, target_range):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.5, color="#e76f51")
    ax.plot(target_range, target_range, "k--", linewidth=1)
    ax.set_xlabel(f"Actual")
    ax.set_ylabel(f"Predicted")
    st.pyplot(fig)
