"""
Inference and model persistence for the price prediction models.
"""

import io
import pickle

import pandas as pd
import streamlit as st

from src.preprocessor import build_single_row_input


def make_bundle(model, feature_columns: list) -> dict:
    return {"model": model, "feature_columns": feature_columns}


def serialize_bundle(bundle: dict) -> io.BytesIO:
    buffer = io.BytesIO()
    pickle.dump(bundle, buffer)
    buffer.seek(0)
    return buffer


@st.cache_resource(show_spinner=False)
def load_bundle_from_bytes(file_bytes: bytes) -> dict:
    """Deserialize an uploaded .pkl exactly once per unique file content."""
    return pickle.loads(file_bytes)


def predict_price(bundle: dict, values: dict) -> float:
    input_df = build_single_row_input(values, bundle["feature_columns"])
    return float(bundle["model"].predict(input_df)[0])
