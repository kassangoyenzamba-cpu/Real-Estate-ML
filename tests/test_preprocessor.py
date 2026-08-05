"""
Unit tests for src/preprocessor.py, pure functions, no Streamlit needed.
Run with:  pytest tests/
"""

import sys
import os
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessor import classify_feature, classify_features, default_value_for, build_single_row_input


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "year_sold": [2013, 2006, 2012, 2005, 2002],
        "beds": [1, 2, 3, 4, 3],
        "sqft": [584, 612, 615, 1200, 900],
        "basement": [0, 1, 0, 1, 0],
        "property_type_Condo": [1, 1, 0, 0, 1],
        "price": [295850, 216500, 279900, 379900, 340000],
    })


def test_classify_feature_detects_binary_column(sample_df):
    assert classify_feature(sample_df["basement"]) == "binary"
    assert classify_feature(sample_df["property_type_Condo"]) == "binary"


def test_classify_feature_detects_integer_column(sample_df):
    assert classify_feature(sample_df["year_sold"]) == "integer"
    assert classify_feature(sample_df["beds"]) == "integer"
    assert classify_feature(sample_df["sqft"]) == "integer"


def test_classify_feature_detects_continuous_column():
    continuous_series = pd.Series([1.5, 2.75, 3.1, 4.0])
    assert classify_feature(continuous_series) == "continuous"


def test_classify_feature_treats_whole_number_floats_as_integer():
    """A float dtype column made only of whole numbers, for example after
    a merge or an intermediate calculation, should still be classified
    as integer, not continuous. This is the case that caused the price
    prediction form to show year_sold as 2007.02 instead of 2007."""
    whole_number_floats = pd.Series([2005.0, 2006.0, 2007.0, 2008.0])
    assert classify_feature(whole_number_floats) == "integer"


def test_classify_features_returns_a_kind_per_column(sample_df):
    feature_cols = ["year_sold", "beds", "sqft", "basement", "property_type_Condo"]
    kinds = classify_features(sample_df, feature_cols)
    assert kinds == {
        "year_sold": "integer",
        "beds": "integer",
        "sqft": "integer",
        "basement": "binary",
        "property_type_Condo": "binary",
    }


def test_default_value_for_integer_column_is_a_whole_number(sample_df):
    default = default_value_for(sample_df["year_sold"], "integer")
    assert isinstance(default, int)
    assert default == int(sample_df["year_sold"].median())


def test_default_value_for_binary_column_is_zero_or_one(sample_df):
    default = default_value_for(sample_df["basement"], "binary")
    assert default in (0, 1)


def test_default_value_for_continuous_column_is_a_float():
    continuous_series = pd.Series([1.5, 2.75, 3.1, 4.0])
    default = default_value_for(continuous_series, "continuous")
    assert isinstance(default, float)


def test_build_single_row_input_orders_columns_correctly():
    values = {"sqft": 900, "beds": 3, "year_sold": 2010}
    feature_cols = ["year_sold", "beds", "sqft"]
    result = build_single_row_input(values, feature_cols)
    assert list(result.columns) == feature_cols
    assert result.iloc[0]["year_sold"] == 2010
    assert result.iloc[0]["beds"] == 3
    assert result.iloc[0]["sqft"] == 900
