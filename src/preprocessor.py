"""
Pure pandas logic for describing feature columns and building a single row
input for prediction. No Streamlit imports here so this module can be
unit tested with pytest in isolation.

The prediction form needs to know, for every feature column, what kind
of widget makes sense:

  binary      values are only 0 and 1              -> a two option selector
  integer     every value is a whole number         -> an integer number input
  continuous  values include a fractional part      -> a float number input

Getting this right matters. A column like year_sold or beds is always a
whole number in this dataset, so a plain float number input with the
default 0.01 step ends up defaulting to values like 2007.02 or 2.94,
which looks broken to anyone using the form. Detecting the true column
type up front lets the form render an integer widget with a step of 1
instead.
"""

import pandas as pd

FeatureKind = str  # one of "binary", "integer", "continuous"


def classify_feature(series: pd.Series) -> FeatureKind:
    """Classify a single feature column as binary, integer, or continuous."""
    values = series.dropna()
    unique_values = set(values.unique().tolist())

    if unique_values.issubset({0, 1}):
        return "binary"

    # a column is "integer" if every value is a whole number, even if the
    # underlying dtype happens to be float (for example after a merge)
    if (values % 1 == 0).all():
        return "integer"

    return "continuous"


def classify_features(df: pd.DataFrame, feature_cols: list) -> dict:
    """Return {column_name: kind} for every feature column."""
    return {col: classify_feature(df[col]) for col in feature_cols}


def default_value_for(series: pd.Series, kind: FeatureKind):
    """A sensible default value for a widget, matching the column kind."""
    median = series.median()
    if kind in ("binary", "integer"):
        return int(round(median))
    return float(median)


def build_single_row_input(values: dict, feature_cols: list) -> pd.DataFrame:
    """Assemble a one row DataFrame from a dict of feature values, in the
    exact column order the trained model expects."""
    return pd.DataFrame([values])[feature_cols]
