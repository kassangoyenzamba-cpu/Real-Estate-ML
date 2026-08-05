# Real Estate Price Prediction Dashboard, Modular Edition

# 🚀 Live Application

Click the link below to open the interactive dashboard in a new tab:

<a href="https://jj5rcnicp2wkdrfdslhypd.streamlit.app/" target="_blank">👉 Open Real Estate ML Dashboard</a>


Same functionality as the single file version, restructured into the
`src/` / `components/` / `tests/` architecture used for the other
dashboards in this project: model logic separated from UI, cacheable
model loading, and a pytest suite for feature classification and training.

## Folder structure

```
real_estate_app/
├── app.py                    # entry point, layout, tabs, sidebar only
├── config.py                 # column names, defaults, file paths
├── requirements.txt
│
├── src/                      # pure Python, no Streamlit imports, unit testable
│   ├── data_loader.py           # load_csv() with @st.cache_data
│   ├── preprocessor.py          # classify_feature(s), default_value_for(), build_single_row_input()
│   ├── trainer.py               # split_data(), train_linear_regression(), train_random_forest()
│   ├── evaluator.py             # compute_metrics(), best_model_by_mae()
│   └── predictor.py             # bundle save and load, predict_price()
│
├── components/                 # Streamlit dependent, reusable UI pieces
│   ├── inputs.py                  # sidebar controls, the property input form
│   └── charts.py                   # correlation heatmap, coefficients, feature importance, etc.
│
├── tests/
│   ├── test_preprocessor.py        # 9 tests, feature classification and input assembly
│   └── test_trainer.py              # 9 tests, split, training, metrics, model comparison
│
└── final.csv
```

`app.py` never contains model logic, it only wires `src/` functions to
`components/` widgets and lays out tabs. `src/` never imports
`streamlit` (except for the two caching decorators), so every core
function can be tested with plain pytest and reused outside the
dashboard, for example in a batch scoring script.

## Setup

1. Put the whole `real_estate_app/` folder in VS Code, it already
   includes `final.csv`.
2. Optionally create and activate a virtual environment.
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Run the app:
   ```
   streamlit run app.py
   ```
5. Run the tests:
   ```
   pytest tests/ -v
   ```
   All 18 tests should pass.

## What it does (same as the notebook and single file version)
- **Data Overview**: head and tail preview, shape, dtypes, missing values, summary statistics
- **EDA**: correlation heatmap, feature correlation with price, distribution explorer, price
  versus another feature scatter plot
- **Model Training & Evaluation**: adjustable train/test split with an optional stratify column,
  Linear Regression and a tunable Random Forest (`n_estimators`, `criterion`, `max_depth`), MAE,
  RMSE and R2 on the test set, coefficients, feature importance, predicted versus actual plot,
  and a side by side model comparison
- **Predict a Price**: a form covering every feature, returns a live prediction from either
  trained model
- **Save / Load Model**: `.pkl` bundle (model plus feature column order); reloading uses
  `@st.cache_resource` so an uploaded model is deserialized once, not on every rerun

## On the prediction form widgets

Every column in `final.csv` is a whole number, years, counts, square
footage, dollar amounts, and the 0 or 1 flag columns. `src/preprocessor.py`
classifies each feature as binary, integer, or continuous by inspecting
the actual values rather than assuming a type from the pandas dtype, and
`components/inputs.py` renders the matching widget: a two option selector
for binary columns, an integer stepper for whole number columns, and a
float input only for columns that genuinely contain fractional values.
This is what keeps a field like `year_sold` or `beds` showing a clean
whole number in the form instead of an oddly precise decimal.

`tests/test_preprocessor.py` includes a dedicated test for a float dtype
column made entirely of whole numbers, confirming it is still classified
as integer rather than continuous, since that mismatch between dtype and
actual content is exactly the kind of thing that is easy to miss by eye.

## Developer notes

- Install dependencies and run tests locally:

```
pip install -r requirements.txt
pytest tests/ -v
```

- The test suite contains 18 unit tests covering preprocessing and training utilities.
