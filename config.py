"""
Global configuration: column names, defaults, file paths.
No Streamlit code here so it can be imported by any module or test.
"""

TARGET = "price"
DEFAULT_STRATIFY_COL = "property_type_Condo"

DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 42

DEFAULT_RF_N_ESTIMATORS = 200
DEFAULT_RF_CRITERION = "squared_error"
DEFAULT_RF_MAX_DEPTH = 0

CSV_PATH = "final.csv"
MODEL_DIR = "models"
MODEL_FILENAME = "RE_Model.pkl"
