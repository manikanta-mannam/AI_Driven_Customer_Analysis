from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

DEFAULT_DATA_PATH = DATA_DIR / "customer_transactions.csv"
KAGGLE_RAW_PATH = DATA_DIR / "online_retail_raw.csv"
KAGGLE_NORMALIZED_PATH = DATA_DIR / "online_retail_normalized.csv"
AB_TEST_PATH = DATA_DIR / "ab_test_results.csv"

SEGMENTATION_MODEL_PATH = MODELS_DIR / "segmentation_model.joblib"
PREDICTION_MODEL_PATH = MODELS_DIR / "purchase_prediction_model.joblib"
CHURN_MODEL_PATH = MODELS_DIR / "churn_model.joblib"

RFM_SEGMENT_LABELS = {
    0: "At Risk",
    1: "Loyal",
    2: "Champions",
    3: "New Customers",
    4: "Hibernating",
}
