# src/config.py
from pathlib import Path
import numpy as np

ROOT          = Path(__file__).resolve().parents[1]
DATA_RAW      = ROOT / "data" / "raw"
MODELS_DIR    = ROOT / "models"
ARTIFACTS_DIR = ROOT / "models" / "artifacts"

RAW_CSV = DATA_RAW / "application_train.csv"
TARGET  = "TARGET"

# Preprocessing
TEST_SIZE      = 0.20
RANDOM_SEED    = 42
MISSING_THRESH = 0.45

# WoE / IV
IV_THRESHOLD   = 0.02
MAX_BINS       = 10
MIN_BIN_EVENTS = 5

# Logistic Regression
LR_C        = 1.0
LR_MAX_ITER = 2000

# PDO Credit Score Scaling (300-850)
PDO        = 20
BASE_SCORE = 650
BASE_ODDS  = 10
SCORE_MIN  = 300
SCORE_MAX  = 850

# LightGBM Challenger
LGB_PARAMS = dict(
    n_estimators     = 500,
    max_depth        = 5,
    learning_rate    = 0.05,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    min_child_samples= 50,
    class_weight     = "balanced",
    random_state     = RANDOM_SEED,
    n_jobs           = -1,
    verbose          = -1,
)

# Artifact paths
SCORECARD_PATH = MODELS_DIR / "scorecard.joblib"
LGB_PATH       = MODELS_DIR / "lgb_challenger.joblib"
PIPELINE_PATH  = MODELS_DIR / "woe_pipeline.joblib"
METRICS_PATH   = ARTIFACTS_DIR / "metrics.json"
IV_TABLE_PATH  = ARTIFACTS_DIR / "iv_table.csv"
SHAP_PLOT_PATH = ARTIFACTS_DIR / "shap_summary.png"

# Score functions defined HERE (not in train.py) so joblib can always find them
def proba_to_score(proba_default: np.ndarray) -> np.ndarray:
    p      = np.clip(proba_default, 1e-6, 1 - 1e-6)
    lodds  = np.log(p / (1 - p))
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    raw    = offset - factor * lodds
    return np.clip(raw, SCORE_MIN, SCORE_MAX)

def risk_band(score: float) -> str:
    if score >= 750: return "Very Low Risk"
    if score >= 680: return "Low Risk"
    if score >= 620: return "Medium Risk"
    if score >= 560: return "High Risk"
    return "Very High Risk"