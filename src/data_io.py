"""Shared paths and loaders for the PaySim data."""
from pathlib import Path

import pandas as pd

# Anchor paths to the project root (parent of src/), so scripts work from any folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV = DATA_DIR / "paysim.csv"
FILTERED_PARQUET = DATA_DIR / "paysim_transfer_cashout.parquet"

# Fraud only occurs in these two types (verified in check_data.py).
MODEL_TYPES = ["TRANSFER", "CASH_OUT"]

# Smaller dtypes keep 6M+ rows manageable in memory.
DTYPES = {
    "step": "int16",
    "type": "category",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


def load_raw() -> pd.DataFrame:
    """Read the full raw CSV with explicit dtypes."""
    return pd.read_csv(RAW_CSV, dtype=DTYPES)


def load_filtered() -> pd.DataFrame:
    """Read the saved TRANSFER + CASH_OUT subset (run prepare_data.py first)."""
    return pd.read_parquet(FILTERED_PARQUET)
