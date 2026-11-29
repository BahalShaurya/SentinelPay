"""Shared test setup.

Tests are split by what they need:
  - most tests need nothing but the code (run everywhere, including CI)
  - `needs_model` tests need the serving artifacts in models/
  - `needs_data` tests also need the PaySim parquet in data/
Missing files make those tests SKIP (with a reason), never fail silently.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

SERVING_ARTIFACTS = ["xgb_behaviour.json", "calibrator_behaviour.json", "policy.json", "rules_thresholds.json"]
HAS_MODEL = all((ROOT / "models" / f).exists() for f in SERVING_ARTIFACTS)
HAS_DATA = (ROOT / "data" / "paysim_transfer_cashout.parquet").exists()

needs_model = pytest.mark.skipif(not HAS_MODEL, reason="serving artifacts not in models/")
needs_data = pytest.mark.skipif(not (HAS_MODEL and HAS_DATA), reason="PaySim parquet not in data/")


def raw_rows(rows: list[dict]) -> pd.DataFrame:
    """Build raw pre-payment transactions with sensible defaults."""
    base = {"step": 10, "type": "TRANSFER", "amount": 1000.0, "oldbalanceOrg": 5000.0, "oldbalanceDest": 100.0}
    return pd.DataFrame([{**base, **r} for r in rows])
