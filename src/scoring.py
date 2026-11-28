"""Load the headline model and its calibrator once; turn features into fraud probabilities.

Shared by the Phase 4 decision scripts and, later, the FastAPI /score endpoint,
so training-time evaluation and serving use exactly the same scoring code.
"""
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from xgboost import XGBClassifier

from features import BEHAVIOUR_FEATURES
from train_xgb import MODELS_DIR

MODEL_PATH = MODELS_DIR / "xgb_behaviour.json"
CALIBRATOR_PATH = MODELS_DIR / "calibrator_behaviour.json"
EPS = 1e-6  # must match calibrate.py


@dataclass
class Scorer:
    model: XGBClassifier
    a: float
    b: float
    features: tuple[str, ...] = tuple(BEHAVIOUR_FEATURES)

    @classmethod
    def load(cls) -> "Scorer":
        model = XGBClassifier()
        model.load_model(MODEL_PATH)
        cal = json.loads(CALIBRATOR_PATH.read_text())
        return cls(model=model, a=cal["a"], b=cal["b"])

    def raw(self, f: pd.DataFrame) -> np.ndarray:
        """Uncalibrated model output: good for ranking, NOT a probability."""
        return self.model.predict_proba(f[list(self.features)])[:, 1]

    def probability(self, f: pd.DataFrame) -> np.ndarray:
        """Calibrated P(fraud) (Platt scaling fitted on validation)."""
        raw = np.clip(self.raw(f), EPS, 1 - EPS)
        return expit(self.a * logit(raw) + self.b)
