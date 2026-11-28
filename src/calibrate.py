"""Phase 2: calibrate the headline model so its scores mean real probabilities.

Run from the project root:  python src/calibrate.py   (after train_xgb.py)

Why: scale_pos_weight (~526) makes XGBoost's raw outputs far too high, so a raw
0.98 is nowhere near a 98% chance of fraud. Phase 4's cost-based decisions need
real probabilities (expected loss = P(fraud) x amount).

Method: Platt scaling, fitted on VALIDATION only. A 2-parameter logistic
regression on the logit of the raw score. It is strictly increasing, so the
ranking (and PR-AUC) is unchanged; only the numbers attached to each rank move.
"""
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from xgboost import XGBClassifier

from evaluate import REPORTS_DIR, load_splits
from features import TARGET
from train_xgb import FEATURE_SETS, MODELS_DIR

SET_NAME = "behaviour"
CALIBRATOR_PATH = MODELS_DIR / f"calibrator_{SET_NAME}.json"
EPS = 1e-6
BINS = [0, 0.001, 0.01, 0.1, 0.5, 1.0]


def raw_logit(scores: np.ndarray) -> np.ndarray:
    return logit(np.clip(scores, EPS, 1 - EPS))


def apply_calibration(raw_scores: np.ndarray, a: float, b: float) -> np.ndarray:
    return expit(a * raw_logit(raw_scores) + b)


def reliability(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """Group by predicted probability; compare predicted vs actual fraud rate."""
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.cut(df["p"], BINS, include_lowest=True)
    out = df.groupby("bin", observed=True).agg(
        rows=("y", "size"), mean_predicted=("p", "mean"), actual_rate=("y", "mean")
    )
    out["expected_frauds"] = out["rows"] * out["mean_predicted"]
    out["actual_frauds"] = df.groupby("bin", observed=True)["y"].sum()
    return out


def main() -> None:
    features = FEATURE_SETS[SET_NAME]
    splits = load_splits()
    model = XGBClassifier()
    model.load_model(MODELS_DIR / f"xgb_{SET_NAME}.json")

    raw = {n: model.predict_proba(splits[n][features])[:, 1] for n in ("val", "test")}
    y = {n: splits[n][TARGET].to_numpy() for n in ("val", "test")}

    platt = LogisticRegression(C=1e6)  # C large = essentially no regularisation
    platt.fit(raw_logit(raw["val"]).reshape(-1, 1), y["val"])
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    CALIBRATOR_PATH.write_text(json.dumps({"method": "platt", "a": a, "b": b}, indent=2))
    print(f"Platt fitted on validation: p = sigmoid({a:.3f} * logit(raw) + {b:.3f})")

    cal_test = apply_calibration(raw["test"], a, b)
    summary = pd.DataFrame(
        {
            "raw": [brier_score_loss(y["test"], raw["test"]), log_loss(y["test"], raw["test"]),
                    raw["test"].sum()],
            "calibrated": [brier_score_loss(y["test"], cal_test), log_loss(y["test"], cal_test),
                           cal_test.sum()],
        },
        index=["Brier score (lower = better)", "log loss (lower = better)", "predicted fraud count"],
    )
    print(f"\n=== TEST: raw vs calibrated (actual frauds = {int(y['test'].sum())}) ===")
    print(summary.to_string(float_format="{:.5f}".format))

    pd.set_option("display.width", 140)
    for label, p in [("RAW", raw["test"]), ("CALIBRATED", cal_test)]:
        print(f"\n=== TEST reliability, {label} scores ===")
        print(reliability(y["test"], p).to_string(float_format="{:.4f}".format))

    reliability(y["test"], cal_test).to_csv(REPORTS_DIR / f"calibration_{SET_NAME}_test.csv")
    print(f"\nsaved: {CALIBRATOR_PATH.relative_to(MODELS_DIR.parent)}, reports/calibration_{SET_NAME}_test.csv")


if __name__ == "__main__":
    main()
