"""Phase 2: train XGBoost and evaluate it exactly like the baselines.

Run from the project root:
  python src/train_xgb.py                  # behaviour: the HEADLINE model (served by the API)
  python src/train_xgb.py behaviour_post   # + post-payment balances: leakage test
  python src/train_xgb.py safe             # + sender-balance features: "PaySim ceiling"
  python src/train_xgb.py behaviour_no_hour  # headline minus hour_of_day: clock sensitivity
"""
import sys

import pandas as pd
from xgboost import XGBClassifier

from data_io import PROJECT_ROOT
from evaluate import REPORTS_DIR, evaluate, load_splits, print_tables
from features import BEHAVIOUR_FEATURES, SAFE_FEATURES, SUSPECT_FEATURES, TARGET

FEATURE_SETS = {
    "behaviour": BEHAVIOUR_FEATURES,                          # headline
    "behaviour_post": BEHAVIOUR_FEATURES + SUSPECT_FEATURES,  # leakage test
    "safe": SAFE_FEATURES,                                    # PaySim ceiling
    # Sensitivity: PaySim's legit traffic nearly stops at hours 2-6 while fraud is spread
    # evenly over the clock, so hour_of_day is partly a simulator pattern. This row shows
    # how much of the headline depends on it.
    "behaviour_no_hour": [f for f in BEHAVIOUR_FEATURES if f != "hour_of_day"],
}
MODELS_DIR = PROJECT_ROOT / "models"


def train(fit: pd.DataFrame, val: pd.DataFrame, features: list[str]) -> XGBClassifier:
    # Imbalance: weight each fraud by (#legit / #fraud) so both classes carry equal
    # total weight in the loss. Side effect: predicted probabilities come out far too
    # high, so they are NOT real fraud probabilities until calibrated (step 2.4).
    n_pos = int(fit[TARGET].sum())
    scale_pos_weight = (len(fit) - n_pos) / n_pos

    model = XGBClassifier(
        n_estimators=2000,          # upper limit; early stopping picks the real number
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,              # each tree sees a random 80% of rows...
        colsample_bytree=0.8,       # ...and 80% of features, which reduces overfitting
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",        # watch PR-AUC on validation while training
        early_stopping_rounds=100,  # stop once validation PR-AUC hasn't improved for 100 trees
        tree_method="hist",
        n_jobs=-1,
        random_state=0,
    )
    model.fit(fit[features], fit[TARGET], eval_set=[(val[features], val[TARGET])], verbose=False)
    print(f"scale_pos_weight = {scale_pos_weight:.1f}")
    print(f"best iteration = {model.best_iteration} trees, validation PR-AUC = {model.best_score:.4f}")
    return model


def main() -> None:
    set_name = sys.argv[1] if len(sys.argv) > 1 else "behaviour"
    features = FEATURE_SETS[set_name]
    model_name = f"xgboost ({set_name})"
    print(f"training {model_name} on {len(features)} features: {features}")

    splits = load_splits()
    model = train(splits["fit"], splits["val"], features)

    MODELS_DIR.mkdir(exist_ok=True)
    model.save_model(MODELS_DIR / f"xgb_{set_name}.json")

    val_scores = model.predict_proba(splits["val"][features])[:, 1]
    test_scores = model.predict_proba(splits["test"][features])[:, 1]
    ranking, budgets = evaluate(model_name, val_scores, test_scores, splits["test"])

    # Put the baselines alongside for direct comparison.
    base_r = pd.read_csv(REPORTS_DIR / "baselines_ranking.csv")
    base_b = pd.read_csv(REPORTS_DIR / "baselines_budgets.csv")
    keep = base_r["model"].isin(["random", "logistic regression"])
    ranking_df = pd.concat([base_r[keep], pd.DataFrame([ranking])], ignore_index=True)
    budgets_df = pd.concat(
        [base_b[base_b["model"] == "logistic regression"], pd.DataFrame(budgets)], ignore_index=True
    )
    print_tables(ranking_df, budgets_df, "TEST")

    importance = pd.Series(model.get_booster().get_score(importance_type="gain"))
    print("\nfeature importance (share of total gain):")
    print((importance / importance.sum()).sort_values(ascending=False).round(3).to_string())

    pd.DataFrame([ranking]).to_csv(REPORTS_DIR / f"xgb_{set_name}_ranking.csv", index=False)
    pd.DataFrame(budgets).to_csv(REPORTS_DIR / f"xgb_{set_name}_budgets.csv", index=False)
    print(f"\nsaved: models/xgb_{set_name}.json, reports/xgb_{set_name}_*.csv")


if __name__ == "__main__":
    main()
