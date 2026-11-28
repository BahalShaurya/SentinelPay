"""Phase 2, step 1: baselines every real model must beat.

Run from the project root:  python src/baselines.py

Inside the training period we hold out the last two days as VALIDATION:
  fit  = days 1-12  (steps 1-288)   models learn here
  val  = days 13-14 (steps 289-336) alert thresholds are chosen here
  test = days 15-17                 touched only to report results
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_io import DATA_DIR, PROJECT_ROOT
from features import SAFE_FEATURES, TARGET
from metrics import budget_report, pr_auc, pr_auc_ci, precision_at_k, threshold_for_budget

FIT_LAST_STEP = 288
BUDGETS = [1, 5, 10]  # alerts per 1,000 transactions
TOP_K = [100, 500]
REPORTS_DIR = PROJECT_ROOT / "reports"


def score_all(fit: pd.DataFrame, parts: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]:
    """Return {model_name: {split_name: scores}}."""
    rng = np.random.default_rng(0)
    out: dict[str, dict[str, np.ndarray]] = {}

    # 1) Random guessing: the floor. Its PR-AUC should be about the base rate.
    out["random"] = {name: rng.random(len(p)) for name, p in parts.items()}

    # 2) PaySim's built-in flag (yes/no, so only one possible threshold).
    out["isFlaggedFraud"] = {name: p["isFlaggedFraud"].to_numpy(float) for name, p in parts.items()}

    # 3) The single best hand rule found in explore_flags.py.
    out["rule: transfer to empty dest"] = {
        name: (p["is_transfer"] & p["dest_empty_before"]).to_numpy(float) for name, p in parts.items()
    }

    # 4) Logistic regression on the safe features. class_weight="balanced" makes
    #    each fraud count as much as ~550 legit rows, so the rare class is not ignored.
    logreg = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    logreg.fit(fit[SAFE_FEATURES], fit[TARGET])
    out["logistic regression"] = {
        name: logreg.predict_proba(p[SAFE_FEATURES])[:, 1] for name, p in parts.items()
    }
    return out


def main() -> None:
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    test = pd.read_parquet(DATA_DIR / "test.parquet")
    fit = train[train["step"] <= FIT_LAST_STEP]
    val = train[train["step"] > FIT_LAST_STEP]
    parts = {"val": val, "test": test}

    y_test = test[TARGET].to_numpy()
    print(f"fit:  {len(fit):,} rows, {int(fit[TARGET].sum()):,} frauds")
    print(f"val:  {len(val):,} rows, {int(val[TARGET].sum()):,} frauds")
    print(f"test: {len(test):,} rows, {int(y_test.sum()):,} frauds "
          f"(base rate {y_test.mean():.4%})")
    for b in BUDGETS:
        best = min(1.0, b * len(test) / 1000 / y_test.sum())
        print(f"  at {b}/1,000 alerts, even a perfect model could catch at most {best:.1%} of test fraud")

    scores = score_all(fit, parts)

    ranking_rows, budget_rows = [], []
    for model, s in scores.items():
        lo, hi = pr_auc_ci(y_test, s["test"])
        row = {"model": model, "PR-AUC": pr_auc(y_test, s["test"]), "CI low": lo, "CI high": hi}
        is_binary = np.unique(s["val"]).size <= 2
        for k in TOP_K:
            # For yes/no rules the "top k" is mostly arbitrary ties, so P@k means nothing.
            row[f"P@{k}"] = float("nan") if is_binary else precision_at_k(y_test, s["test"], k)
        ranking_rows.append(row)

        if np.unique(s["val"]).size <= 2:
            # Yes/no rules have no adjustable threshold: report them where they fire.
            rep = budget_report(y_test, s["test"], test["amount"], threshold=1.0)
            budget_rows.append({"model": model, "budget /1k": "fixed", **rep})
            continue
        for b in BUDGETS:
            thr = threshold_for_budget(s["val"], b)  # chosen on validation only
            rep = budget_report(y_test, s["test"], test["amount"], thr)
            budget_rows.append({"model": model, "budget /1k": b, **rep})

    ranking = pd.DataFrame(ranking_rows)
    budgets = pd.DataFrame(budget_rows)

    pd.set_option("display.width", 140)
    print("\n=== TEST ranking metrics ===")
    print(ranking.to_string(index=False, float_format="{:.4f}".format))
    print("\n=== TEST at alert budgets (thresholds chosen on validation) ===")
    print(budgets.to_string(index=False, float_format="{:.4f}".format))

    REPORTS_DIR.mkdir(exist_ok=True)
    ranking.to_csv(REPORTS_DIR / "baselines_ranking.csv", index=False)
    budgets.to_csv(REPORTS_DIR / "baselines_budgets.csv", index=False)
    print(f"\nsaved: reports/baselines_ranking.csv, reports/baselines_budgets.csv")


if __name__ == "__main__":
    main()
