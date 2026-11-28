"""Shared evaluation: the same split and the same metrics for every model."""
import numpy as np
import pandas as pd

from data_io import DATA_DIR, PROJECT_ROOT
from features import TARGET
from metrics import budget_report, pr_auc, pr_auc_ci, precision_at_k, threshold_for_budget

# Inside the training period, the last two days are held out as VALIDATION:
#   fit  = days 1-12  (steps 1-288)   models learn here
#   val  = days 13-14 (steps 289-336) early stopping and alert thresholds use this
#   test = days 15-17                 touched only to report results
FIT_LAST_STEP = 288
BUDGETS = [1, 5, 10]  # alerts per 1,000 transactions
TOP_K = [100, 500]
REPORTS_DIR = PROJECT_ROOT / "reports"


def load_splits() -> dict[str, pd.DataFrame]:
    train = pd.read_parquet(DATA_DIR / "train.parquet")
    return {
        "fit": train[train["step"] <= FIT_LAST_STEP].reset_index(drop=True),
        "val": train[train["step"] > FIT_LAST_STEP].reset_index(drop=True),
        "test": pd.read_parquet(DATA_DIR / "test.parquet"),
        "stress": pd.read_parquet(DATA_DIR / "stress.parquet"),
    }


def evaluate(model: str, val_scores, eval_scores, eval_df: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Ranking metrics plus alert-budget results on eval_df.

    Thresholds always come from val_scores, never from the data being evaluated.
    """
    y = eval_df[TARGET].to_numpy()
    lo, hi = pr_auc_ci(y, eval_scores)
    ranking = {"model": model, "PR-AUC": pr_auc(y, eval_scores), "CI low": lo, "CI high": hi}

    is_binary = np.unique(val_scores).size <= 2
    for k in TOP_K:
        # For yes/no rules the "top k" is mostly arbitrary ties, so P@k means nothing.
        ranking[f"P@{k}"] = float("nan") if is_binary else precision_at_k(y, eval_scores, k)

    budgets = []
    if is_binary:
        # Yes/no rules have no adjustable threshold: report them where they fire.
        rep = budget_report(y, eval_scores, eval_df["amount"], threshold=1.0)
        budgets.append({"model": model, "budget /1k": "fixed", **rep})
    else:
        for b in BUDGETS:
            thr = threshold_for_budget(val_scores, b)
            rep = budget_report(y, eval_scores, eval_df["amount"], thr)
            budgets.append({"model": model, "budget /1k": b, **rep})
    return ranking, budgets


def print_tables(ranking: pd.DataFrame, budgets: pd.DataFrame, title: str) -> None:
    pd.set_option("display.width", 140)
    print(f"\n=== {title}: ranking metrics ===")
    print(ranking.to_string(index=False, float_format="{:.4f}".format))
    print(f"\n=== {title}: alert budgets (thresholds chosen on validation) ===")
    print(budgets.to_string(index=False, float_format="{:.4f}".format))
