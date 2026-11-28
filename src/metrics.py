"""Fraud-focused evaluation metrics. No accuracy anywhere: with ~0.16% fraud,
a model that says "never fraud" is 99.84% accurate and catches nothing.

Vocabulary:
  score      - model output; higher = more suspicious
  PR-AUC     - area under the precision-recall curve (average precision).
               A random model scores roughly the fraud base rate.
  budget     - how many alerts analysts can review, as alerts per 1,000 transactions
  threshold  - chosen on VALIDATION data to hit a budget, then applied unchanged to test
"""
import numpy as np
from sklearn.metrics import average_precision_score


def pr_auc(y, scores) -> float:
    return float(average_precision_score(y, scores))


def pr_auc_ci(y, scores, n_boot: int = 200, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval for PR-AUC.

    Resample the rows with replacement many times and recompute PR-AUC; the
    middle 95% of those values shows how much the number would wobble on a
    different sample of the same size.
    """
    y = np.asarray(y)
    scores = np.asarray(scores)
    rng = np.random.default_rng(seed)
    n = len(y)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].sum() == 0:
            continue
        values.append(average_precision_score(y[idx], scores[idx]))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def precision_at_k(y, scores, k: int) -> float:
    """Of the k most suspicious transactions, what share is really fraud?"""
    y = np.asarray(y)
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return float(y[top].mean())


def threshold_for_budget(val_scores, alerts_per_1000: float) -> float:
    """Score cut-off that would have produced `alerts_per_1000` on validation data."""
    return float(np.quantile(np.asarray(val_scores), 1 - alerts_per_1000 / 1000))


def budget_report(y, scores, amount, threshold: float) -> dict:
    """What happens on this data if we alert on every score >= threshold."""
    y = np.asarray(y).astype(bool)
    amount = np.asarray(amount)
    alert = np.asarray(scores) >= threshold
    n_alert = int(alert.sum())
    caught = alert & y
    return {
        "alerts_per_1000": 1000 * n_alert / len(y),
        "recall": caught.sum() / y.sum(),
        "precision": caught.sum() / n_alert if n_alert else float("nan"),
        "fraud_value_caught": amount[caught].sum() / amount[y].sum(),
    }
