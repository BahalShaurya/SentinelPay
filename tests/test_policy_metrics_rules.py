import numpy as np
from conftest import raw_rows

from features import add_features
from metrics import budget_report, precision_at_k, threshold_for_budget
from policy import Policy, fit_block_threshold, review_threshold_for_budget
from rules import RULE_NAMES, apply_rules


# ------------------------------------------------------------------ policy
def test_decide_tiers():
    pol = Policy(block_threshold=0.5, review_threshold=0.1)
    assert pol.decide([0.9, 0.5, 0.3, 0.1, 0.05]).tolist() == ["block", "block", "review", "review", "approve"]


def test_block_threshold_reaches_target_precision():
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    y = np.array([1, 1, 1, 0, 1, 0])
    # running precision: 1, 1, 1, .75, .8, .67 -> deepest point >= 0.8 is p = 0.5
    assert fit_block_threshold(p, y, target_precision=0.8) == 0.5
    assert fit_block_threshold(p, np.zeros(6), target_precision=0.9) == float("inf")  # never block


def test_review_threshold_fills_budget_below_block():
    window = np.linspace(0, 1, 1000, endpoint=False)  # 1,000 scores
    thr = review_threshold_for_budget(window, block_threshold=0.99, budget_per_1000=5)
    in_review = ((window >= thr) & (window < 0.99)).sum()
    assert in_review == 5


# ------------------------------------------------------------------ metrics
def test_precision_at_k_and_budget_report():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1])
    assert precision_at_k(y, s, 2) == 0.5
    rep = budget_report(y, s, amount=np.array([100, 1, 300, 1]), threshold=0.75)
    assert rep["recall"] == 0.5 and rep["precision"] == 0.5
    assert rep["fraud_value_caught"] == 0.25  # caught 100 of 400
    assert rep["alerts_per_1000"] == 500


def test_threshold_for_budget_is_a_quantile():
    s = np.arange(1000) / 1000
    assert np.isclose(threshold_for_budget(s, 10), np.quantile(s, 0.99))


# ------------------------------------------------------------------ rules
def test_rules_fire_as_specified():
    t = {"amount_p90": 1000.0, "amount_p99": 10000.0}
    f = add_features(raw_rows([
        {"type": "TRANSFER", "oldbalanceDest": 0.0, "step": 30},                    # empty dest, 06:00
        {"amount": 20000.0, "oldbalanceOrg": 20000.0, "type": "CASH_OUT"},           # large + drain
        {"type": "TRANSFER", "step": 26},                                            # 02:00 transfer
        {"type": "CASH_OUT", "amount": 500.0},                                       # nothing
    ]))
    hits = apply_rules(f, t)
    assert list(hits.columns) == RULE_NAMES
    assert hits.loc[0, "transfer_to_empty_dest"] and not hits.loc[0, "night_transfer"]
    assert hits.loc[1, "large_amount"] and hits.loc[1, "large_drain"]
    assert hits.loc[2, "night_transfer"]
    assert not hits.loc[3].any()
