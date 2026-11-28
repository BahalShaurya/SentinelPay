"""Phase 5: top drivers (SHAP values) for every flagged transaction.

Run from the project root (after decisions.py):  python src/explain.py

How it works
  XGBoost computes exact TreeSHAP itself (pred_contribs=True): for one transaction,
  each feature gets a number saying how far it pushed the model's log-odds up
  (towards fraud) or down, and  baseline + sum(contributions) = the model's log-odds.
  Platt calibration is linear in log-odds (a * logit + b), so multiplying every
  contribution by `a` gives drivers in CALIBRATED log-odds, still adding up exactly.

Honest limits
  - SHAP explains what the MODEL did, not what is true about the transaction.
  - Correlated features share credit in ways that can look arbitrary.
  - hour_of_day relies on the unverified "step 0 = midnight" assumption.

Writes reports/phase5_drivers.md.
"""
import numpy as np
import pandas as pd
from scipy.special import logit
from xgboost import DMatrix

from evaluate import REPORTS_DIR, load_splits
from features import TARGET
from policy import Policy
from scoring import Scorer

TOP_K = 3

LABELS = {
    "is_transfer": "payment type",
    "log_amount": "amount",
    "orig_drained": "sender balance drained",
    "dest_empty_before": "destination balance empty",
    "log_dest_balance": "destination balance",
    "hour_of_day": "hour of day",
}


def describe(feature: str, row: pd.Series) -> str:
    """Plain-English statement of the feature's value for this transaction."""
    v = row[feature]
    if feature == "is_transfer":
        return "Payment is a TRANSFER" if v == 1 else "Payment is a CASH_OUT"
    if feature == "log_amount":
        return f"Amount is {np.expm1(v):,.0f}"
    if feature == "orig_drained":
        return "Sender moves their entire balance" if v == 1 else "Sender keeps part of their balance"
    if feature == "dest_empty_before":
        return "Destination account had zero balance" if v == 1 else "Destination account already had money"
    if feature == "log_dest_balance":
        return f"Destination balance before payment was {np.expm1(v):,.0f}"
    if feature == "hour_of_day":
        return f"Sent at {int(v):02d}:00 (simulated clock)"
    return f"{feature} = {v}"


class Explainer:
    def __init__(self, scorer: Scorer):
        self.scorer = scorer
        self.features = list(scorer.features)

    def contributions(self, f: pd.DataFrame) -> pd.DataFrame:
        """Per-feature contributions in calibrated log-odds, plus 'baseline'."""
        dm = DMatrix(f[self.features])
        # The saved model holds early_stopping_rounds extra trees past the best one.
        # predict_proba stops at best_iteration automatically; the raw booster does NOT,
        # so we must pass the same range or SHAP would explain a different model.
        n_trees = self.scorer.model.best_iteration + 1
        raw = self.scorer.model.get_booster().predict(dm, pred_contribs=True, iteration_range=(0, n_trees))
        out = pd.DataFrame(raw[:, :-1] * self.scorer.a, columns=self.features, index=f.index)
        out["baseline"] = raw[:, -1] * self.scorer.a + self.scorer.b
        return out

    def top_drivers(self, f: pd.DataFrame, k: int = TOP_K) -> list[list[dict]]:
        """For each row, the k features with the largest |contribution|."""
        contrib = self.contributions(f)[self.features]
        result = []
        for idx, c in contrib.iterrows():
            row = f.loc[idx]
            top = c.abs().sort_values(ascending=False).index[:k]
            result.append([
                {
                    "feature": feat,
                    "text": describe(feat, row),
                    "contribution": round(float(c[feat]), 3),
                    "direction": "towards fraud" if c[feat] > 0 else "towards legit",
                }
                for feat in top
            ])
        return result


def format_drivers(drivers: list[dict]) -> str:
    return "; ".join(f"{d['text']} ({d['contribution']:+.2f})" for d in drivers)


def main() -> None:
    test = load_splits()["test"]
    scorer = Scorer.load()
    explainer = Explainer(scorer)
    policy = Policy.load()

    p = scorer.probability(test)
    tier = policy.decide(p)
    flagged = test[tier != "approve"].copy()
    flagged["p"] = p[tier != "approve"]
    flagged["tier"] = tier[tier != "approve"]
    print(f"test: {len(test):,} rows; flagged (review + block, fixed policy) {len(flagged):,}")

    # 1) Additivity check: baseline + contributions must equal the calibrated log-odds.
    contrib = explainer.contributions(flagged)
    total = contrib.sum(axis=1).to_numpy()
    err = np.abs(total - logit(flagged["p"].to_numpy()))
    print(f"additivity check: max |baseline + sum(contrib) - logit(p)| = {err.max():.2e}")

    # 2) Which feature is the #1 driver, for flagged fraud vs flagged legit (false alarms)?
    feats = explainer.features
    top1 = contrib[feats].abs().idxmax(axis=1)
    is_fraud = flagged[TARGET].map({1: "fraud", 0: "legit"})
    top1_table = pd.crosstab(top1.map(LABELS).rename("top driver"), is_fraud.rename("truth"),
                             normalize="columns")
    mean_contrib = contrib[feats].groupby(is_fraud).mean().T.rename(index=LABELS)
    print("\nshare of flagged transactions where each feature is the #1 driver:")
    print(top1_table.to_string(float_format="{:.1%}".format))
    print("\nmean contribution (calibrated log-odds) among flagged:")
    print(mean_contrib.to_string(float_format="{:+.2f}".format))

    # 3) Worked examples: the most confident block, review and false alarm.
    picks = {
        "blocked, real fraud": flagged[(flagged["tier"] == "block") & (flagged[TARGET] == 1)],
        "reviewed, real fraud": flagged[(flagged["tier"] == "review") & (flagged[TARGET] == 1)],
        "reviewed, actually legit (false alarm)": flagged[(flagged["tier"] == "review") & (flagged[TARGET] == 0)],
        "blocked, actually legit (wrongly blocked)": flagged[(flagged["tier"] == "block") & (flagged[TARGET] == 0)],
    }
    examples = []
    for label, d in picks.items():
        if d.empty:
            continue
        row = d.sort_values("p", ascending=False).iloc[[0]]
        drivers = explainer.top_drivers(row)[0]
        examples.append((label, float(row["p"].iloc[0]), float(contrib.loc[row.index[0], "baseline"]), drivers))

    lines = [
        "# Phase 5: top drivers for flagged transactions (test)",
        "",
        "Generated by `src/explain.py`. Do not edit by hand.",
        "",
        f"- Flagged on test (review + block, fixed policy): {len(flagged):,} transactions.",
        "- Contributions are exact TreeSHAP values in calibrated log-odds: positive pushes towards fraud.",
        f"- Additivity check: baseline + contributions = logit(p) to within {err.max():.1e}.",
        "- SHAP explains the model's behaviour, not the ground truth.",
        "",
        "## Most important driver among flagged transactions",
        "",
        "| feature | share of flagged fraud | share of flagged legit |",
        "|---|---|---|",
    ]
    for feat, r in top1_table.iterrows():
        lines.append(f"| {feat} | {r.get('fraud', 0):.1%} | {r.get('legit', 0):.1%} |")
    lines += ["", "## Mean contribution among flagged (calibrated log-odds)", "",
              "| feature | flagged fraud | flagged legit |", "|---|---|---|"]
    for feat, r in mean_contrib.iterrows():
        lines.append(f"| {feat} | {r['fraud']:+.2f} | {r['legit']:+.2f} |")
    lines += ["", "## Examples (highest-probability case of each kind)", ""]
    for label, prob, base, drivers in examples:
        lines.append(f"**{label}**: P(fraud) = {prob:.3f}, baseline log-odds {base:+.2f}")
        lines += [f"- {d['text']}: {d['contribution']:+.2f} ({d['direction']})" for d in drivers]
        lines.append("")
    (REPORTS_DIR / "phase5_drivers.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines[-(sum(len(e[3]) + 2 for e in examples) + 1):]))
    print("saved: reports/phase5_drivers.md")


if __name__ == "__main__":
    main()
