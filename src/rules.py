"""Phase 3, step 1: a small rule engine, the kind a bank fraud team writes by hand.

Run from the project root:  python src/rules.py

Each rule is a readable yes/no check on ONE transaction, using pre-payment
information only (same columns as the headline model, no exact-balance artifact).
A hit means "send to review"; tiers (approve/review/block) come in Phase 4.

Thresholds are learned from LEGIT transactions in the fit period (days 1-12)
and saved to models/rules_thresholds.json, so the API applies the same numbers.

Tested and rejected (see Phase 3 notes in the README later):
  - sender velocity: 99.94% of senders appear once, so PaySim cannot support it
  - mule chains: only 4 fraud transfer destinations ever cash out themselves
  - "destination never received before": almost fully overlaps dest_empty_before
"""
import json
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from evaluate import REPORTS_DIR, load_splits
from features import TARGET
from train_xgb import MODELS_DIR

THRESHOLDS_PATH = MODELS_DIR / "rules_thresholds.json"
NIGHT_HOURS = range(0, 6)  # assumes step % 24 == 0 is midnight (unverified, see features.py)


@dataclass(frozen=True)
class Rule:
    name: str
    reason: str  # human-readable text; Phase 6 explanations quote this
    check: Callable[[pd.DataFrame, dict], pd.Series]


RULES = [
    Rule(
        "transfer_to_empty_dest",
        "Transfer to an account with zero balance (possible new or mule account)",
        lambda f, t: (f["is_transfer"] == 1) & (f["dest_empty_before"] == 1),
    ),
    Rule(
        "large_amount",
        "Amount is in the top 1% of normal payments",
        lambda f, t: f["amount"] >= t["amount_p99"],
    ),
    Rule(
        "large_drain",
        "Sender moves their entire balance and the amount is in the top 10% of normal payments",
        lambda f, t: (f["orig_drained"] == 1) & (f["amount"] >= t["amount_p90"]),
    ),
    Rule(
        "night_transfer",
        "Transfer between 00:00 and 05:59 (simulated clock)",
        lambda f, t: (f["is_transfer"] == 1) & f["hour_of_day"].isin(NIGHT_HOURS),
    ),
]
RULE_NAMES = [r.name for r in RULES]


def fit_thresholds(fit: pd.DataFrame) -> dict:
    legit_amount = fit.loc[fit[TARGET] == 0, "amount"]
    return {
        "amount_p90": float(legit_amount.quantile(0.90)),
        "amount_p99": float(legit_amount.quantile(0.99)),
    }


def save_thresholds(t: dict) -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    THRESHOLDS_PATH.write_text(json.dumps(t, indent=2))


def load_thresholds() -> dict:
    return json.loads(THRESHOLDS_PATH.read_text())


def apply_rules(f: pd.DataFrame, t: dict) -> pd.DataFrame:
    """One bool column per rule. Works on millions of rows or a single row."""
    return pd.DataFrame({r.name: r.check(f, t).to_numpy(bool) for r in RULES}, index=f.index)


def rule_stats(hits: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    y = f[TARGET].to_numpy(bool)
    amount = f["amount"].to_numpy()
    cols = {**{c: hits[c].to_numpy() for c in hits}, "ANY rule": hits.any(axis=1).to_numpy()}
    rows = []
    for name, h in cols.items():
        others = hits.drop(columns=name).any(axis=1).to_numpy() if name in hits else np.zeros_like(h)
        rows.append(
            {
                "rule": name,
                "fires /1k": 1000 * h.mean(),
                "recall": (h & y).sum() / y.sum(),
                "precision": (h & y).sum() / h.sum() if h.sum() else float("nan"),
                "value caught": amount[h & y].sum() / amount[y].sum(),
                # frauds this rule catches that no other rule does
                "only this rule": int((h & y & ~others).sum()) if name in hits else None,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    splits = load_splits()
    t = fit_thresholds(splits["fit"])
    save_thresholds(t)
    print("thresholds from fit-period legit transactions:")
    for k, v in t.items():
        print(f"  {k} = {v:,.0f}")

    # Sanity check for night_transfer: is hours 0-5 really low-traffic for legit?
    fit = splits["fit"]
    by_hour = fit.groupby("hour_of_day")[TARGET].agg(rows="size", fraud_rate="mean")
    print("\nfit legit share by hour (hours 0-5 should be quiet if the clock assumption holds):")
    share = (by_hour["rows"] / by_hour["rows"].sum()).round(3)
    print("  " + "  ".join(f"{h}:{s:.3f}" for h, s in share.items()))

    pd.set_option("display.width", 140)
    all_stats = []
    for name in ("fit", "val", "test"):
        part = splits[name]
        stats = rule_stats(apply_rules(part, t), part)
        stats.insert(0, "set", name)
        all_stats.append(stats)
        print(f"\n=== {name.upper()}: {len(part):,} rows, {int(part[TARGET].sum()):,} frauds ===")
        print(stats.drop(columns="set").to_string(index=False, float_format="{:.4f}".format))

    REPORTS_DIR.mkdir(exist_ok=True)
    pd.concat(all_stats).to_csv(REPORTS_DIR / "rules_stats.csv", index=False)
    print("\nsaved: models/rules_thresholds.json, reports/rules_stats.csv")


if __name__ == "__main__":
    main()
