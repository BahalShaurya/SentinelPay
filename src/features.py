"""Turn raw PaySim columns into model features.

Works on any DataFrame with the raw columns, from millions of rows down to a
single transaction, so the same code serves training and the /score API.

Every feature is computed from ONE row only (no cross-row aggregates), so no
information from other or future transactions can leak in.

Two groups:
  SAFE_FEATURES    - known BEFORE the payment is processed. The main model uses only these.
  SUSPECT_FEATURES - use balances recorded AFTER the payment. A live system would not
                     have them at decision time, and PaySim's post-balances look like
                     simulator artifacts (see explore_flags.py). Kept only for the
                     Phase 2 with/without leakage test.
"""
import numpy as np
import pandas as pd

SAFE_FEATURES = [
    "is_transfer",
    "log_amount",
    "log_amount_to_balance",
    "orig_drained",
    "orig_empty_before",
    "log_orig_balance",
    "dest_empty_before",
    "log_dest_balance",
    "hour_of_day",
]

# The HEADLINE model's features: SAFE minus everything that lets a tree reconstruct
# "amount == sender balance exactly", a PaySim generator signature
# (97.6% of fraud, 3 legit rows in 2.76M). See train_xgb.py.
SENDER_BALANCE_FEATURES = ["log_amount_to_balance", "log_orig_balance", "orig_empty_before"]
BEHAVIOUR_FEATURES = [f for f in SAFE_FEATURES if f not in SENDER_BALANCE_FEATURES]

SUSPECT_FEATURES = [
    "orig_balance_error",
    "dest_balance_error",
    "dest_empty_after",
]

TARGET = "isFraud"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new DataFrame of features (plus step and target if present)."""
    old_orig = df["oldbalanceOrg"]
    old_dest = df["oldbalanceDest"]
    amount = df["amount"]

    f = pd.DataFrame(index=df.index)

    # --- SAFE: pre-transaction information only ---
    f["is_transfer"] = (df["type"] == "TRANSFER").astype("int8")
    # log1p squashes the huge range of amounts (cents to ~10M) so big values don't dominate.
    f["log_amount"] = np.log1p(amount)
    # Share of the sender's balance being moved; +1 avoids dividing by zero.
    # Logged because raw ratios reach the millions when the balance is ~0.
    f["log_amount_to_balance"] = np.log1p(amount / (old_orig + 1))
    # Sender sends everything they had (verified: identical to the post-balance version).
    f["orig_drained"] = ((old_orig > 0) & (amount >= old_orig)).astype("int8")
    f["orig_empty_before"] = (old_orig == 0).astype("int8")
    f["log_orig_balance"] = np.log1p(old_orig)
    f["dest_empty_before"] = (old_dest == 0).astype("int8")
    f["log_dest_balance"] = np.log1p(old_dest)
    # step = simulated hour. Assumes step 0 is midnight; PaySim does not document this (unverified).
    f["hour_of_day"] = (df["step"] % 24).astype("int8")

    # --- SUSPECT: post-transaction balances ---
    # In real bookkeeping both errors should be ~0. Non-zero means the recorded balances
    # do not add up, which in a simulator may reflect how it encodes fraud.
    # Only computed when the post-payment columns exist: the API never receives them.
    if {"newbalanceOrig", "newbalanceDest"} <= set(df.columns):
        f["orig_balance_error"] = df["newbalanceOrig"] + amount - old_orig
        f["dest_balance_error"] = old_dest + amount - df["newbalanceDest"]
        f["dest_empty_after"] = ((old_dest == 0) & (df["newbalanceDest"] == 0)).astype("int8")

    # Carry through, if present: step (for splitting), the label, the raw amount
    # (for fraud-value metrics later) and PaySim's own flag (a baseline, never a feature).
    for col in ("step", "amount", "isFlaggedFraud", TARGET):
        if col in df.columns:
            f[col] = df[col]
    return f
