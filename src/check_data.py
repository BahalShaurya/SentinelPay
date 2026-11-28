"""Verify basic PaySim facts directly from the raw CSV.

Run from the project root:  python src/check_data.py
Every number printed here comes from the data, not from memory.
"""
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/paysim.csv")

# Smaller dtypes roughly halve memory for 6M+ rows.
DTYPES = {
    "step": "int16",
    "type": "category",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


def main() -> None:
    df = pd.read_csv(DATA_PATH, dtype=DTYPES)

    n_rows = len(df)
    n_fraud = int(df["isFraud"].sum())
    print("=== Whole dataset ===")
    print(f"rows:              {n_rows:,}")
    print(f"frauds:            {n_fraud:,}")
    print(f"fraud rate:        {n_fraud / n_rows:.4%}")
    print(f"missing values:    {int(df.isna().sum().sum())}")
    print(f"step range:        {df['step'].min()} to {df['step'].max()}")

    print("\n=== Fraud by transaction type ===")
    by_type = df.groupby("type", observed=True)["isFraud"].agg(rows="size", frauds="sum")
    by_type["fraud_rate"] = (by_type["frauds"] / by_type["rows"]).map("{:.4%}".format)
    print(by_type.to_string())

    sub = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]
    sub_fraud = int(sub["isFraud"].sum())
    print("\n=== TRANSFER + CASH_OUT only ===")
    print(f"rows:              {len(sub):,}")
    print(f"frauds:            {sub_fraud:,}  ({sub_fraud / n_fraud:.2%} of all fraud)")
    print(f"fraud rate:        {sub_fraud / len(sub):.4%}")

    flagged = df["isFlaggedFraud"] == 1
    print("\n=== Built-in isFlaggedFraud baseline ===")
    print(f"flagged rows:      {int(flagged.sum())}")
    print(f"flagged & fraud:   {int((flagged & (df['isFraud'] == 1)).sum())} of {n_fraud:,} frauds")


if __name__ == "__main__":
    main()
