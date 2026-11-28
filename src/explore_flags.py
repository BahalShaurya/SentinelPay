"""How often do the candidate flags fire on fraud vs legitimate transactions?

Run from the project root:  python src/explore_flags.py

Each flag has two versions:
  pre  = uses only what is known BEFORE the payment is processed
         (old balances + amount). A live /score endpoint has this.
  post = uses the new balances recorded AFTER the payment.
         A live system would not have these at decision time, so if
         'post' looks much stronger than 'pre', that gap is a leakage warning.
"""
import pandas as pd

from data_io import load_filtered


def flag_table(df: pd.DataFrame, flags: dict[str, pd.Series]) -> pd.DataFrame:
    """For each flag: share of fraud caught, share of legit hit, precision."""
    fraud = df["isFraud"] == 1
    rows = []
    for name, fires in flags.items():
        n_fire = int(fires.sum())
        tp = int((fires & fraud).sum())
        rows.append(
            {
                "flag": name,
                "fires_on": n_fire,
                "% of fraud caught": tp / fraud.sum(),
                "% of legit hit": int((fires & ~fraud).sum()) / (~fraud).sum(),
                "precision": tp / n_fire if n_fire else float("nan"),
            }
        )
    out = pd.DataFrame(rows).set_index("flag")
    for col in ["% of fraud caught", "% of legit hit", "precision"]:
        out[col] = out[col].map("{:.2%}".format)
    return out


def build_flags(df: pd.DataFrame) -> dict[str, pd.Series]:
    had_money = df["oldbalanceOrg"] > 0
    return {
        # Sender sends everything they had.
        "drain_pre": had_money & (df["amount"] >= df["oldbalanceOrg"]),
        "drain_post": had_money & (df["newbalanceOrig"] == 0),
        # Destination account holds nothing before the payment.
        "empty_dest_pre": df["oldbalanceDest"] == 0,
        # ...and still shows nothing after receiving money (odd in real life).
        "empty_dest_post": (df["oldbalanceDest"] == 0) & (df["newbalanceDest"] == 0),
    }


def main() -> None:
    df = load_filtered()
    pd.set_option("display.width", 120)

    for label, part in [
        ("ALL (TRANSFER + CASH_OUT)", df),
        ("TRANSFER only", df[df["type"] == "TRANSFER"]),
        ("CASH_OUT only", df[df["type"] == "CASH_OUT"]),
    ]:
        n_fraud = int(part["isFraud"].sum())
        print(f"\n=== {label}: {len(part):,} rows, {n_fraud:,} frauds, "
              f"base rate {n_fraud / len(part):.4%} ===")
        print(flag_table(part, build_flags(part)).to_string())

    flags = build_flags(df)
    agree = (flags["drain_pre"] == flags["drain_post"]).mean()
    print(f"\ndrain_pre and drain_post agree on {agree:.2%} of rows")


if __name__ == "__main__":
    main()
