"""Filter raw PaySim to TRANSFER + CASH_OUT and save as Parquet.

Run from the project root:  python src/prepare_data.py
"""
from data_io import FILTERED_PARQUET, MODEL_TYPES, load_filtered, load_raw


def main() -> None:
    raw = load_raw()
    sub = raw[raw["type"].isin(MODEL_TYPES)].copy()
    # Drop the unused categories (CASH_IN, PAYMENT, DEBIT) left over from the raw file.
    sub["type"] = sub["type"].cat.remove_unused_categories()
    sub = sub.reset_index(drop=True)

    sub.to_parquet(FILTERED_PARQUET, index=False)

    # Round-trip check: what we reload must match what we saved.
    back = load_filtered()
    assert back.shape == sub.shape, "row/column count changed on reload"
    assert int(back["isFraud"].sum()) == int(sub["isFraud"].sum()), "fraud count changed"

    size_mb = FILTERED_PARQUET.stat().st_size / 1e6
    print(f"saved:       {FILTERED_PARQUET}  ({size_mb:.1f} MB)")
    print(f"rows:        {len(back):,}")
    print(f"frauds:      {int(back['isFraud'].sum()):,}")
    print(f"fraud rate:  {back['isFraud'].mean():.4%}")
    print(f"types:       {list(back['type'].cat.categories)}")
    print(f"dtypes kept: {dict(back.dtypes.astype(str))}")


if __name__ == "__main__":
    main()
