"""Build features and split by time into train, test and stress sets.

Run from the project root:  python src/build_dataset.py

Why split by time instead of randomly: a deployed model always scores
transactions that happen AFTER the ones it was trained on. A random split lets
the model peek at the future and usually flatters the metrics.

Why three splits: in PaySim, fraud stays at ~220-320 per day throughout, but
legitimate volume collapses after day 17 (and on day 31 there is none at all).
Mixing that tail into the test set inflates the fraud rate ~4x and flatters
every precision-type metric. So:
  train  = days 1-14   (steps 1-336)
  test   = days 15-17  (steps 337-408)  normal traffic; the headline numbers
  stress = days 18-31  (steps 409-743)  collapsed traffic; reported separately
"""
import pandas as pd

from data_io import DATA_DIR, load_filtered
from features import SAFE_FEATURES, SUSPECT_FEATURES, TARGET, add_features

STEPS_PER_DAY = 24
TRAIN_LAST_DAY = 14
TEST_LAST_DAY = 17

SPLIT_PATHS = {
    "train": DATA_DIR / "train.parquet",
    "test": DATA_DIR / "test.parquet",
    "stress": DATA_DIR / "stress.parquet",
}


def day_of(step: pd.Series) -> pd.Series:
    """Step 1-24 is day 1, 25-48 is day 2, and so on."""
    return (step - 1) // STEPS_PER_DAY + 1


def describe(name: str, part: pd.DataFrame) -> dict:
    n_fraud = int(part[TARGET].sum())
    days = day_of(part["step"])
    return {
        "split": name,
        "days": f"{days.min()}-{days.max()}",
        "steps": f"{part['step'].min()}-{part['step'].max()}",
        "rows": f"{len(part):,}",
        "frauds": f"{n_fraud:,}",
        "fraud rate": f"{n_fraud / len(part):.4%}",
    }


def main() -> None:
    feats = add_features(load_filtered())
    day = day_of(feats["step"])

    splits = {
        "train": feats[day <= TRAIN_LAST_DAY],
        "test": feats[(day > TRAIN_LAST_DAY) & (day <= TEST_LAST_DAY)],
        "stress": feats[day > TEST_LAST_DAY],
    }
    splits = {name: part.reset_index(drop=True) for name, part in splits.items()}

    # Sanity checks: nothing lost, and the splits follow each other in time.
    assert sum(len(p) for p in splits.values()) == len(feats)
    assert splits["train"]["step"].max() < splits["test"]["step"].min()
    assert splits["test"]["step"].max() < splits["stress"]["step"].min()

    for name, part in splits.items():
        part.to_parquet(SPLIT_PATHS[name], index=False)

    rows = [describe(name, part) for name, part in splits.items()]
    rows.append(describe("all", feats))
    print(pd.DataFrame(rows).to_string(index=False))

    # Feature sanity check on TRAIN only: average value for legit vs fraud.
    print("\nMean feature value in TRAIN (legit vs fraud):")
    means = splits["train"].groupby(TARGET)[SAFE_FEATURES + SUSPECT_FEATURES].mean().T
    means.columns = ["legit", "fraud"]
    means["group"] = ["safe"] * len(SAFE_FEATURES) + ["suspect"] * len(SUSPECT_FEATURES)
    print(means.round(3).to_string())

    print("\nsaved: " + ", ".join(f"{p.name} ({len(splits[n]):,} rows)" for n, p in SPLIT_PATHS.items()))


if __name__ == "__main__":
    main()
