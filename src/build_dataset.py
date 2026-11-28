"""Build features and split by time into train and test.

Run from the project root:  python src/build_dataset.py

Why split by time instead of randomly: a deployed model always scores
transactions that happen AFTER the ones it was trained on. A random split lets
the model peek at the future and usually flatters the metrics.
"""
import pandas as pd

from data_io import DATA_DIR, load_filtered
from features import SAFE_FEATURES, SUSPECT_FEATURES, TARGET, add_features

TRAIN_SHARE = 0.80  # roughly 80% of rows (by time) for training
TRAIN_PATH = DATA_DIR / "train.parquet"
TEST_PATH = DATA_DIR / "test.parquet"


def pick_cutoff_step(steps: pd.Series, share: float) -> int:
    """Last step to include in train so that about `share` of rows fall before it."""
    counts = steps.value_counts().sort_index()
    cumulative = counts.cumsum() / counts.sum()
    return int(cumulative[cumulative <= share].index.max())


def describe(name: str, part: pd.DataFrame) -> dict:
    n_fraud = int(part[TARGET].sum())
    return {
        "split": name,
        "steps": f"{part['step'].min()}-{part['step'].max()}",
        "rows": f"{len(part):,}",
        "frauds": f"{n_fraud:,}",
        "fraud rate": f"{n_fraud / len(part):.4%}",
    }


def main() -> None:
    feats = add_features(load_filtered())

    cutoff = pick_cutoff_step(feats["step"], TRAIN_SHARE)
    train = feats[feats["step"] <= cutoff].reset_index(drop=True)
    test = feats[feats["step"] > cutoff].reset_index(drop=True)

    # Sanity checks: nothing lost, no overlap in time.
    assert len(train) + len(test) == len(feats)
    assert train["step"].max() < test["step"].min()

    train.to_parquet(TRAIN_PATH, index=False)
    test.to_parquet(TEST_PATH, index=False)

    print(f"cutoff: train = steps <= {cutoff}, test = steps > {cutoff}\n")
    table = pd.DataFrame([describe("train", train), describe("test", test), describe("all", feats)])
    print(table.to_string(index=False))

    # Feature sanity check on TRAIN only: average value for legit vs fraud.
    print("\nMean feature value in TRAIN (legit vs fraud):")
    means = train.groupby(TARGET)[SAFE_FEATURES + SUSPECT_FEATURES].mean().T
    means.columns = ["legit", "fraud"]
    means["group"] = ["safe"] * len(SAFE_FEATURES) + ["suspect"] * len(SUSPECT_FEATURES)
    print(means.round(3).to_string())

    print(f"\nsaved: {TRAIN_PATH.name} ({len(train):,} rows), {TEST_PATH.name} ({len(test):,} rows)")


if __name__ == "__main__":
    main()
