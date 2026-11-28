"""Phase 2, step 1: baselines every real model must beat.

Run from the project root:  python src/baselines.py
Split and metrics are defined in evaluate.py.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import BUDGETS, REPORTS_DIR, evaluate, load_splits, print_tables
from features import BEHAVIOUR_FEATURES, TARGET


def score_all(fit: pd.DataFrame, parts: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]:
    """Return {model_name: {split_name: scores}}."""
    rng = np.random.default_rng(0)
    out: dict[str, dict[str, np.ndarray]] = {}

    # 1) Random guessing: the floor. Its PR-AUC should be about the base rate.
    out["random"] = {name: rng.random(len(p)) for name, p in parts.items()}

    # 2) PaySim's built-in flag (yes/no, so only one possible threshold).
    out["isFlaggedFraud"] = {name: p["isFlaggedFraud"].to_numpy(float) for name, p in parts.items()}

    # 3) The single best hand rule found in explore_flags.py.
    out["rule: transfer to empty dest"] = {
        name: (p["is_transfer"] & p["dest_empty_before"]).to_numpy(float) for name, p in parts.items()
    }

    # 4) Logistic regression on the SAME features as the headline model, so the
    #    comparison is fair. class_weight="balanced" makes each fraud count as much
    #    as ~550 legit rows, so the rare class is not ignored.
    logreg = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    logreg.fit(fit[BEHAVIOUR_FEATURES], fit[TARGET])
    out["logistic regression"] = {
        name: logreg.predict_proba(p[BEHAVIOUR_FEATURES])[:, 1] for name, p in parts.items()
    }
    return out


def main() -> None:
    splits = load_splits()
    test = splits["test"]
    y_test = test[TARGET].to_numpy()
    for name in ("fit", "val", "test"):
        p = splits[name]
        print(f"{name:5} {len(p):>9,} rows, {int(p[TARGET].sum()):,} frauds")
    for b in BUDGETS:
        best = min(1.0, b * len(test) / 1000 / y_test.sum())
        print(f"  at {b}/1,000 alerts, even a perfect model could catch at most {best:.1%} of test fraud")

    scores = score_all(splits["fit"], {"val": splits["val"], "test": test})

    ranking_rows, budget_rows = [], []
    for model, s in scores.items():
        r, b = evaluate(model, s["val"], s["test"], test)
        ranking_rows.append(r)
        budget_rows.extend(b)

    ranking, budgets = pd.DataFrame(ranking_rows), pd.DataFrame(budget_rows)
    print_tables(ranking, budgets, "TEST")

    REPORTS_DIR.mkdir(exist_ok=True)
    ranking.to_csv(REPORTS_DIR / "baselines_ranking.csv", index=False)
    budgets.to_csv(REPORTS_DIR / "baselines_budgets.csv", index=False)
    print("\nsaved: reports/baselines_ranking.csv, reports/baselines_budgets.csv")


if __name__ == "__main__":
    main()
