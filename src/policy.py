"""Decision policy: calibrated P(fraud) -> approve / review / block.

  block   p >= block_threshold   automatic, no analyst needed
  review  p >= review_threshold  goes to the analyst queue (capacity-limited)
  approve everything else

POLICY ASSUMPTIONS (choices, not facts; change them here and rerun decisions.py):
  BLOCK_PRECISION  - we only auto-block in a probability range where at least this
                     share of blocks were real fraud on validation. 0.90 means we
                     accept wrongly blocking about 1 good customer per 10 blocks.
  REVIEW_BUDGET    - analyst capacity, in reviews per 1,000 transactions.

The model never sees the policy, and the explanation layer (Phase 6) never changes it.
"""
import json
from dataclasses import asdict, dataclass

import numpy as np

from train_xgb import MODELS_DIR

BLOCK_PRECISION = 0.90
REVIEW_BUDGET = 5.0
POLICY_PATH = MODELS_DIR / "policy.json"
TIERS = ("approve", "review", "block")


@dataclass
class Policy:
    block_threshold: float
    review_threshold: float

    def decide(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p)
        return np.where(p >= self.block_threshold, "block",
                        np.where(p >= self.review_threshold, "review", "approve"))

    def save(self) -> None:
        POLICY_PATH.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls) -> "Policy":
        return cls(**json.loads(POLICY_PATH.read_text()))


def fit_block_threshold(p: np.ndarray, y: np.ndarray, target_precision: float = BLOCK_PRECISION) -> float:
    """Lowest threshold whose blocks (all rows with p >= threshold) reach target precision.

    Walk down from the most suspicious row; keep the deepest point where the
    running precision is still >= target. Fit on VALIDATION only.
    """
    order = np.argsort(-p, kind="stable")
    hits = np.cumsum(np.asarray(y)[order])
    precision = hits / np.arange(1, len(p) + 1)
    ok = np.flatnonzero(precision >= target_precision)
    if ok.size == 0:
        return float("inf")  # never block
    return float(p[order][ok[-1]])


def review_threshold_for_budget(window_p: np.ndarray, block_threshold: float,
                                budget_per_1000: float = REVIEW_BUDGET) -> float:
    """Threshold so that rows in [threshold, block) make up `budget_per_1000` of the window.

    Uses only scores (no labels), so it can be recomputed live from recent traffic.
    """
    window_p = np.asarray(window_p)
    n_review = int(round(len(window_p) * budget_per_1000 / 1000))
    below_block = np.sort(window_p[window_p < block_threshold])[::-1]
    if n_review == 0 or below_block.size == 0:
        return block_threshold
    return float(below_block[min(n_review, below_block.size) - 1])
