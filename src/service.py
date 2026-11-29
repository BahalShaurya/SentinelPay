"""One scoring service shared by the API and the dashboard.

Both call the same code path, so they can never disagree (no second source of
training/serving skew). Loads model, calibrator, policy and rule thresholds once.

  score_frame(raw)   vectorised: probability + decision for many raw rows (replay)
  details(raw_row)   rule hits, top drivers, explanation for ONE flagged row
  score_one(tx)      both of the above for one transaction dict (the API)
"""
import hashlib

import pandas as pd

from explain import Explainer
from explain_llm import build_packet, explain
from features import add_features
from policy import Policy
from rules import RULES, apply_rules, load_thresholds
from scoring import MODEL_PATH, Scorer

RULE_REASONS = {r.name: r.reason for r in RULES}


class SentinelService:
    def __init__(self) -> None:
        self.scorer = Scorer.load()
        self.explainer = Explainer(self.scorer)
        self.policy = Policy.load()
        self.rule_thresholds = load_thresholds()
        self.model_version = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:12]

    def score_frame(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Probability and decision for every row; keeps the input index."""
        f = add_features(raw)
        p = self.scorer.probability(f)
        return pd.DataFrame({"probability": p, "decision": self.policy.decide(p)}, index=raw.index)

    def details(self, raw_row: pd.DataFrame, probability: float, decision: str) -> dict:
        """Rule hits, drivers and (for review/block) an explanation for one row."""
        f = add_features(raw_row)
        hits = apply_rules(f, self.rule_thresholds).iloc[0]
        rule_hits = [{"name": n, "reason": RULE_REASONS[n]} for n, hit in hits.items() if hit]
        drivers = self.explainer.top_drivers(f)[0]
        explanation = None
        if decision != "approve":
            packet = build_packet(probability, decision, drivers, [r["reason"] for r in rule_hits])
            explanation = explain(packet)
        return {"rule_hits": rule_hits, "drivers": drivers, "explanation": explanation}

    def score_one(self, tx: dict) -> dict:
        raw = pd.DataFrame([tx])
        s = self.score_frame(raw).iloc[0]
        p, decision = float(s["probability"]), str(s["decision"])
        return {"probability": round(p, 6), "decision": decision,
                **self.details(raw, p, decision), "model_version": self.model_version}
