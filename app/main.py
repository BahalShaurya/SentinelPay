"""SentinelPay scoring API.

Run from the project root:
  .venv\\Scripts\\python.exe -m uvicorn app.main:app --port 8000
Then open http://127.0.0.1:8000/docs for the interactive docs.

Endpoints
  GET  /health  - is everything loaded, which model, which explanation source
  POST /score   - one transaction in; probability, decision, rule hits, drivers,
                  explanation out

Design
  - Model, calibrator, policy and rule thresholds load ONCE at startup (lifespan).
  - Input is validated by Pydantic. Only PRE-payment fields are accepted: sending the
    post-payment balances (newbalanceOrig / newbalanceDest) is rejected with 422,
    because those leak the outcome (see the Phase 2 leakage test).
  - The decision comes from policy.py. The explanation layer only explains it.
  - Uses the FIXED review threshold from models/policy.json (a single service has no
    traffic history); the trailing-window threshold is for the replay dashboard.
"""
import hashlib
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from explain import Explainer  # noqa: E402
from explain_llm import build_packet, explain, has_credentials  # noqa: E402
from features import add_features  # noqa: E402
from policy import Policy  # noqa: E402
from rules import RULES, apply_rules, load_thresholds  # noqa: E402
from scoring import MODEL_PATH, Scorer  # noqa: E402

RULE_REASONS = {r.name: r.reason for r in RULES}


class Transaction(BaseModel):
    """One payment, as known BEFORE it is processed."""

    model_config = ConfigDict(extra="forbid")  # unknown or post-payment fields -> 422

    step: int = Field(ge=1, description="Simulated hour index (1 = first hour)")
    type: Literal["TRANSFER", "CASH_OUT"]
    amount: float = Field(gt=0, le=1e9)
    oldbalanceOrg: float = Field(ge=0, description="Sender balance before the payment")
    oldbalanceDest: float = Field(ge=0, description="Destination balance before the payment")


class RuleHit(BaseModel):
    name: str
    reason: str


class Driver(BaseModel):
    feature: str
    text: str
    contribution: float
    direction: str


class ExplanationOut(BaseModel):
    source: Literal["claude", "template"]
    fallback_reason: str | None = None
    summary: str
    points: list[dict]


class ScoreResponse(BaseModel):
    probability: float
    decision: Literal["approve", "review", "block"]
    rule_hits: list[RuleHit]
    drivers: list[Driver]
    explanation: ExplanationOut | None  # only for review / block
    model_version: str
    processing_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    scorer = Scorer.load()
    app.state.scorer = scorer
    app.state.explainer = Explainer(scorer)
    app.state.policy = Policy.load()
    app.state.rule_thresholds = load_thresholds()
    app.state.model_version = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:12]
    yield


app = FastAPI(title="SentinelPay", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict:
    s = request.app.state
    return {
        "status": "ok",
        "model": MODEL_PATH.name,
        "model_version": s.model_version,
        "block_threshold": s.policy.block_threshold,
        "review_threshold": s.policy.review_threshold,
        "explanations": "claude" if has_credentials() else "template",
    }


@app.post("/score", response_model=ScoreResponse)
def score(tx: Transaction, request: Request) -> ScoreResponse:
    start = time.perf_counter()
    s = request.app.state
    f = add_features(pd.DataFrame([tx.model_dump()]))

    p = float(s.scorer.probability(f)[0])
    decision = str(s.policy.decide([p])[0])
    hits = apply_rules(f, s.rule_thresholds).iloc[0]
    rule_hits = [RuleHit(name=n, reason=RULE_REASONS[n]) for n, hit in hits.items() if hit]
    drivers = s.explainer.top_drivers(f)[0]

    explanation = None
    if decision != "approve":
        packet = build_packet(p, decision, drivers, [r.reason for r in rule_hits])
        explanation = ExplanationOut(**explain(packet))

    return ScoreResponse(
        probability=round(p, 6),
        decision=decision,
        rule_hits=rule_hits,
        drivers=[Driver(**d) for d in drivers],
        explanation=explanation,
        model_version=s.model_version,
        processing_ms=round(1000 * (time.perf_counter() - start), 2),
    )
