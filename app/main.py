"""SentinelPay scoring API.

Run from the project root:
  .venv\\Scripts\\python.exe -m uvicorn app.main:app --port 8000
Then open http://127.0.0.1:8000/docs for the interactive docs.

Endpoints
  GET  /health  - is everything loaded, which model, which explanation source
  POST /score   - one transaction in; probability, decision, rule hits, drivers,
                  explanation out

Design
  - All scoring logic lives in src/service.py, shared with the dashboard.
  - Model, calibrator, policy and rule thresholds load ONCE at startup (lifespan).
  - Input is validated by Pydantic. Only PRE-payment fields are accepted: sending the
    post-payment balances (newbalanceOrig / newbalanceDest) is rejected with 422,
    because those leak the outcome (see the Phase 2 leakage test).
  - The decision comes from policy.py. The explanation layer only explains it.
  - Uses the FIXED review threshold from models/policy.json.
"""
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from explain_llm import has_credentials  # noqa: E402
from scoring import MODEL_PATH  # noqa: E402
from service import SentinelService  # noqa: E402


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
    app.state.service = SentinelService()
    yield


app = FastAPI(title="SentinelPay", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict:
    svc = request.app.state.service
    return {
        "status": "ok",
        "model": MODEL_PATH.name,
        "model_version": svc.model_version,
        "block_threshold": svc.policy.block_threshold,
        "review_threshold": svc.policy.review_threshold,
        "explanations": "claude" if has_credentials() else "template",
    }


@app.post("/score", response_model=ScoreResponse)
def score(tx: Transaction, request: Request) -> ScoreResponse:
    start = time.perf_counter()
    result = request.app.state.service.score_one(tx.model_dump())
    return ScoreResponse(**result, processing_ms=round(1000 * (time.perf_counter() - start), 2))
