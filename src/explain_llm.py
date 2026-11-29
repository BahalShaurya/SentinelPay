"""Phase 6: plain-English explanations for flagged transactions, written by Claude.

Run from the project root (after explain.py):  python src/explain_llm.py

Design rules (the important part):
  1. Claude sees ONLY an evidence packet: the decision (already made by policy.py),
     the calibrated probability, the top SHAP drivers and the rule hits. No account
     names, no raw rows, no labels.
  2. Claude NEVER decides. The decision is an input; the explanation may not change it,
     contradict it, or recommend any action.
  3. Every point must cite an evidence id (D1.. drivers, R1.. rules) and state whether
     that evidence raises or lowers risk. A claim check verifies this mechanically,
     plus: every number in the text must appear in the packet.
  4. Anything that goes wrong (no API key, API error, refusal, invalid JSON, a failed
     claim check) falls back to a deterministic template, and the reason is recorded.

Credentials: set ANTHROPIC_API_KEY in your shell. Never commit it (.env is git-ignored).
Without a key, everything still works using the template.
"""
import json
import os
import re
from pathlib import Path
from typing import Literal

import anthropic
from pydantic import BaseModel, ValidationError

MODEL = "claude-opus-5-5"
EFFORT = "low"  # short, evidence-bound writing; does not need deep reasoning
FALLBACK_BETA = "server-side-fallback-2026-07-01"  # on refusal, the API retries on a fallback model

Direction = Literal["raises risk", "lowers risk"]


class Point(BaseModel):
    evidence_id: str
    direction: Direction
    statement: str


class Explanation(BaseModel):
    summary: str
    points: list[Point]


SYSTEM_PROMPT = """You write short explanations of fraud-screening results for bank fraud analysts.

You receive an evidence packet for one payment. The decision in it was already made by the
bank's policy engine. Your job is only to explain, in plain English, what the evidence says.

Rules:
- Use only the evidence in the packet. Do not add facts, causes or context that are not in it.
- Each point must cite exactly one evidence id from the packet and say whether that evidence
  raises or lowers risk, matching the packet's direction for it.
- Copy any number exactly as it appears in the packet. Do not compute new numbers.
- Do not recommend, change or question the decision. Do not tell the analyst what to do.
- The model drivers describe what the scoring model relied on, not proven facts about the
  customer. Phrase them that way ("the model weighted...", "the score was pushed up by...").
- summary: one sentence. points: one per evidence item, most important first."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "points": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "evidence_id": {"type": "string"},
                    "direction": {"type": "string", "enum": ["raises risk", "lowers risk"]},
                    "statement": {"type": "string"},
                },
                "required": ["evidence_id", "direction", "statement"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "points"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------- evidence packet

def build_packet(p: float, decision: str, drivers: list[dict], rule_reasons: list[str]) -> dict:
    """Everything Claude is allowed to see about one transaction."""
    evidence = [
        {"id": f"D{i}", "kind": "model driver", "text": d["text"],
         "direction": "raises risk" if d["contribution"] > 0 else "lowers risk"}
        for i, d in enumerate(drivers, start=1)
    ]
    evidence += [
        {"id": f"R{i}", "kind": "rule hit", "text": reason, "direction": "raises risk"}
        for i, reason in enumerate(rule_reasons, start=1)
    ]
    return {
        "decision": decision,
        "fraud_probability": f"{p:.1%}",
        "evidence": evidence,
    }


# ---------------------------------------------------------------- claim check

# A standalone number: not glued to a letter, so evidence ids like "D3" don't count as "3".
# Deliberately strict: "3:00" vs the packet's "03:00" is rejected (falls back to the template).
NUMBER = re.compile(r"(?<![A-Za-z\d])\d[\d,]*(?:\.\d+)?")
DECISION_WORDS = {
    "approve": ("approve", "approved", "approval"),
    "review": ("review", "reviewed"),
    "block": ("block", "blocked", "blocking"),
}
ACTION_PHRASES = ("recommend", "should be", "you should", "must be", "we suggest", "advise")


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in NUMBER.findall(text)}


def claim_check(exp: Explanation, packet: dict) -> list[str]:
    """Return a list of problems; empty means the explanation is grounded in the packet."""
    problems = []
    by_id = {e["id"]: e for e in packet["evidence"]}
    if not exp.points:
        problems.append("no points")

    seen = set()
    for pt in exp.points:
        if pt.evidence_id not in by_id:
            problems.append(f"cites unknown evidence id {pt.evidence_id!r}")
            continue
        if pt.evidence_id in seen:
            problems.append(f"cites {pt.evidence_id} twice")
        seen.add(pt.evidence_id)
        if pt.direction != by_id[pt.evidence_id]["direction"]:
            problems.append(f"{pt.evidence_id}: says {pt.direction!r}, evidence says "
                            f"{by_id[pt.evidence_id]['direction']!r}")

    text = " ".join([exp.summary] + [pt.statement for pt in exp.points])
    # Allowed numbers come only from what the packet SAYS (probability and evidence text),
    # never from ids or JSON structure.
    allowed = _numbers(" ".join([packet["fraud_probability"]] + [e["text"] for e in packet["evidence"]]))
    invented = sorted(_numbers(text) - allowed)
    if invented:
        problems.append(f"numbers not in the packet: {invented}")

    lower = text.lower()
    for decision, words in DECISION_WORDS.items():
        if decision != packet["decision"] and any(re.search(rf"\b{w}\b", lower) for w in words):
            problems.append(f"mentions a different decision ({decision!r})")
    for phrase in ACTION_PHRASES:
        if phrase in lower:
            problems.append(f"recommends an action ({phrase!r})")
    return problems


# ---------------------------------------------------------------- template fallback

def template_explanation(packet: dict) -> Explanation:
    """Deterministic explanation built only from the packet. Always passes the claim check."""
    decision = packet["decision"]
    summary = f"Sent to {decision} with an estimated fraud probability of {packet['fraud_probability']}."
    if decision == "block":
        summary = f"Blocked automatically with an estimated fraud probability of {packet['fraud_probability']}."
    points = [
        Point(evidence_id=e["id"], direction=e["direction"],
              statement=(f"Model driver: {e['text']}." if e["kind"] == "model driver"
                         else f"Rule hit: {e['text']}."))
        for e in packet["evidence"]
    ]
    return Explanation(summary=summary, points=points)


# ---------------------------------------------------------------- Claude call

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"  # git-ignored


def load_env_file() -> None:
    """Read KEY=VALUE lines from .env into the environment (never overwrites a set variable)."""
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def has_credentials() -> bool:
    load_env_file()
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def ask_claude(client: anthropic.Anthropic, packet: dict) -> tuple[Explanation | None, str | None]:
    """Return (explanation, None) or (None, reason it failed)."""
    try:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": "Evidence packet:\n" + json.dumps(packet, indent=2)}],
        )
    except anthropic.AuthenticationError:
        return None, "authentication failed (check ANTHROPIC_API_KEY)"
    except anthropic.RateLimitError:
        return None, "rate limited"
    except anthropic.APIStatusError as e:
        return None, f"API error {e.status_code}"
    except anthropic.APIConnectionError:
        return None, "network error"

    if response.stop_reason == "refusal":
        return None, "model refused"
    if response.stop_reason == "max_tokens":
        return None, "output cut off (max_tokens)"
    text = next((b.text for b in response.content if b.type == "text"), None)
    if text is None:
        return None, "no text in response"
    try:
        return Explanation.model_validate_json(text), None
    except ValidationError as e:
        return None, f"invalid JSON shape: {e.error_count()} errors"


def explain(packet: dict, client: anthropic.Anthropic | None = None) -> dict:
    """Explanation dict with its source: 'claude' or 'template' (plus why)."""
    reason = None
    if client is None and has_credentials():
        client = anthropic.Anthropic()
    if client is None:
        reason = "no API key"
    else:
        exp, reason = ask_claude(client, packet)
        if exp is not None:
            problems = claim_check(exp, packet)
            if not problems:
                return {"source": "claude", **exp.model_dump()}
            reason = "claim check failed: " + "; ".join(problems)
    return {"source": "template", "fallback_reason": reason, **template_explanation(packet).model_dump()}


# ---------------------------------------------------------------- demo

def _self_test(packet: dict) -> None:
    """Feed the claim checker deliberately bad 'Claude' outputs; each must be caught."""
    good = template_explanation(packet)
    d1 = packet["evidence"][0]
    cases = {
        "good (template)": good,
        "invented evidence id": good.model_copy(update={"points": good.points + [
            Point(evidence_id="D9", direction="raises risk", statement="The device was new.")]}),
        "invented number": good.model_copy(update={"summary": "Probability is 99.9%, a very high score."}),
        "wrong direction": good.model_copy(update={"points": [
            d1 and Point(evidence_id=d1["id"],
                         direction="lowers risk" if d1["direction"] == "raises risk" else "raises risk",
                         statement="This made the payment look safer.")] + good.points[1:]}),
        "changes the decision": good.model_copy(update={"summary": "This payment looks fine and could be approved."}),
        "recommends an action": good.model_copy(update={"summary": "The analyst should be cautious and call the customer."}),
    }
    print("\nclaim-check self-test (every case except the first must be REJECTED):")
    for name, exp in cases.items():
        problems = claim_check(exp, packet)
        verdict = "passed  " if not problems else "REJECTED"
        print(f"  {verdict} {name:24} {'; '.join(problems)}")


class _FakeClient:
    """Offline stand-in for anthropic.Anthropic: returns one pre-written response.

    SIMULATED responses, not real Claude output. They exercise the code path
    (parsing, claim check, every fallback) without a network call or an API key.
    """

    def __init__(self, text: str | None, stop_reason: str = "end_turn"):
        from types import SimpleNamespace
        content = [] if text is None else [SimpleNamespace(type="text", text=text)]
        response = SimpleNamespace(stop_reason=stop_reason, content=content)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: response))


def _simulated_client_test(packet: dict) -> None:
    ids = [e for e in packet["evidence"]]
    grounded = {
        "summary": f"This payment was sent to {packet['decision']} with an estimated fraud "
                   f"probability of {packet['fraud_probability']}.",
        "points": [{"evidence_id": e["id"], "direction": e["direction"],
                    "statement": f"The score was influenced by this: {e['text']}."} for e in ids],
    }
    invented = {**grounded, "summary": grounded["summary"] + " The customer has 3 prior chargebacks."}
    cases = {
        "grounded answer -> claude": _FakeClient(json.dumps(grounded)),
        "invented fact with a number -> template": _FakeClient(json.dumps(invented)),
        "refusal -> template": _FakeClient(None, stop_reason="refusal"),
        "cut off at max_tokens -> template": _FakeClient('{"summary": "Sent to', stop_reason="max_tokens"),
        "wrong JSON shape -> template": _FakeClient('{"summary": "x", "points": "none"}'),
    }
    print("\nsimulated API responses (NOT real Claude output) through the full explain() path:")
    for name, client in cases.items():
        result = explain(packet, client=client)
        expected = name.rsplit("-> ", 1)[1]
        ok = "ok  " if result["source"] == expected else "FAIL"
        print(f"  {ok} {name:42} source={result['source']:8} reason={result.get('fallback_reason')}")


def main() -> None:
    import numpy as np
    from evaluate import load_splits
    from explain import Explainer
    from features import TARGET
    from policy import Policy
    from rules import RULES, apply_rules, load_thresholds
    from scoring import Scorer

    test = load_splits()["test"]
    scorer = Scorer.load()
    explainer, policy, thresholds = Explainer(scorer), Policy.load(), load_thresholds()
    p = scorer.probability(test)
    tier = policy.decide(p)

    picks = {
        "blocked, real fraud": (tier == "block") & (test[TARGET] == 1),
        "reviewed, actually legit": (tier == "review") & (test[TARGET] == 0),
    }
    reasons = {r.name: r.reason for r in RULES}
    packets = []
    for label, mask in picks.items():
        idx = np.flatnonzero(mask.to_numpy())[np.argmax(p[mask.to_numpy()])]
        row = test.iloc[[idx]]
        hits = apply_rules(row, thresholds).iloc[0]
        packet = build_packet(float(p[idx]), str(tier[idx]), explainer.top_drivers(row)[0],
                              [reasons[name] for name, hit in hits.items() if hit])
        packets.append(packet)
        result = explain(packet)
        print(f"\n=== {label} ===\nevidence packet sent to Claude:\n{json.dumps(packet, indent=2)}")
        print(f"explanation (source: {result['source']}, fallback reason: {result.get('fallback_reason')}):")
        print(f"  {result['summary']}")
        for pt in result["points"]:
            print(f"  - [{pt['evidence_id']}, {pt['direction']}] {pt['statement']}")

    _self_test(packets[0])
    _simulated_client_test(packets[1])


if __name__ == "__main__":
    main()
