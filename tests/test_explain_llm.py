"""The explanation layer: claim check, template fallback, and simulated API responses.

No network and no API key: _FakeClient returns pre-written, SDK-shaped responses.
"""
import json

import pytest

import explain_llm
from explain_llm import Explanation, Point, _FakeClient, build_packet, claim_check, explain, template_explanation

DRIVERS = [
    {"text": "Sent at 01:00 (simulated clock)", "contribution": 2.76},
    {"text": "Destination balance before payment was 0", "contribution": 0.93},
    {"text": "Amount is 109,155", "contribution": -0.77},
]
PACKET = build_packet(0.19, "review", DRIVERS, ["Transfer to an account with zero balance"])


@pytest.fixture(autouse=True)
def no_real_credentials(monkeypatch):
    """Tests must never call the real API, even if a developer has a key set."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(explain_llm, "load_env_file", lambda: None)


def test_packet_has_directions_and_no_raw_fields():
    assert [e["id"] for e in PACKET["evidence"]] == ["D1", "D2", "D3", "R1"]
    assert PACKET["evidence"][2]["direction"] == "lowers risk"
    assert set(PACKET) == {"decision", "fraud_probability", "evidence"}  # nothing else leaks to the LLM


def test_template_always_passes_claim_check():
    assert claim_check(template_explanation(PACKET), PACKET) == []


GOOD = template_explanation(PACKET)


@pytest.mark.parametrize("bad, expected_problem", [
    (GOOD.model_copy(update={"points": GOOD.points + [Point(evidence_id="D9", direction="raises risk",
                                                            statement="x")]}), "unknown evidence id"),
    (GOOD.model_copy(update={"summary": "Probability is 99.9%."}), "numbers not in the packet"),
    (GOOD.model_copy(update={"points": [Point(evidence_id="D1", direction="lowers risk",
                                              statement="x")] + GOOD.points[1:]}), "says 'lowers risk'"),
    (GOOD.model_copy(update={"summary": "This could be approved."}), "different decision"),
    (GOOD.model_copy(update={"summary": "The analyst should be careful."}), "recommends an action"),
    (GOOD.model_copy(update={"summary": "The customer has 3 prior chargebacks."}), "numbers not in the packet"),
])
def test_claim_check_rejects_bad_explanations(bad, expected_problem):
    problems = claim_check(bad, PACKET)
    assert any(expected_problem in p for p in problems), problems


def test_digits_inside_evidence_ids_are_not_allowed_numbers():
    # Regression: "D3" used to make a standalone "3" look grounded.
    exp = GOOD.model_copy(update={"summary": "See D3. There were 3 earlier attempts."})
    assert any("['3']" in p for p in claim_check(exp, PACKET))


def _grounded_json() -> str:
    return json.dumps({
        "summary": "Sent to review with an estimated fraud probability of 19.0%.",
        "points": [{"evidence_id": e["id"], "direction": e["direction"], "statement": f"Evidence: {e['text']}."}
                   for e in PACKET["evidence"]],
    })


@pytest.mark.parametrize("client, source, reason_part", [
    (_FakeClient(_grounded_json()), "claude", None),
    (_FakeClient(_grounded_json().replace("19.0%.", "19.0%; 7 prior alerts.")), "template", "claim check failed"),
    (_FakeClient(None, stop_reason="refusal"), "template", "model refused"),
    (_FakeClient('{"summary": "cut', stop_reason="max_tokens"), "template", "max_tokens"),
    (_FakeClient('{"summary": "x", "points": "none"}'), "template", "invalid JSON shape"),
])
def test_simulated_api_responses(client, source, reason_part):
    result = explain(PACKET, client=client)
    assert result["source"] == source
    if reason_part:
        assert reason_part in result["fallback_reason"]


def test_no_key_uses_template():
    result = explain(PACKET)
    assert result == {"source": "template", "fallback_reason": "no API key", **GOOD.model_dump()}
    assert Explanation(**{k: result[k] for k in ("summary", "points")})
