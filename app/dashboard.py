"""SentinelPay analyst dashboard (Streamlit).

Run from the project root:
  .venv\\Scripts\\streamlit.exe run app/dashboard.py

What it does
  - REPLAYS historical synthetic PaySim transactions from the test period (days 15-17),
    one simulated hour per click. Nothing here is live traffic.
  - Scores each hour with the same SentinelService the API uses; review/block
    decisions become alerts in SQLite (data/sentinelpay.db).
  - Analysts label alerts "confirmed fraud" or "false alarm". Every action is an
    append-only, hash-chained audit event (see src/store.py).
  - The simulator's ground truth is hidden by default; a toggle shows it for demos.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import store  # noqa: E402
from data_io import load_filtered  # noqa: E402
from service import SentinelService  # noqa: E402

TEST_FIRST_STEP, TEST_LAST_STEP = 337, 408  # days 15-17
RAW_FIELDS = ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"]

st.set_page_config(page_title="SentinelPay", layout="wide")


@st.cache_resource
def get_service() -> SentinelService:
    return SentinelService()


@st.cache_resource
def get_conn():
    return store.connect()


@st.cache_data
def get_replay_data() -> pd.DataFrame:
    raw = load_filtered()
    raw = raw[(raw["step"] >= TEST_FIRST_STEP) & (raw["step"] <= TEST_LAST_STEP)]
    return raw[RAW_FIELDS + ["isFraud"]]


def sim_clock(step: int) -> str:
    return f"day {(step - 1) // 24 + 1}, {step % 24:02d}:00"


def replay_hour(step: int) -> tuple[int, int]:
    """Score one simulated hour; store review/block decisions as alerts."""
    svc, conn = get_service(), get_conn()
    rows = get_replay_data()
    rows = rows[rows["step"] == step]
    scored = svc.score_frame(rows[RAW_FIELDS])
    flagged = scored[scored["decision"] != "approve"]
    for idx, s in flagged.iterrows():
        row = rows.loc[[idx]]
        details = svc.details(row[RAW_FIELDS], float(s["probability"]), str(s["decision"]))
        r = row.iloc[0]
        store.add_alert(conn, {
            "tx_key": f"paysim:{idx}", "step": int(r["step"]), "type": str(r["type"]),
            "amount": float(r["amount"]), "oldbalanceOrg": float(r["oldbalanceOrg"]),
            "oldbalanceDest": float(r["oldbalanceDest"]), "probability": float(s["probability"]),
            "decision": str(s["decision"]), "details": details, "model_version": svc.model_version,
            "sim_truth": int(r["isFraud"]),
        })
    return len(rows), len(flagged)


# ------------------------------------------------------------------ state
conn = get_conn()
stored_alerts = store.alerts(conn)
if "next_step" not in st.session_state:
    last = max((a["step"] for a in stored_alerts), default=TEST_FIRST_STEP - 1)
    st.session_state.next_step = last + 1

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Replay")
    nxt = st.session_state.next_step
    if nxt <= TEST_LAST_STEP:
        st.write(f"Next simulated hour: **{sim_clock(nxt)}** (step {nxt})")
        if st.button("Replay next hour", type="primary"):
            with st.spinner("Scoring..."):
                n, k = replay_hour(nxt)
            st.session_state.next_step = nxt + 1
            st.session_state.last_replay = f"{sim_clock(nxt)}: {n:,} transactions scored, {k} flagged"
            st.rerun()
    else:
        st.write("Replay finished (end of test period).")
    if "last_replay" in st.session_state:
        st.caption(st.session_state.last_replay)

    st.header("Analyst")
    analyst = st.text_input("Your name (recorded in the audit log)", key="analyst")
    show_truth = st.toggle("Show simulator ground truth (demo only)", value=False)
    st.caption("No authentication: names are typed in. See README limitations.")

# ------------------------------------------------------------------ header
st.title("SentinelPay")
st.warning("SIMULATION: replaying historical synthetic PaySim transactions (test period, days 15-17). "
           "Not live traffic. Decisions come from the policy engine; explanations only describe them.")

stored_alerts = store.alerts(conn)
open_alerts = [a for a in stored_alerts if a["label"] is None]
replayed = get_replay_data()
replayed = int((replayed["step"] < st.session_state.next_step).sum())
c = st.columns(5)
c[0].metric("Transactions replayed", f"{replayed:,}")
c[1].metric("Alerts", len(stored_alerts))
c[2].metric("Blocked", sum(a["decision"] == "block" for a in stored_alerts))
c[3].metric("Open for review", len(open_alerts))
c[4].metric("Labelled", len(stored_alerts) - len(open_alerts))

tab_queue, tab_done, tab_audit = st.tabs(["Alert queue", "Labelled", "Audit log"])


def show_alert(a, with_buttons: bool) -> None:
    d = json.loads(a["details"])
    head = (f"{a['decision'].upper()}  |  P(fraud) {a['probability']:.1%}  |  {a['type']} "
            f"{a['amount']:,.0f}  |  {sim_clock(a['step'])}")
    with st.expander(head):
        exp = d.get("explanation") or {}
        if exp:
            st.markdown(f"**Explanation** ({exp['source']}): {exp['summary']}")
            for pt in exp["points"]:
                st.markdown(f"- `{pt['evidence_id']}` *{pt['direction']}*: {pt['statement']}")
        left, right = st.columns(2)
        left.markdown("**Top model drivers** (SHAP, calibrated log-odds)")
        left.dataframe(pd.DataFrame(d["drivers"])[["text", "contribution", "direction"]],
                       hide_index=True, width="stretch")
        right.markdown("**Rule hits**")
        right.write("\n".join(f"- {r['reason']}" for r in d["rule_hits"]) or "none")
        right.caption(f"Sender balance before: {a['oldbalanceOrg']:,.0f} | destination balance before: "
                      f"{a['oldbalanceDest']:,.0f} | model {a['model_version']} | alert #{a['id']}")
        if show_truth:
            st.info(f"Simulator ground truth: {'FRAUD' if a['sim_truth'] else 'legit'}")
        if with_buttons:
            b1, b2, _ = st.columns([1, 1, 3])
            disabled = not analyst.strip()
            if b1.button("Confirm fraud", key=f"tp{a['id']}", disabled=disabled):
                store.label_alert(conn, a["id"], analyst, is_fraud=True)
                st.rerun()
            if b2.button("False alarm", key=f"fp{a['id']}", disabled=disabled):
                store.label_alert(conn, a["id"], analyst, is_fraud=False)
                st.rerun()
            if disabled:
                st.caption("Enter your name in the sidebar to label alerts.")


with tab_queue:
    if not open_alerts:
        st.write("No open alerts. Replay an hour from the sidebar.")
    st.caption("Sorted by fraud probability, highest first. Showing up to 25.")
    for a in open_alerts[:25]:
        show_alert(a, with_buttons=True)

with tab_done:
    done = [a for a in stored_alerts if a["label"] is not None]
    if done:
        df = pd.DataFrame([{"alert": a["id"], "decision": a["decision"], "P(fraud)": round(a["probability"], 3),
                            "label": "confirmed fraud" if a["label"] == "label_fraud" else "false alarm",
                            **({"simulator truth": "fraud" if a["sim_truth"] else "legit"} if show_truth else {})}
                           for a in done])
        st.dataframe(df, hide_index=True, width="stretch")
        st.caption("Analyst-confirmed precision: "
                   f"{(df['label'] == 'confirmed fraud').mean():.0%} of labelled alerts confirmed as fraud.")
    else:
        st.write("Nothing labelled yet.")

with tab_audit:
    ok, bad = store.verify_chain(conn)
    if ok:
        st.success("Hash chain verified: no audit entry has been altered.")
    else:
        st.error(f"Hash chain BROKEN at audit entry #{bad}: the log has been tampered with.")
    events = store.audit_events(conn)
    if events:
        st.dataframe(pd.DataFrame([dict(e) for e in events])[["id", "ts", "actor", "action", "alert_id",
                                                              "detail", "hash"]],
                     hide_index=True, width="stretch")
