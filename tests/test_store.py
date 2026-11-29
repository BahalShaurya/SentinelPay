"""Alerts and the append-only, hash-chained audit log."""
import sqlite3

import pytest

import store

ALERT = {"tx_key": "paysim:1", "step": 340, "type": "TRANSFER", "amount": 5000.0, "oldbalanceOrg": 5000.0,
         "oldbalanceDest": 0.0, "probability": 0.91, "decision": "block", "details": {"drivers": []},
         "model_version": "test", "sim_truth": 1}


@pytest.fixture
def conn(tmp_path):
    c = store.connect(tmp_path / "test.db")
    yield c
    c.close()


def test_duplicate_alert_is_ignored(conn):
    assert store.add_alert(conn, ALERT) == 1
    assert store.add_alert(conn, ALERT) is None
    assert len(store.alerts(conn)) == 1
    assert [e["action"] for e in store.audit_events(conn)] == ["alert_created"]


def test_relabel_appends_and_latest_wins(conn):
    store.add_alert(conn, ALERT)
    store.label_alert(conn, 1, "analyst_a", is_fraud=False)
    store.label_alert(conn, 1, "analyst_b", is_fraud=True)
    assert store.alerts(conn)[0]["label"] == "label_fraud"
    assert store.alerts(conn, only_open=True) == []
    assert [e["actor"] for e in reversed(store.audit_events(conn))] == ["system", "analyst_a", "analyst_b"]


@pytest.mark.parametrize("sql", [
    "UPDATE audit_log SET actor = 'x'",
    "DELETE FROM audit_log",
    "UPDATE alerts SET probability = 0.1",
    "DELETE FROM alerts",
])
def test_history_cannot_be_edited(conn, sql):
    store.add_alert(conn, ALERT)
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute(sql)


def test_unknown_action_rejected(conn):
    with pytest.raises(ValueError):
        store.log_event(conn, "x", "delete_everything")


def test_chain_detects_tampering(conn):
    store.add_alert(conn, ALERT)
    store.label_alert(conn, 1, "analyst_a", is_fraud=True)
    store.label_alert(conn, 1, "analyst_b", is_fraud=False)
    assert store.verify_chain(conn) == (True, None)

    conn.execute("DROP TRIGGER audit_no_update")  # attacker removes the protection
    conn.execute("UPDATE audit_log SET actor = 'someone_else' WHERE id = 2")
    assert store.verify_chain(conn) == (False, 2)
