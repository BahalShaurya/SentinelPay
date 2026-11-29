"""SQLite store for alerts and an append-only, tamper-evident audit log.

Tables
  alerts     one row per flagged transaction (immutable once written)
  audit_log  every action: alert created, analyst labels it fraud / legit, notes.
             A label change is a NEW event; history is never rewritten. The current
             label of an alert is its latest label event (view alert_status).

Protection, and its honest limits
  1. Triggers make UPDATE and DELETE on alerts and audit_log fail.
  2. Hash chain: each audit row stores sha256(previous hash + this row's content).
     verify_chain() recomputes it and reports the first row that does not match.
  Anyone with write access to the file can drop the triggers and edit rows, so this
  is tamper-EVIDENT (edits are detectable), not tamper-proof. An attacker who rewrites
  a row AND recomputes every later hash would pass verify_chain(); defending against
  that needs the latest hash copied regularly to storage the attacker cannot reach
  (write-once storage, a separate system). Not done here. Analyst names are typed
  in by the user: there is no authentication.

Database file: data/sentinelpay.db (git-ignored).
"""
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from data_io import DATA_DIR

DB_PATH = DATA_DIR / "sentinelpay.db"
GENESIS = "0" * 64
ACTIONS = ("alert_created", "label_fraud", "label_legit", "note")

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tx_key TEXT NOT NULL UNIQUE,
    step INTEGER NOT NULL,
    type TEXT NOT NULL,
    amount REAL NOT NULL,
    oldbalanceOrg REAL NOT NULL,
    oldbalanceDest REAL NOT NULL,
    probability REAL NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('review', 'block')),
    details TEXT NOT NULL,          -- JSON: rule hits, drivers, explanation
    model_version TEXT NOT NULL,
    sim_truth INTEGER,              -- simulator label; for the demo only, hidden by default
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN {ACTIONS}),
    alert_id INTEGER REFERENCES alerts(id),
    detail TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS alerts_no_update BEFORE UPDATE ON alerts
BEGIN SELECT RAISE(ABORT, 'alerts are immutable'); END;
CREATE TRIGGER IF NOT EXISTS alerts_no_delete BEFORE DELETE ON alerts
BEGIN SELECT RAISE(ABORT, 'alerts are immutable'); END;
CREATE VIEW IF NOT EXISTS alert_status AS
SELECT a.*,
       (SELECT l.action FROM audit_log l
        WHERE l.alert_id = a.id AND l.action IN ('label_fraud', 'label_legit')
        ORDER BY l.id DESC LIMIT 1) AS label
FROM alerts a;
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _row_hash(prev_hash: str, ts: str, actor: str, action: str, alert_id, detail: str) -> str:
    payload = json.dumps([ts, actor, action, alert_id, detail], separators=(",", ":"))
    return hashlib.sha256((prev_hash + payload).encode("utf-8")).hexdigest()


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def log_event(conn: sqlite3.Connection, actor: str, action: str, alert_id=None, detail: dict | None = None) -> int:
    if action not in ACTIONS:
        raise ValueError(f"unknown action {action!r}")
    actor = actor.strip() or "unknown"
    ts, detail_s = _now(), json.dumps(detail or {}, sort_keys=True)
    last = conn.execute("SELECT hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
    prev = last["hash"] if last else GENESIS
    cur = conn.execute(
        "INSERT INTO audit_log (ts, actor, action, alert_id, detail, prev_hash, hash) VALUES (?,?,?,?,?,?,?)",
        (ts, actor, action, alert_id, detail_s, prev, _row_hash(prev, ts, actor, action, alert_id, detail_s)),
    )
    conn.commit()
    return cur.lastrowid


def add_alert(conn: sqlite3.Connection, alert: dict, actor: str = "system") -> int | None:
    """Insert a flagged transaction. Returns its id, or None if it was already stored."""
    cur = conn.execute(
        """INSERT OR IGNORE INTO alerts (tx_key, step, type, amount, oldbalanceOrg, oldbalanceDest,
           probability, decision, details, model_version, sim_truth, created_at)
           VALUES (:tx_key, :step, :type, :amount, :oldbalanceOrg, :oldbalanceDest,
           :probability, :decision, :details, :model_version, :sim_truth, :created_at)""",
        {**alert, "details": json.dumps(alert["details"]), "created_at": _now()},
    )
    conn.commit()
    if cur.rowcount == 0:
        return None
    log_event(conn, actor, "alert_created", cur.lastrowid,
              {"decision": alert["decision"], "probability": round(alert["probability"], 4)})
    return cur.lastrowid


def label_alert(conn: sqlite3.Connection, alert_id: int, actor: str, is_fraud: bool, note: str = "") -> int:
    return log_event(conn, actor, "label_fraud" if is_fraud else "label_legit", alert_id,
                     {"note": note} if note else {})


def alerts(conn: sqlite3.Connection, only_open: bool = False) -> list[sqlite3.Row]:
    where = "WHERE label IS NULL" if only_open else ""
    return conn.execute(f"SELECT * FROM alert_status {where} ORDER BY probability DESC").fetchall()


def audit_events(conn: sqlite3.Connection, limit: int = 200) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()


def verify_chain(conn: sqlite3.Connection) -> tuple[bool, int | None]:
    """Recompute every hash in order. Returns (ok, id of the first bad row or None)."""
    prev = GENESIS
    for r in conn.execute("SELECT * FROM audit_log ORDER BY id"):
        expected = _row_hash(prev, r["ts"], r["actor"], r["action"], r["alert_id"], r["detail"])
        if r["prev_hash"] != prev or r["hash"] != expected:
            return False, r["id"]
        prev = r["hash"]
    return True, None
