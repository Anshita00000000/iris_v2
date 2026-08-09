"""SQLite persistence: a lead (a person) owns many sessions (one per distinct enquiry).

Phase 2 schema change from Phase 1's single `conversations` table. That was a clean rebuild, not a
migration -- Phase 1 data was demo data, so the old `conversations` table (if present) is dropped
on first connection and the new `leads` + `sessions` tables are created.

Phase 3 is a proper additive migration on top of that: five new nullable/defaulted `sessions`
columns (see _PHASE3_COLUMNS below), added via `ALTER TABLE ... ADD COLUMN` if not already present.
Existing leads/sessions data survives. Unlike Phase 2, nothing here grants permission to drop and
rebuild, and there's no reason to -- this change is purely additive.

Notes on two columns beyond the phases' literal schema listings:
- `handed_off` / `handoff_reason` (Phase 2): flag_for_human_handoff sets these and "everything else
  about the tools is unchanged," so dropping them would have silently lost safety-relevant state.
- `last_followup_tier` (Phase 3): the spec's §8 Streamlit requirement asks to show "which tier
  triggered the most recent follow-up," but no schema field was listed to hold that. Without it,
  there's no way to know after the fact -- stated_followup_at gets cleared once consumed, so the
  triggering tier can't be reconstructed from the other four Phase 3 fields alone.
"""
import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone

DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "iris.db")

_SCHEMA = """
DROP TABLE IF EXISTS conversations;

CREATE TABLE IF NOT EXISTS leads (
    lead_id TEXT PRIMARY KEY,
    clinic_id TEXT NOT NULL,
    first_reason_to_query TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    lead_id TEXT NOT NULL REFERENCES leads(lead_id),
    messages TEXT NOT NULL,
    reason_to_query TEXT,
    live_concern TEXT,
    handed_off INTEGER NOT NULL DEFAULT 0,
    handoff_reason TEXT,
    ended INTEGER NOT NULL DEFAULT 0,
    end_reason TEXT,
    summary TEXT,
    summary_generated_at TEXT,
    created_at TEXT NOT NULL,
    last_activity_at TEXT NOT NULL,
    followup_pending INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_sessions_lead_id ON sessions(lead_id);
"""

# Phase 3: additive columns, applied via ALTER TABLE if missing (see _ensure_phase3_columns).
_PHASE3_COLUMNS = {
    "followup_count": "INTEGER NOT NULL DEFAULT 0",
    "last_followup_at": "TEXT",
    "stated_followup_at": "TEXT",
    "stated_followup_reason": "TEXT",
    "last_followup_tier": "TEXT",
}


def _now():
    return datetime.now(timezone.utc).isoformat()


def parse_ts(iso_str):
    return datetime.fromisoformat(iso_str)


def _ensure_phase3_columns(conn):
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()}
    for column, declaration in _PHASE3_COLUMNS.items():
        if column not in existing:
            conn.execute(f"ALTER TABLE sessions ADD COLUMN {column} {declaration}")
    conn.commit()


def get_connection(db_path=DEFAULT_DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    conn.commit()
    _ensure_phase3_columns(conn)
    return conn


# --- leads ---------------------------------------------------------------

def _row_to_lead(row):
    return {
        "lead_id": row["lead_id"],
        "clinic_id": row["clinic_id"],
        "first_reason_to_query": row["first_reason_to_query"],
        "created_at": row["created_at"],
    }


def get_lead(conn, lead_id):
    row = conn.execute("SELECT * FROM leads WHERE lead_id = ?", (lead_id,)).fetchone()
    return _row_to_lead(row) if row else None


def create_lead(conn, lead_id, clinic_id, now=None):
    now = now or _now()
    lead = {
        "lead_id": lead_id,
        "clinic_id": clinic_id,
        "first_reason_to_query": None,
        "created_at": now,
    }
    save_lead(conn, lead)
    return lead


def save_lead(conn, lead):
    conn.execute(
        """
        INSERT INTO leads (lead_id, clinic_id, first_reason_to_query, created_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(lead_id) DO UPDATE SET
            clinic_id=excluded.clinic_id,
            first_reason_to_query=excluded.first_reason_to_query
        """,
        (lead["lead_id"], lead["clinic_id"], lead["first_reason_to_query"], lead["created_at"]),
    )
    conn.commit()
    return lead


def get_session_count(conn, lead_id):
    row = conn.execute("SELECT COUNT(*) AS n FROM sessions WHERE lead_id = ?", (lead_id,)).fetchone()
    return row["n"]


# --- sessions --------------------------------------------------------------

def _row_to_session(row):
    return {
        "session_id": row["session_id"],
        "lead_id": row["lead_id"],
        "messages": json.loads(row["messages"]),
        "reason_to_query": row["reason_to_query"],
        "live_concern": row["live_concern"],
        "handed_off": bool(row["handed_off"]),
        "handoff_reason": row["handoff_reason"],
        "ended": bool(row["ended"]),
        "end_reason": row["end_reason"],
        "summary": row["summary"],
        "summary_generated_at": row["summary_generated_at"],
        "created_at": row["created_at"],
        "last_activity_at": row["last_activity_at"],
        "followup_pending": bool(row["followup_pending"]),
        "followup_count": row["followup_count"],
        "last_followup_at": row["last_followup_at"],
        "stated_followup_at": row["stated_followup_at"],
        "stated_followup_reason": row["stated_followup_reason"],
        "last_followup_tier": row["last_followup_tier"],
    }


def create_session(conn, lead_id, now=None):
    now = now or _now()
    session = {
        "session_id": uuid.uuid4().hex,
        "lead_id": lead_id,
        "messages": [],
        "reason_to_query": None,
        "live_concern": None,
        "handed_off": False,
        "handoff_reason": None,
        "ended": False,
        "end_reason": None,
        "summary": None,
        "summary_generated_at": None,
        "created_at": now,
        "last_activity_at": now,
        "followup_pending": False,
        "followup_count": 0,
        "last_followup_at": None,
        "stated_followup_at": None,
        "stated_followup_reason": None,
        "last_followup_tier": None,
    }
    save_session(conn, session)
    return session


def get_session(conn, session_id):
    row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
    return _row_to_session(row) if row else None


def get_latest_session(conn, lead_id):
    row = conn.execute(
        "SELECT * FROM sessions WHERE lead_id = ? ORDER BY created_at DESC LIMIT 1", (lead_id,)
    ).fetchone()
    return _row_to_session(row) if row else None


def get_prior_sessions(conn, lead_id, exclude_session_id, limit=3):
    rows = conn.execute(
        """
        SELECT * FROM sessions
        WHERE lead_id = ? AND session_id != ?
        ORDER BY last_activity_at DESC
        LIMIT ?
        """,
        (lead_id, exclude_session_id, limit),
    ).fetchall()
    return [_row_to_session(r) for r in rows]


def append_message(session, role, text, now=None, kind="message"):
    """role is 'user' or 'assistant'. `kind` marks a message as an ordinary reply ("message",
    default) or a scheduler-sent nudge ("followup") -- followup.py uses this so follow-up history
    (how many, when, what each said) can be reconstructed directly from message content instead of
    relying on adjacency-of-roles inference, which is correct here but a subtler thing to reason
    about for a future reader. Sets last_activity_at -- the only place a session's activity
    timestamp normally moves forward, so save_session() can stay a pure persist (see below) and
    the Streamlit time-travel control can shift last_activity_at without a later save clobbering it."""
    now = now or _now()
    session["messages"].append({"role": role, "text": text, "timestamp": now, "kind": kind})
    session["last_activity_at"] = now


def save_session(conn, session):
    """Pure persist -- does NOT touch last_activity_at. append_message() is what advances it, so
    that a test-only time-shift (see shift_session_activity) survives an ordinary save."""
    conn.execute(
        """
        INSERT INTO sessions (
            session_id, lead_id, messages, reason_to_query, live_concern,
            handed_off, handoff_reason, ended, end_reason, summary, summary_generated_at,
            created_at, last_activity_at, followup_pending,
            followup_count, last_followup_at, stated_followup_at, stated_followup_reason, last_followup_tier
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(session_id) DO UPDATE SET
            messages=excluded.messages,
            reason_to_query=excluded.reason_to_query,
            live_concern=excluded.live_concern,
            handed_off=excluded.handed_off,
            handoff_reason=excluded.handoff_reason,
            ended=excluded.ended,
            end_reason=excluded.end_reason,
            summary=excluded.summary,
            summary_generated_at=excluded.summary_generated_at,
            last_activity_at=excluded.last_activity_at,
            followup_pending=excluded.followup_pending,
            followup_count=excluded.followup_count,
            last_followup_at=excluded.last_followup_at,
            stated_followup_at=excluded.stated_followup_at,
            stated_followup_reason=excluded.stated_followup_reason,
            last_followup_tier=excluded.last_followup_tier
        """,
        (
            session["session_id"],
            session["lead_id"],
            json.dumps(session["messages"]),
            session["reason_to_query"],
            session["live_concern"],
            int(session["handed_off"]),
            session["handoff_reason"],
            int(session["ended"]),
            session["end_reason"],
            session["summary"],
            session["summary_generated_at"],
            session["created_at"],
            session["last_activity_at"],
            int(session["followup_pending"]),
            session["followup_count"],
            session["last_followup_at"],
            session["stated_followup_at"],
            session["stated_followup_reason"],
            session["last_followup_tier"],
        ),
    )
    conn.commit()
    return session


def end_session(conn, session, end_reason, now=None):
    """System-driven close (e.g. idle_timeout), as opposed to a tool-driven end_conversation call.
    Bypasses tools.py's END_REASONS enum on purpose -- that enum governs what the model may pass
    to the end_conversation tool, not the reasons the system itself can close a session for."""
    session["ended"] = True
    session["end_reason"] = end_reason
    save_session(conn, session)
    return session


def get_all_open_sessions(conn):
    """Job A's input: every session not yet ended, for the staleness sweep."""
    rows = conn.execute("SELECT * FROM sessions WHERE ended = 0").fetchall()
    return [_row_to_session(r) for r in rows]


def get_followup_candidate_sessions(conn):
    """Job B's coarse candidate query (plain SQL, no model call) -- the cheap, unambiguous part of
    eligibility. triggers.py applies the Tier 1 / Tier 2 timing logic on top of this."""
    rows = conn.execute(
        "SELECT * FROM sessions WHERE ended = 0 AND followup_pending = 0 AND followup_count < 3"
    ).fetchall()
    return [_row_to_session(r) for r in rows]


def claim_followup_slot(conn, session_id):
    """Atomically claims a session for follow-up generation: sets followup_pending=1 only if it is
    currently 0, in a single UPDATE, and reports whether THIS call won the claim via rowcount. This
    is the real idempotency guard -- a plain read-then-write in Python has a race window between
    the two steps that a second concurrent scheduler run could land in; this doesn't."""
    cur = conn.execute(
        "UPDATE sessions SET followup_pending = 1 WHERE session_id = ? AND followup_pending = 0",
        (session_id,),
    )
    conn.commit()
    return cur.rowcount == 1


def shift_session_activity(conn, session_id, hours=0):
    """Test-only affordance: moves a session's last_activity_at backward by `hours` (float, can be
    fractional for sub-hour gaps), so REENGAGE_OPEN's gap threshold, REENGAGE_NEW, and staleness
    can all be exercised without waiting in real time. Not used by any product code path."""
    session = get_session(conn, session_id)
    if session is None:
        return None
    current = parse_ts(session["last_activity_at"])
    shifted = current - timedelta(hours=hours)
    conn.execute(
        "UPDATE sessions SET last_activity_at = ? WHERE session_id = ?",
        (shifted.isoformat(), session_id),
    )
    conn.commit()
    return get_session(conn, session_id)
