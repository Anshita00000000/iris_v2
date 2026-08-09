"""SQLite persistence: a lead (a person) owns many sessions (one per distinct enquiry).

Phase 2 schema change from Phase 1's single `conversations` table. This is a clean rebuild, not a
migration -- Phase 1 data is demo data, so on first connection the old `conversations` table (if
present in an existing iris.db) is dropped and the new `leads` + `sessions` tables are created.

Note: the `sessions` schema below carries `handed_off` / `handoff_reason` columns even though the
Phase 2 spec's schema listing didn't enumerate them. Phase 1's flag_for_human_handoff tool sets
those fields and the spec says "everything else about the tools is unchanged," so dropping the
columns would silently lose safety-relevant state that later phases (and this phase's own
rubric/UI) need to read. Treated as a listing omission, not an instruction to remove them.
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


def _now():
    return datetime.now(timezone.utc).isoformat()


def parse_ts(iso_str):
    return datetime.fromisoformat(iso_str)


def get_connection(db_path=DEFAULT_DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    conn.commit()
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


def append_message(session, role, text, now=None):
    """role is 'user' or 'assistant'. Sets last_activity_at -- the only place a session's activity
    timestamp normally moves forward, so save_session() can stay a pure persist (see below) and
    the Streamlit time-travel control can shift last_activity_at without a later save clobbering it."""
    now = now or _now()
    session["messages"].append({"role": role, "text": text, "timestamp": now})
    session["last_activity_at"] = now


def save_session(conn, session):
    """Pure persist -- does NOT touch last_activity_at. append_message() is what advances it, so
    that a test-only time-shift (see shift_session_activity) survives an ordinary save."""
    conn.execute(
        """
        INSERT INTO sessions (
            session_id, lead_id, messages, reason_to_query, live_concern,
            handed_off, handoff_reason, ended, end_reason, summary, summary_generated_at,
            created_at, last_activity_at, followup_pending
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            followup_pending=excluded.followup_pending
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
