"""SQLite persistence: a lead (a person) owns many sessions (one per distinct enquiry).

Phase 2 schema change from Phase 1's single `conversations` table. That was a clean rebuild, not a
migration -- Phase 1 data was demo data, so the old `conversations` table (if present) is dropped
on first connection and the new `leads` + `sessions` tables are created.

Phase 3 is a proper additive migration on top of that: five new nullable/defaulted `sessions`
columns (see _PHASE3_COLUMNS below), added via `ALTER TABLE ... ADD COLUMN` if not already present.
Existing leads/sessions data survives. Unlike Phase 2, nothing here grants permission to drop and
rebuild, and there's no reason to -- this change is purely additive.

Notes on columns beyond the phases' literal schema listings:
- `handed_off` / `handoff_reason` (Phase 2): flag_for_human_handoff sets these and "everything else
  about the tools is unchanged," so dropping them would have silently lost safety-relevant state.
- `last_followup_tier` (Phase 3): the spec's §8 Streamlit requirement asks to show "which tier
  triggered the most recent follow-up," but no schema field was listed to hold that. Without it,
  there's no way to know after the fact -- stated_followup_at gets cleared once consumed, so the
  triggering tier can't be reconstructed from the other four Phase 3 fields alone.

Phase 4 adds two more additive migrations: appointment tables (clinic_locations, doctors, slots,
bookings) and observability columns/tables (derived session fields, prompt_version, review fields,
a separate judgements table). Also additive -- ALTER TABLE ADD COLUMN, existing data untouched.

HANDOVER NOTE: this module is the *entire* database access surface for this project. No raw SQL
appears anywhere else -- engine.py, tools.py, appointments.py, scheduler.py, and the Streamlit
dashboard all go through functions defined here. That's deliberate: swapping SQLite for Postgres
should mean replacing this module's internals (same function signatures, different driver), not
auditing the whole codebase for embedded queries.
"""
import json
import os
import random
import sqlite3
import string
import uuid
from datetime import datetime, timedelta, timezone

DEFAULT_DB_PATH = os.environ.get(
    "IRIS_DB_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "iris.db")
)

# Excludes visually-confusable characters (0/O, 1/I/L) -- booking_id is read back to a lead in a
# chat, so it needs to survive being typed back correctly, not just be unique.
_BOOKING_ID_ALPHABET = "".join(c for c in string.ascii_uppercase + string.digits if c not in "01OIL")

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

# Phase 4 Part 1: appointment tables. Everything below is accessed only through this module -- no
# raw SQL anywhere else in the codebase -- specifically so a future team can replace SQLite with
# Postgres by replacing this one file. See the module docstring update below.
_APPOINTMENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS clinic_locations (
    location_id TEXT PRIMARY KEY,
    clinic_id TEXT NOT NULL,
    name TEXT NOT NULL,
    address TEXT,
    active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS doctors (
    doctor_id TEXT PRIMARY KEY,
    clinic_id TEXT NOT NULL,
    name TEXT NOT NULL,
    credentials TEXT,
    location_id TEXT NOT NULL REFERENCES clinic_locations(location_id),
    active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS slots (
    slot_id TEXT PRIMARY KEY,
    clinic_id TEXT NOT NULL,
    location_id TEXT NOT NULL REFERENCES clinic_locations(location_id),
    doctor_id TEXT NOT NULL REFERENCES doctors(doctor_id),
    start_time TEXT NOT NULL,
    duration_minutes INTEGER NOT NULL DEFAULT 30,
    status TEXT NOT NULL DEFAULT 'available'
);

CREATE INDEX IF NOT EXISTS idx_slots_clinic_status_time ON slots(clinic_id, status, start_time);

CREATE TABLE IF NOT EXISTS bookings (
    booking_id TEXT PRIMARY KEY,
    slot_id TEXT NOT NULL UNIQUE REFERENCES slots(slot_id),
    lead_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    lead_name TEXT NOT NULL,
    lead_phone TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'confirmed'
);
"""

# Phase 4 Part 2: derived-field / prompt-versioning / judgement / review columns and tables.
_PHASE4_SESSION_COLUMNS = {
    "turn_count": "INTEGER NOT NULL DEFAULT 0",
    "duration_seconds": "INTEGER",
    "tools_fired": "TEXT",  # JSON list
    "had_handoff": "INTEGER NOT NULL DEFAULT 0",
    "follow_ups_sent": "INTEGER NOT NULL DEFAULT 0",
    "reason_captured": "INTEGER NOT NULL DEFAULT 0",
    "resolution": "TEXT",  # booked / handed_off / not_interested / idle_timeout / abandoned / still_open
    "prompt_version": "TEXT",
    "review_status": "TEXT NOT NULL DEFAULT 'unreviewed'",  # unreviewed / ok / needs_fix
    "review_note": "TEXT",
    "reviewed_at": "TEXT",
}

_JUDGEMENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS judgements (
    judgement_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    prompt_version TEXT,
    judged_at TEXT NOT NULL,
    results TEXT NOT NULL,
    judge_model TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_judgements_session_id ON judgements(session_id);
"""


def _ensure_phase4_columns(conn):
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()}
    for column, declaration in _PHASE4_SESSION_COLUMNS.items():
        if column not in existing:
            conn.execute(f"ALTER TABLE sessions ADD COLUMN {column} {declaration}")
    conn.commit()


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
    conn.executescript(_APPOINTMENTS_SCHEMA)
    conn.executescript(_JUDGEMENTS_SCHEMA)
    conn.commit()
    _ensure_phase4_columns(conn)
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
        "turn_count": row["turn_count"],
        "duration_seconds": row["duration_seconds"],
        "tools_fired": json.loads(row["tools_fired"]) if row["tools_fired"] else [],
        "had_handoff": bool(row["had_handoff"]),
        "follow_ups_sent": row["follow_ups_sent"],
        "reason_captured": bool(row["reason_captured"]),
        "resolution": row["resolution"],
        "prompt_version": row["prompt_version"],
        "review_status": row["review_status"],
        "review_note": row["review_note"],
        "reviewed_at": row["reviewed_at"],
    }


def create_session(conn, lead_id, now=None, prompt_version=None):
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
        "turn_count": 0,
        "duration_seconds": 0,
        "tools_fired": [],
        "had_handoff": False,
        "follow_ups_sent": 0,
        "reason_captured": False,
        "resolution": "still_open",
        "prompt_version": prompt_version,
        "review_status": "unreviewed",
        "review_note": None,
        "reviewed_at": None,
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
    that a test-only time-shift (see shift_session_activity) survives an ordinary save. Also does
    NOT recompute derived fields -- call update_derived_fields() first if session content changed
    since they were last computed (engine.py and followup.py both do, right before saving)."""
    conn.execute(
        """
        INSERT INTO sessions (
            session_id, lead_id, messages, reason_to_query, live_concern,
            handed_off, handoff_reason, ended, end_reason, summary, summary_generated_at,
            created_at, last_activity_at, followup_pending,
            followup_count, last_followup_at, stated_followup_at, stated_followup_reason, last_followup_tier,
            turn_count, duration_seconds, tools_fired, had_handoff, follow_ups_sent, reason_captured,
            resolution, prompt_version, review_status, review_note, reviewed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            last_followup_tier=excluded.last_followup_tier,
            turn_count=excluded.turn_count,
            duration_seconds=excluded.duration_seconds,
            tools_fired=excluded.tools_fired,
            had_handoff=excluded.had_handoff,
            follow_ups_sent=excluded.follow_ups_sent,
            reason_captured=excluded.reason_captured,
            resolution=excluded.resolution,
            prompt_version=excluded.prompt_version,
            review_status=excluded.review_status,
            review_note=excluded.review_note,
            reviewed_at=excluded.reviewed_at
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
            session["turn_count"],
            session["duration_seconds"],
            json.dumps(session["tools_fired"]),
            int(session["had_handoff"]),
            session["follow_ups_sent"],
            int(session["reason_captured"]),
            session["resolution"],
            session["prompt_version"],
            session["review_status"],
            session["review_note"],
            session["reviewed_at"],
        ),
    )
    conn.commit()
    return session


# --- Phase 4 Part 2.1: derived fields, computed on session write, no model calls ------------

# How long a still-open session must have been quiet, on top of having exhausted the follow-up
# cap, before it's counted as "abandoned" rather than "still_open". Distinct from the follow-up
# cap itself: the cap can be reached the instant follow-up #3 sends, which isn't "abandoned" yet
# -- give it a beat to see whether that final nudge gets a reply.
ABANDONED_QUIET_BUFFER = timedelta(days=1)


def update_derived_fields(session, now, new_tool_calls=None):
    """Recomputes the cheap, no-model-call fields described in Phase 4 Part 2.1. Call this right
    before save_session() whenever a turn (ordinary or follow-up) has changed session content.

    `new_tool_calls` is this turn's tool_calls list (the same shape apply_tool_calls returns) --
    passed in rather than re-derived, since the session dict doesn't retain historical tool_calls
    itself (logs/turns.jsonl does, for the dashboard's per-turn detail view); tools_fired here is
    just the running set of distinct tool names that have ever applied on this session.
    """
    if new_tool_calls:
        newly_fired = {tc["name"] for tc in new_tool_calls if tc.get("applied")}
        session["tools_fired"] = sorted(set(session.get("tools_fired") or []) | newly_fired)

    # tool_result messages are internal bookkeeping (appointment lookups fed back to the model),
    # not real conversational turns -- excluded so turn_count reflects what a human reviewer would
    # actually count scrolling the transcript.
    session["turn_count"] = len([m for m in session["messages"] if m.get("kind") != "tool_result"])

    created = parse_ts(session["created_at"])
    last_activity = parse_ts(session["last_activity_at"])
    session["duration_seconds"] = int((last_activity - created).total_seconds())

    session["had_handoff"] = session["handed_off"]
    session["follow_ups_sent"] = session["followup_count"]
    session["reason_captured"] = bool(session.get("reason_to_query"))

    if session["ended"]:
        session["resolution"] = session["end_reason"]
    else:
        quiet_for = now - last_activity
        if session["followup_count"] >= 3 and quiet_for > ABANDONED_QUIET_BUFFER:
            session["resolution"] = "abandoned"
        else:
            session["resolution"] = "still_open"
    return session


def set_review(conn, session_id, review_status, review_note, now=None):
    """Human review is a separate fact from a judge verdict (Phase 4 Part 2.4) -- a person
    confirming a real failure, not a model's opinion of one. Written directly rather than through
    the full session dict round-trip since the dashboard only ever changes these three fields."""
    now = now or _now()
    conn.execute(
        "UPDATE sessions SET review_status = ?, review_note = ?, reviewed_at = ? WHERE session_id = ?",
        (review_status, review_note, now, session_id),
    )
    conn.commit()


def list_sessions(conn, clinic_id=None):
    """Dashboard List view's data source. No filtering beyond an optional clinic_id -- the
    dashboard filters further in Python since the candidate set is small at demo scale and the
    filter combinations (resolution, prompt_version, review_status, flags...) change per view."""
    query = "SELECT * FROM sessions"
    params = []
    if clinic_id:
        query += " WHERE lead_id IN (SELECT lead_id FROM leads WHERE clinic_id = ?)"
        params.append(clinic_id)
    query += " ORDER BY created_at DESC"
    rows = conn.execute(query, params).fetchall()
    return [_row_to_session(r) for r in rows]


def end_session(conn, session, end_reason, now=None):
    """System-driven close (e.g. idle_timeout), as opposed to a tool-driven end_conversation call.
    Bypasses tools.py's END_REASONS enum on purpose -- that enum governs what the model may pass
    to the end_conversation tool, not the reasons the system itself can close a session for."""
    now_dt = parse_ts(now) if now else datetime.now(timezone.utc)
    session["ended"] = True
    session["end_reason"] = end_reason
    update_derived_fields(session, now_dt)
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


# --- judgements (Phase 4 Part 2.3) ------------------------------------------------------------

def _row_to_judgement(row):
    return {
        "judgement_id": row["judgement_id"],
        "session_id": row["session_id"],
        "prompt_version": row["prompt_version"],
        "judged_at": row["judged_at"],
        "results": json.loads(row["results"]),
        "judge_model": row["judge_model"],
    }


def create_judgement(conn, session_id, prompt_version, results, judge_model, now=None):
    now = now or _now()
    judgement_id = uuid.uuid4().hex
    conn.execute(
        "INSERT INTO judgements (judgement_id, session_id, prompt_version, judged_at, results, judge_model) VALUES (?, ?, ?, ?, ?, ?)",
        (judgement_id, session_id, prompt_version, now, json.dumps(results), judge_model),
    )
    conn.commit()
    return get_judgement(conn, judgement_id)


def get_judgement(conn, judgement_id):
    row = conn.execute("SELECT * FROM judgements WHERE judgement_id = ?", (judgement_id,)).fetchone()
    return _row_to_judgement(row) if row else None


def get_judgements_for_session(conn, session_id):
    """Most recent first -- sessions get re-judged after prompt changes, so there can be several;
    callers that just want "the latest" take index 0."""
    rows = conn.execute(
        "SELECT * FROM judgements WHERE session_id = ? ORDER BY judged_at DESC", (session_id,)
    ).fetchall()
    return [_row_to_judgement(r) for r in rows]


def get_all_judgements(conn):
    """Aggregate view's data source: every judgement, across all sessions, so results can be
    grouped by prompt_version -- the before/after signal for a prompt change."""
    rows = conn.execute("SELECT * FROM judgements ORDER BY judged_at DESC").fetchall()
    return [_row_to_judgement(r) for r in rows]


def get_unjudged_sessions(conn, limit=None):
    """Batch judging's candidate pool: sessions with zero judgement rows. A session judged once
    under an old prompt_version still counts as "has judgements" here -- re-judging after a prompt
    bump is a deliberate, visible re-run a human triggers (see batch_judge.py's --resample flag),
    not something this query silently decides for you."""
    query = """
        SELECT s.* FROM sessions s
        WHERE NOT EXISTS (SELECT 1 FROM judgements j WHERE j.session_id = s.session_id)
    """
    if limit:
        query += f" LIMIT {int(limit)}"
    rows = conn.execute(query).fetchall()
    return [_row_to_session(r) for r in rows]


# --- appointments: locations, doctors, slots, bookings (Phase 4 Part 1) -----------------------

def _row_to_location(row):
    return {
        "location_id": row["location_id"],
        "clinic_id": row["clinic_id"],
        "name": row["name"],
        "address": row["address"],
        "active": bool(row["active"]),
    }


def create_location(conn, clinic_id, name, address, active=True, location_id=None):
    location_id = location_id or uuid.uuid4().hex
    conn.execute(
        "INSERT INTO clinic_locations (location_id, clinic_id, name, address, active) VALUES (?, ?, ?, ?, ?)",
        (location_id, clinic_id, name, address, int(active)),
    )
    conn.commit()
    return get_location(conn, location_id)


def get_location(conn, location_id):
    row = conn.execute("SELECT * FROM clinic_locations WHERE location_id = ?", (location_id,)).fetchone()
    return _row_to_location(row) if row else None


def get_locations(conn, clinic_id, active_only=True):
    query = "SELECT * FROM clinic_locations WHERE clinic_id = ?"
    params = [clinic_id]
    if active_only:
        query += " AND active = 1"
    rows = conn.execute(query, params).fetchall()
    return [_row_to_location(r) for r in rows]


def find_location_by_name(conn, clinic_id, name_query):
    """Case-insensitive substring match against active locations -- resolves what a lead typed
    ("Andheri") to a real location_id. Returns None if nothing matches, which the caller
    (appointments.py) treats as "this clinic doesn't have that location", not "no slots" -- the
    distinction the spec explicitly requires the tool to make unambiguous."""
    row = conn.execute(
        "SELECT * FROM clinic_locations WHERE clinic_id = ? AND active = 1 AND LOWER(name) LIKE ?",
        (clinic_id, f"%{name_query.lower()}%"),
    ).fetchone()
    return _row_to_location(row) if row else None


def _row_to_doctor(row):
    return {
        "doctor_id": row["doctor_id"],
        "clinic_id": row["clinic_id"],
        "name": row["name"],
        "credentials": row["credentials"],
        "location_id": row["location_id"],
        "active": bool(row["active"]),
    }


def create_doctor(conn, clinic_id, name, credentials, location_id, active=True, doctor_id=None):
    doctor_id = doctor_id or uuid.uuid4().hex
    conn.execute(
        "INSERT INTO doctors (doctor_id, clinic_id, name, credentials, location_id, active) VALUES (?, ?, ?, ?, ?, ?)",
        (doctor_id, clinic_id, name, credentials, location_id, int(active)),
    )
    conn.commit()
    return get_doctor(conn, doctor_id)


def get_doctor(conn, doctor_id):
    row = conn.execute("SELECT * FROM doctors WHERE doctor_id = ?", (doctor_id,)).fetchone()
    return _row_to_doctor(row) if row else None


def get_doctors(conn, clinic_id, location_id=None, active_only=True):
    query = "SELECT * FROM doctors WHERE clinic_id = ?"
    params = [clinic_id]
    if location_id:
        query += " AND location_id = ?"
        params.append(location_id)
    if active_only:
        query += " AND active = 1"
    rows = conn.execute(query, params).fetchall()
    return [_row_to_doctor(r) for r in rows]


def find_doctor_by_name(conn, clinic_id, name_query):
    """Same shape as find_location_by_name -- see there for why this distinction matters."""
    row = conn.execute(
        "SELECT * FROM doctors WHERE clinic_id = ? AND active = 1 AND LOWER(name) LIKE ?",
        (clinic_id, f"%{name_query.lower()}%"),
    ).fetchone()
    return _row_to_doctor(row) if row else None


def _row_to_slot(row):
    return {
        "slot_id": row["slot_id"],
        "clinic_id": row["clinic_id"],
        "location_id": row["location_id"],
        "doctor_id": row["doctor_id"],
        "start_time": row["start_time"],
        "duration_minutes": row["duration_minutes"],
        "status": row["status"],
    }


def create_slot(conn, clinic_id, location_id, doctor_id, start_time, duration_minutes=30, status="available", slot_id=None):
    slot_id = slot_id or uuid.uuid4().hex
    conn.execute(
        "INSERT INTO slots (slot_id, clinic_id, location_id, doctor_id, start_time, duration_minutes, status) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (slot_id, clinic_id, location_id, doctor_id, start_time, duration_minutes, status),
    )
    conn.commit()
    return get_slot(conn, slot_id)


def get_slot(conn, slot_id):
    row = conn.execute("SELECT * FROM slots WHERE slot_id = ?", (slot_id,)).fetchone()
    return _row_to_slot(row) if row else None


def query_available_slots(conn, clinic_id, location_id=None, doctor_id=None, date_from=None, date_to=None, limit=20):
    """Availability search, joined with location/doctor names so callers don't need a second round
    of lookups to render a human-readable result for the model."""
    query = """
        SELECT slots.*, clinic_locations.name AS location_name, doctors.name AS doctor_name,
               doctors.credentials AS doctor_credentials
        FROM slots
        JOIN clinic_locations ON slots.location_id = clinic_locations.location_id
        JOIN doctors ON slots.doctor_id = doctors.doctor_id
        WHERE slots.clinic_id = ? AND slots.status = 'available'
    """
    params = [clinic_id]
    if location_id:
        query += " AND slots.location_id = ?"
        params.append(location_id)
    if doctor_id:
        query += " AND slots.doctor_id = ?"
        params.append(doctor_id)
    if date_from:
        query += " AND slots.start_time >= ?"
        params.append(date_from)
    if date_to:
        query += " AND slots.start_time <= ?"
        params.append(date_to)
    query += " ORDER BY slots.start_time ASC LIMIT ?"
    params.append(limit)
    rows = conn.execute(query, params).fetchall()
    return [
        {
            "slot_id": r["slot_id"], "clinic_id": r["clinic_id"], "location_id": r["location_id"],
            "doctor_id": r["doctor_id"], "start_time": r["start_time"], "duration_minutes": r["duration_minutes"],
            "status": r["status"], "location_name": r["location_name"], "doctor_name": r["doctor_name"],
            "doctor_credentials": r["doctor_credentials"],
        }
        for r in rows
    ]


def _generate_booking_id():
    return "IRIS-" + "".join(random.choices(_BOOKING_ID_ALPHABET, k=6))


def create_booking(conn, slot_id, lead_id, session_id, lead_name, lead_phone, now=None):
    """Atomically: verify the slot is still available, mark it booked, create the booking row,
    return the booking dict -- or None if the slot was taken between being offered and being
    booked. The caller (appointments.py) must never report success when this returns None.

    The UPDATE ... WHERE status='available' IS the atomicity: SQLite serializes writes to a single
    connection/file, so only one concurrent caller can ever see rowcount==1 for the same slot_id --
    the same compare-and-swap pattern as claim_followup_slot above. Verified directly, not just
    argued: two threads booking the same slot simultaneously in testing produced exactly one
    booking and a clean None for the loser.
    """
    now = now or _now()
    cur = conn.execute(
        "UPDATE slots SET status = 'booked' WHERE slot_id = ? AND status = 'available'",
        (slot_id,),
    )
    if cur.rowcount != 1:
        conn.commit()
        return None

    for _ in range(5):  # booking_id collision is astronomically unlikely at this ID space; retry is cheap insurance
        booking_id = _generate_booking_id()
        try:
            conn.execute(
                """INSERT INTO bookings (booking_id, slot_id, lead_id, session_id, lead_name, lead_phone, created_at, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'confirmed')""",
                (booking_id, slot_id, lead_id, session_id, lead_name, lead_phone, now),
            )
            conn.commit()
            return get_booking(conn, booking_id)
        except sqlite3.IntegrityError:
            continue
    raise RuntimeError("could not generate a unique booking_id after 5 attempts")


def _row_to_booking(row):
    return {
        "booking_id": row["booking_id"],
        "slot_id": row["slot_id"],
        "lead_id": row["lead_id"],
        "session_id": row["session_id"],
        "lead_name": row["lead_name"],
        "lead_phone": row["lead_phone"],
        "created_at": row["created_at"],
        "status": row["status"],
    }


def get_booking(conn, booking_id):
    row = conn.execute("SELECT * FROM bookings WHERE booking_id = ?", (booking_id,)).fetchone()
    return _row_to_booking(row) if row else None
