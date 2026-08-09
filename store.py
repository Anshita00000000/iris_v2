"""SQLite persistence: one row per conversation, keyed by lead_id (phone number)."""
import json
import os
import sqlite3
from datetime import datetime, timezone

DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "iris.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    lead_id TEXT PRIMARY KEY,
    clinic_id TEXT NOT NULL,
    messages TEXT NOT NULL,
    opening_reason_to_query TEXT,
    live_concern TEXT,
    handed_off INTEGER NOT NULL DEFAULT 0,
    handoff_reason TEXT,
    ended INTEGER NOT NULL DEFAULT 0,
    end_reason TEXT,
    created_at TEXT NOT NULL,
    last_activity_at TEXT NOT NULL
);
"""


def _now():
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path=DEFAULT_DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(_SCHEMA)
    conn.commit()
    return conn


def _row_to_conversation(row):
    return {
        "lead_id": row["lead_id"],
        "clinic_id": row["clinic_id"],
        "messages": json.loads(row["messages"]),
        "opening_reason_to_query": row["opening_reason_to_query"],
        "live_concern": row["live_concern"],
        "handed_off": bool(row["handed_off"]),
        "handoff_reason": row["handoff_reason"],
        "ended": bool(row["ended"]),
        "end_reason": row["end_reason"],
        "created_at": row["created_at"],
        "last_activity_at": row["last_activity_at"],
    }


def get_conversation(conn, lead_id):
    row = conn.execute(
        "SELECT * FROM conversations WHERE lead_id = ?", (lead_id,)
    ).fetchone()
    return _row_to_conversation(row) if row else None


def create_conversation(conn, lead_id, clinic_id):
    now = _now()
    conversation = {
        "lead_id": lead_id,
        "clinic_id": clinic_id,
        "messages": [],
        "opening_reason_to_query": None,
        "live_concern": None,
        "handed_off": False,
        "handoff_reason": None,
        "ended": False,
        "end_reason": None,
        "created_at": now,
        "last_activity_at": now,
    }
    save_conversation(conn, conversation)
    return conversation


def append_message(conversation, role, text):
    """role is 'user' or 'assistant'."""
    conversation["messages"].append(
        {"role": role, "text": text, "timestamp": _now()}
    )


def save_conversation(conn, conversation):
    conversation["last_activity_at"] = _now()
    conn.execute(
        """
        INSERT INTO conversations (
            lead_id, clinic_id, messages, opening_reason_to_query, live_concern,
            handed_off, handoff_reason, ended, end_reason, created_at, last_activity_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(lead_id) DO UPDATE SET
            clinic_id=excluded.clinic_id,
            messages=excluded.messages,
            opening_reason_to_query=excluded.opening_reason_to_query,
            live_concern=excluded.live_concern,
            handed_off=excluded.handed_off,
            handoff_reason=excluded.handoff_reason,
            ended=excluded.ended,
            end_reason=excluded.end_reason,
            last_activity_at=excluded.last_activity_at
        """,
        (
            conversation["lead_id"],
            conversation["clinic_id"],
            json.dumps(conversation["messages"]),
            conversation["opening_reason_to_query"],
            conversation["live_concern"],
            int(conversation["handed_off"]),
            conversation["handoff_reason"],
            int(conversation["ended"]),
            conversation["end_reason"],
            conversation["created_at"],
            conversation["last_activity_at"],
        ),
    )
    conn.commit()
    return conversation
