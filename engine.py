"""The response engine: one Gemini call per turn, tool execution, persistence, and logging.

Deliberately not a framework -- this is the entire orchestration loop. A turn is: resolve routing
(OPEN / REENGAGE_OPEN / REENGAGE_NEW), build the system prompt + capped, timestamp-rendered
history (+ prior-session context on REENGAGE_NEW), make exactly one generate_content call with the
tools enabled, apply any tool calls to session state, persist, log, return.
"""
import json
import os
import uuid
from datetime import datetime, timedelta, timezone

from google.genai import types

import config
import llm_client
import prompt as prompt_mod
import routing
import store
import summarizer
import tools

MAX_HISTORY_MESSAGES = 30  # safety net against unbounded context growth, not a compression system
MAX_PRIOR_SESSIONS_FOR_CONTEXT = 3

# How long since the lead's last message before a REENGAGE_OPEN reply may briefly acknowledge the
# gap. Under this, it's treated as an ordinary next turn -- no gap-note block is appended.
REENGAGE_ACKNOWLEDGE_THRESHOLD = timedelta(hours=18)

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
LOG_PATH = os.path.join(LOG_DIR, "turns.jsonl")


def _format_ts(iso_str):
    """'Jan 12, 3:14pm' -- rendered in UTC; there's no per-clinic timezone concept in this phase."""
    dt = store.parse_ts(iso_str)
    time_str = dt.strftime("%I:%M%p").lstrip("0").lower()
    return f"{dt.strftime('%b')} {dt.day}, {time_str}"


def _format_date(iso_str):
    """'Jan 12' -- used for the coarser prior-session context block, not per-message history."""
    dt = store.parse_ts(iso_str)
    return f"{dt.strftime('%b')} {dt.day}"


def _to_content(message):
    role = "model" if message["role"] == "assistant" else "user"
    label = "You" if message["role"] == "assistant" else "Lead"
    text = f"[{_format_ts(message['timestamp'])}] {label}: {message['text']}"
    return types.Content(role=role, parts=[types.Part(text=text)])


def _build_prior_context(conn, prior_sessions, now):
    """Assembles the REENGAGE_NEW '<earlier_contact>' block from up to MAX_PRIOR_SESSIONS_FOR_CONTEXT
    prior sessions, most recent first. Uses each session's stored summary if it has one; falls back
    to reason_to_query + end_reason if the session is too recent to have been summarized yet
    (get_or_refresh_summary returns None rather than forcing a summary of a session that might
    still look "live" from a scheduling point of view -- see summarizer.py)."""
    if not prior_sessions:
        return ""
    lines = ["Earlier contact with this person:"]
    for session in prior_sessions:
        date_str = _format_date(session["created_at"])
        summary_text = summarizer.get_or_refresh_summary(conn, session, now)
        description = summary_text or session.get("reason_to_query") or "(no details captured)"
        end_reason = session.get("end_reason") or "unknown"
        lines.append(f"- [{date_str}] {description} (ended: {end_reason})")
    return "\n".join(lines)


def _log_turn(lead_id, clinic_id, session_id, routing_state, system_prompt, contents_sent, response, reply_text, tool_calls):
    os.makedirs(LOG_DIR, exist_ok=True)
    try:
        raw_response = response.model_dump(mode="json")
    except Exception:
        raw_response = str(response)
    entry = {
        "turn_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "lead_id": lead_id,
        "clinic_id": clinic_id,
        "session_id": session_id,
        "routing_state": routing_state,
        "model": llm_client.MODEL_NAME,
        "system_prompt": system_prompt,
        "history_sent": [
            {"role": c.role, "text": "".join(p.text or "" for p in c.parts)}
            for c in contents_sent
        ],
        "reply_text": reply_text,
        "tool_calls": tool_calls,
        "raw_response": raw_response,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def send_turn(lead_id, clinic_id, user_text=None, db_path=None, now=None):
    """Runs one turn for a lead. user_text=None triggers the proactive opening -- only meaningful
    for a genuinely new lead (routing.OPEN); otherwise it's the lead's message. `now` is injectable
    (defaults to real time) so callers -- the rubric harness, in particular -- can simulate gaps
    and staleness without waiting in real time.

    Returns {reply, tool_calls, session, lead, routing_state}."""
    now = now or datetime.now(timezone.utc)
    conn = store.get_connection(db_path) if db_path else store.get_connection()
    try:
        lead, session, routing_state = routing.resolve(conn, lead_id, clinic_id, now)

        is_first_turn = routing_state == routing.OPEN and user_text is None

        gap_since_last_message = None
        if routing_state == routing.REENGAGE_OPEN:
            gap_since_last_message = now - store.parse_ts(session["last_activity_at"])

        if user_text is not None:
            store.append_message(session, "user", user_text, now=now.isoformat())
            # Any inbound message cancels a pending follow-up -- the lead is back on their own,
            # so a Phase 3 follow-up firing later into this now-active session would be redundant.
            session["followup_pending"] = False

        clinic_config = config.load_clinic(clinic_id)

        reengage_new_context = None
        if routing_state == routing.REENGAGE_NEW:
            prior_sessions = store.get_prior_sessions(
                conn, lead_id, exclude_session_id=session["session_id"], limit=MAX_PRIOR_SESSIONS_FOR_CONTEXT
            )
            reengage_new_context = _build_prior_context(conn, prior_sessions, now)

        reengage_gap_note = (
            routing_state == routing.REENGAGE_OPEN
            and gap_since_last_message is not None
            and gap_since_last_message > REENGAGE_ACKNOWLEDGE_THRESHOLD
        )

        system_prompt = prompt_mod.build_system_prompt(
            clinic_config,
            is_first_turn=is_first_turn,
            reengage_gap_note=reengage_gap_note,
            reengage_new_context=reengage_new_context,
        )

        history = session["messages"][-MAX_HISTORY_MESSAGES:]
        contents = [_to_content(m) for m in history]
        if not contents:
            # Opening turn: no real messages exist yet, but the API requires non-empty `contents`.
            # This synthetic trigger turn is never persisted as part of the session.
            contents = [types.Content(role="user", parts=[types.Part(text="(begin conversation)")])]

        response = llm_client.get_client().models.generate_content(
            model=llm_client.MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=tools.RESPONSE_SCHEMA,
            ),
        )

        parsed = json.loads(response.text) if response.text else {}
        reply_text = (parsed.get("reply") or "").strip()
        tool_calls = tools.apply_tool_calls(parsed, session, now)

        captured_this_turn = any(
            tc["name"] == "capture_reason_to_query" and tc["applied"] for tc in tool_calls
        )
        if captured_this_turn and not lead.get("first_reason_to_query") and session.get("reason_to_query"):
            lead["first_reason_to_query"] = session["reason_to_query"]
            store.save_lead(conn, lead)

        store.append_message(session, "assistant", reply_text, now=now.isoformat())
        store.save_session(conn, session)

        _log_turn(
            lead_id, clinic_id, session["session_id"], routing_state,
            system_prompt, contents, response, reply_text, tool_calls,
        )

        return {
            "reply": reply_text,
            "tool_calls": tool_calls,
            "session": session,
            "lead": lead,
            "routing_state": routing_state,
        }
    finally:
        conn.close()
