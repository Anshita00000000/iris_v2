"""Follow-up generation and send: same response engine, same persona, same clinic config as an
ordinary turn -- a follow-up is the same counsellor, not a different voice. The only difference is
what's fed in: a brief (trigger reason, session summary, recent turns, follow-up history) instead
of a fresh inbound message, and the <followup_brief>/<followup> prompt blocks instead of the
OPEN/REENGAGE_* ones.

Owns the idempotency guarantee end to end: claim the followup_pending slot atomically, generate,
and persist -- releasing the slot on both success and failure so a session never gets silently
stranded pending=true forever. See store.claim_followup_slot for the actual atomicity mechanism.
"""
import json

from google.genai import types

import config
import engine
import llm_client
import prompt as prompt_mod
import store
import summarizer
import tools
import triggers

RECENT_TURNS_IN_BRIEF = 4


def _followup_messages(session):
    """Every message this session has sent as a follow-up (kind == 'followup'), in order. Derived
    straight from message content -- no separate counter to keep in sync, and self-describing for
    anyone reading the raw session JSON later."""
    return [m for m in session["messages"] if m.get("kind") == "followup"]


def _build_brief(conn, session, tier_reason, now):
    summary = summarizer.get_or_refresh_summary(conn, session, now)
    summary_text = summary or "(no summary yet -- this session is still fairly recent)"

    recent = session["messages"][-RECENT_TURNS_IN_BRIEF:]
    if recent:
        recent_text = "\n".join(
            f"[{engine._format_ts(m['timestamp'])}] {'You' if m['role'] == 'assistant' else 'Lead'}: {m['text']}"
            for m in recent
        )
    else:
        recent_text = "(no messages yet)"

    prior_followups = _followup_messages(session)
    if not prior_followups:
        followup_history_text = "No follow-ups sent yet on this session."
    else:
        lines = [f"{len(prior_followups)} follow-up(s) already sent on this session:"]
        for i, m in enumerate(prior_followups, 1):
            lines.append(f"- Follow-up {i} [{engine._format_ts(m['timestamp'])}]: {m['text']}")
        followup_history_text = "\n".join(lines)

    return (
        f"TRIGGER: {tier_reason}\n\n"
        f"SESSION SUMMARY: {summary_text}\n\n"
        f"RECENT MESSAGES (last {len(recent)}):\n{recent_text}\n\n"
        f"FOLLOW-UP HISTORY: {followup_history_text}"
    )


def _generate_followup_text(conn, session, clinic_config, tier_reason, now):
    brief = _build_brief(conn, session, tier_reason, now)
    system_prompt = prompt_mod.build_system_prompt(clinic_config, followup_brief=brief)

    history = session["messages"][-engine.MAX_HISTORY_MESSAGES:]
    contents = [engine._to_content(m) for m in history]
    # There's no new inbound message to respond to (that's the whole premise of a follow-up), so
    # `contents` would otherwise end on a "model" turn. Same fix as the OPEN turn's empty-contents
    # case: a synthetic, never-persisted trigger turn so the API gets a well-formed request and the
    # model has an explicit cue to act now rather than continuing its own last message.
    contents.append(
        types.Content(role="user", parts=[types.Part(text="(system: generate your follow-up now, per the brief and instructions above)")])
    )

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

    engine._log_turn(
        session["lead_id"], clinic_config["clinic_id"], session["session_id"], "FOLLOWUP",
        system_prompt, contents, response, reply_text, tool_calls,
    )
    return reply_text, tool_calls


def send_followup(conn, session_id, tier, tier_reason, now):
    """Generates and sends exactly one follow-up for the session identified by session_id.

    Re-fetches the session itself rather than trusting a caller-passed dict that might be stale by
    the time this runs, and claims the followup_pending slot via a single atomic UPDATE (see
    store.claim_followup_slot) before doing anything else -- the real idempotency guarantee, safe
    even against a second concurrent scheduler run, unlike a read-then-write in Python which has a
    race window between the two steps.

    Returns {"reply": str, "tool_calls": list} on success, or None if the slot couldn't be claimed
    (already in progress / lost a race) or the session no longer exists.
    """
    if not store.claim_followup_slot(conn, session_id):
        return None

    session = store.get_session(conn, session_id)
    if session is None:
        return None

    try:
        lead = store.get_lead(conn, session["lead_id"])
        clinic_config = config.load_clinic(lead["clinic_id"])
        reply_text, tool_calls = _generate_followup_text(conn, session, clinic_config, tier_reason, now)
    except Exception:
        session["followup_pending"] = False
        store.save_session(conn, session)
        raise

    store.append_message(session, "assistant", reply_text, now=now.isoformat(), kind="followup")
    session["followup_pending"] = False
    session["followup_count"] += 1
    session["last_followup_at"] = now.isoformat()
    session["last_followup_tier"] = tier
    if tier == triggers.TIER_STATED:
        session["stated_followup_at"] = None
        session["stated_followup_reason"] = None
    store.update_derived_fields(session, now, tool_calls)
    store.save_session(conn, session)
    return {"reply": reply_text, "tool_calls": tool_calls}
