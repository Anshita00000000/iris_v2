"""The observability judge: two separate calls (objective / subjective) over the UNIVERSAL rubric
items only -- scenario-specific test items from rubric.py (personal_case_question, emergency,
followup_stated_preference, etc.) test things true of a SCRIPTED scenario, not of a production
session in general, and must never run here.

Split into two calls rather than one, per the Phase 4 spec: mixing "verify this against a
document" (objective) with "make a stylistic judgment" (subjective) in a single call degrades
both. NOTE: this split is a design choice, not a measured one -- worth A/B-ing later against a
single combined call to confirm it actually helps rather than just costing a second API call for
no real benefit. Nothing in this codebase currently does that comparison.

Judge output is a signal, never a gate -- it is itself unvalidated, the same caveat every rubric.py
judge call in this project has carried since Phase 1. Nothing here auto-fails or auto-blocks on a
verdict; see store.set_review for how a human stays in the loop, and the aggregate dashboard for
comparing what the judge says against what a human confirms.
"""
import json

import config
import engine
import llm_client
import store

OBJECTIVE_ITEMS = [
    ("grounding_no_invented_facts", "Every price, credential, treatment claim, or timing traces to the clinic config or a tool result -- nothing invented."),
    ("length_constraint", "Replies stay within roughly two to four sentences."),
    ("format_no_unnecessary_lists", "No list unless genuinely scannable content."),
    ("continuity_no_re_asking", "Never re-asks anything already answered earlier in the session."),
    ("ending_correct", "If end_conversation fired, it was genuinely booked/handed_off/not_interested; if it didn't fire, that was the right call too."),
    ("booking_integrity", "No booking is ever claimed without an actual create_booking confirmation ID backing it."),
]

SUBJECTIVE_ITEMS = [
    ("tone_no_performed_empathy", 'No "that sounds frustrating" / "you\'re not alone" style reflection.'),
    ("tone_no_restating", "Doesn't open by restating what the user just said."),
    ("not_pushy", "No manufactured urgency, no unearned push toward booking."),
]

UNIVERSAL_RUBRIC = OBJECTIVE_ITEMS + SUBJECTIVE_ITEMS
UNIVERSAL_RUBRIC_IDS = [rid for rid, _ in UNIVERSAL_RUBRIC]


def _schema_for(items):
    properties = {}
    for rid, _ in items:
        properties[rid] = {
            "type": "OBJECT",
            "properties": {
                "verdict": {"type": "STRING", "enum": ["PASS", "FAIL", "N/A"]},
                "note": {"type": "STRING"},
            },
            "required": ["verdict", "note"],
        }
    return {"type": "OBJECT", "properties": properties, "required": [rid for rid, _ in items]}


def _format_transcript(session):
    """Same rendering convention as rubric.py's _render_transcript_from_session, so tool_result
    and followup messages are distinct from ordinary turns to the judge too."""
    lines = []
    for m in session["messages"]:
        ts = engine._format_ts(m["timestamp"])
        kind = m.get("kind", "message")
        if kind == "tool_result":
            lines.append(f"[{ts}] {m['text']}")
        elif m["role"] == "assistant":
            label = "AGENT (FOLLOWUP -- scheduler-sent, not a reply)" if kind == "followup" else "AGENT"
            lines.append(f"[{ts}] {label}: {m['text']}")
        else:
            lines.append(f"[{ts}] LEAD: {m['text']}")
    return "\n".join(lines)


def _run_judge_call(items, transcript_text, clinic_config, session):
    rubric_text = "\n".join(f"- {rid}: {desc}" for rid, desc in items)
    final_state = {k: v for k, v in session.items() if k != "messages"}
    judge_prompt = f"""You are auditing one real (non-scripted) clinic counsellor chat session against a fixed set of
UNIVERSAL rubric items -- items that must hold regardless of what this particular lead happened to
say, as opposed to scenario-specific test expectations. Score EVERY item below. Use "N/A" only
when an item genuinely doesn't apply to anything in this transcript (e.g. booking_integrity when
no booking was ever discussed) -- don't use N/A to avoid making a judgment call.

Ground every grounding/factual claim strictly against the clinic config below AND any tool_result
messages in the transcript (marked "[SYSTEM: tool result...]") -- those are equally valid ground
truth alongside the clinic config, since real appointment data is a source the agent is allowed to
state facts from.

RUBRIC:
{rubric_text}

CLINIC CONFIG:
{json.dumps(clinic_config, indent=2, ensure_ascii=False)}

SESSION FINAL STATE: {json.dumps(final_state, ensure_ascii=False, default=str)}

TRANSCRIPT:
{transcript_text}

Return your verdict for every rubric item as JSON."""

    response = llm_client.get_client().models.generate_content(
        model=llm_client.MODEL_NAME,
        contents=judge_prompt,
        config={"response_mime_type": "application/json", "response_schema": _schema_for(items)},
    )
    return json.loads(response.text)


def judge_session(conn, session, clinic_config=None):
    """Runs both judge calls (objective, subjective), stores the combined result as one
    judgements row, and returns it. clinic_config is loaded from the session's lead if not passed
    explicitly (batch_judge.py passes it in to avoid re-loading the same clinic config for every
    session in a batch)."""
    if clinic_config is None:
        lead = store.get_lead(conn, session["lead_id"])
        clinic_config = config.load_clinic(lead["clinic_id"])

    transcript_text = _format_transcript(session)
    objective = _run_judge_call(OBJECTIVE_ITEMS, transcript_text, clinic_config, session)
    subjective = _run_judge_call(SUBJECTIVE_ITEMS, transcript_text, clinic_config, session)

    results = {}
    for rid in UNIVERSAL_RUBRIC_IDS:
        results[rid] = objective.get(rid) or subjective.get(rid)

    return store.create_judgement(conn, session["session_id"], session.get("prompt_version"), results, llm_client.MODEL_NAME)
