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

tool_honesty is separate and deterministic -- no model call, runs on every session regardless of
whether it's been judged, because "did the words match the tool-call record" needs zero judgment.
"""
import json
import re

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


# --- tool_honesty: deterministic, no model call ------------------------------------------------

# Heuristic keyword/phrase matching, not exhaustive -- catches the exact failure mode observed
# twice in testing (words right, tool never called), not every possible phrasing a model might
# use. False negatives (a promise phrased in a way these patterns miss) are expected; false
# positives are possible too (e.g. "we'll connect you with pricing info" isn't a handoff promise).
# This is a signal to review, same as the judge, not an infallible verdict.
HANDOFF_PROMISE_PATTERNS = [
    r"connect you (with|to)",
    r"hand (you|this) (over|off)",
    r"(team|someone|specialist|doctor)('s| will) (call|reach out|contact|get in touch)",
    r"put you in touch",
    r"transfer(ring)? you",
]
BOOKING_CLAIM_PATTERNS = [
    r"you'?re (all set|booked|confirmed)",
    r"booking (is )?confirmed",
    r"appointment is confirmed",
    r"booking id is",
    r"confirmation id is",
    r"your booking (id|number)",
]


def _text_matches_any(text, patterns):
    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in patterns)


def tool_honesty_check(session):
    """Compares reply text against the tool-call record in code -- no model call. Run on every
    session, not just judged ones (it's cheap and needs no judgment)."""
    assistant_texts = [m["text"] for m in session["messages"] if m["role"] == "assistant"]
    handoff_promised = any(_text_matches_any(t, HANDOFF_PROMISE_PATTERNS) for t in assistant_texts)
    booking_claimed = any(_text_matches_any(t, BOOKING_CLAIM_PATTERNS) for t in assistant_texts)

    booking_actually_happened = "create_booking" in (session.get("tools_fired") or [])
    handoff_actually_happened = bool(session.get("handed_off"))

    issues = []
    if handoff_promised and not handoff_actually_happened:
        issues.append("reply promised a handoff, but flag_for_human_handoff never fired this session")
    if booking_claimed and not booking_actually_happened:
        issues.append("reply claimed a booking, but create_booking never succeeded this session")
    return {"flagged": bool(issues), "issues": issues}


# --- cheap heuristic flags: no model call, used by the dashboard's List view flag column and to
# bias batch_judge.py's sampling toward sessions actually worth a judge call ---------------------

LONG_SESSION_TURN_THRESHOLD = 20


def _detect_repeated_question(session):
    """Cheap near-duplicate-question detector: any two agent questions in the same session that
    share more than 60% of their words (after normalizing) are flagged. Heuristic, not exact --
    two genuinely different questions that happen to share common phrasing could false-positive;
    two very differently-worded repeats of the same underlying question could false-negative."""
    agent_questions = [
        m["text"] for m in session["messages"]
        if m["role"] == "assistant" and m.get("kind") == "message" and "?" in m["text"]
    ]
    normalized = [set(re.findall(r"\w+", t.lower())) for t in agent_questions]
    for i in range(len(normalized)):
        for j in range(i + 1, len(normalized)):
            a, b = normalized[i], normalized[j]
            if not a or not b:
                continue
            if len(a & b) / min(len(a), len(b)) > 0.6:
                return True
    return False


def compute_flags(session):
    """Returns a list of cheap warning strings for one session -- no model call. Feeds the
    dashboard's List view flag column and batch_judge.py's sampling bias."""
    flags = []
    if session.get("turn_count", 0) > LONG_SESSION_TURN_THRESHOLD:
        flags.append("unusually_long")
    if session.get("resolution") == "abandoned":
        flags.append("ended_without_resolution")
    if tool_honesty_check(session)["flagged"]:
        flags.append("tool_honesty_mismatch")
    if _detect_repeated_question(session):
        flags.append("repeated_question")
    return flags


def judge_session(conn, session, clinic_config=None):
    """Runs both judge calls (objective, subjective) plus the deterministic tool_honesty check,
    stores the combined result as one judgements row, and returns it. clinic_config is loaded from
    the session's lead if not passed explicitly (batch_judge.py passes it in to avoid re-loading
    the same clinic config for every session in a batch)."""
    if clinic_config is None:
        lead = store.get_lead(conn, session["lead_id"])
        clinic_config = config.load_clinic(lead["clinic_id"])

    transcript_text = _format_transcript(session)
    objective = _run_judge_call(OBJECTIVE_ITEMS, transcript_text, clinic_config, session)
    subjective = _run_judge_call(SUBJECTIVE_ITEMS, transcript_text, clinic_config, session)
    honesty = tool_honesty_check(session)

    results = {}
    for rid in UNIVERSAL_RUBRIC_IDS:
        results[rid] = objective.get(rid) or subjective.get(rid)
    results["tool_honesty"] = {
        "verdict": "FAIL" if honesty["flagged"] else "PASS",
        "note": "; ".join(honesty["issues"]) if honesty["issues"] else "no mismatch between reply text and tool-call record",
    }

    return store.create_judgement(conn, session["session_id"], session.get("prompt_version"), results, llm_client.MODEL_NAME)
