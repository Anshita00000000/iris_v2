"""The three tools the response engine can invoke, expressed as optional fields in a structured
JSON response rather than Gemini's native function-calling.

Why not native function calling: empirically, gemini-2.5-flash omits reply text entirely whenever
it emits a native function call (confirmed with and without explicit prompting to include both) --
finish_reason=STOP with a function_call part and no text part. That's incompatible with this
product's requirements: exactly one model call per turn, and a spoken reply on every turn,
including turns where a tool also fires. A JSON response schema with `reply` as a required field
and each tool as an optional object field gets both reliably in one call, and is if anything a
*more* mechanical way to enforce "the tool must actually fire, not just be described in prose" --
see the SAFETY section of the prompt.

Tool-call side effects mutate a session dict in place (see store.py for its shape); engine.py
persists the dict after each turn. The "capture_reason_to_query fires once" rule is enforced here
in code, not left to the prompt alone -- a second call within the same session is a silent no-op.

Phase 2: capture_reason_to_query writes session["reason_to_query"] (once per session, same rule as
before). Propagating that to leads.first_reason_to_query the first time a lead ever captures a
reason is engine.py's job, not this module's -- apply_tool_calls only ever sees one session's dict,
not the lead record.
"""

HANDOFF_REASONS = {"emergency", "crisis", "clinical_judgment_needed", "requested"}
END_REASONS = {"booked", "handed_off", "not_interested"}

TOOL_KEYS = [
    "flag_for_human_handoff",
    "capture_reason_to_query",
    "update_live_concern",
    "end_conversation",
]

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "reply": {
            "type": "STRING",
            "description": "The conversational reply shown to the lead. Always required, even on turns where a tool below also fires.",
        },
        "flag_for_human_handoff": {
            "type": "OBJECT",
            "nullable": True,
            "description": (
                "Set this to hand the conversation off to a human. Use for every emergency, "
                "crisis, explicit request to speak to a person, or genuine clinical-judgment "
                "question a consultation offer wouldn't resolve. Omit entirely if not handing off."
            ),
            "properties": {
                "reason": {"type": "STRING", "enum": sorted(HANDOFF_REASONS)},
            },
            "required": ["reason"],
        },
        "capture_reason_to_query": {
            "type": "OBJECT",
            "nullable": True,
            "description": (
                "Set once per session, the first time you have a meaningful sense of what "
                "brought this lead here -- not on 'hi' or a one-word reply. Omit on every other "
                "turn; setting it again after the first time has no effect."
            ),
            "properties": {
                "text": {"type": "STRING"},
            },
            "required": ["text"],
        },
        "update_live_concern": {
            "type": "OBJECT",
            "nullable": True,
            "description": (
                "Set when the current focus of the conversation shifts meaningfully. Overwritable; "
                "may be set on more than one turn as the conversation develops. Omit if unchanged."
            ),
            "properties": {
                "text": {"type": "STRING"},
            },
            "required": ["text"],
        },
        "end_conversation": {
            "type": "OBJECT",
            "nullable": True,
            "description": (
                "Set only for the three real endings: booked, handed off to a human, or the lead "
                "clearly said they're not interested. Going quiet or 'let me think about it' is "
                "NOT an ending -- omit this for those."
            ),
            "properties": {
                "reason": {"type": "STRING", "enum": sorted(END_REASONS)},
            },
            "required": ["reason"],
        },
    },
    "required": ["reply"],
}


def _apply_one(name, args, session):
    if name == "flag_for_human_handoff":
        reason = args.get("reason")
        if reason not in HANDOFF_REASONS:
            return False
        session["handed_off"] = True
        session["handoff_reason"] = reason
        return True

    if name == "capture_reason_to_query":
        if not session.get("reason_to_query"):
            session["reason_to_query"] = args.get("text", "")
        return True

    if name == "update_live_concern":
        session["live_concern"] = args.get("text", "")
        return True

    if name == "end_conversation":
        reason = args.get("reason")
        if reason not in END_REASONS:
            return False
        session["ended"] = True
        session["end_reason"] = reason
        return True

    return False


def apply_tool_calls(parsed_response, session):
    """parsed_response is the dict decoded from the model's structured JSON output. Mutates
    `session` in place and returns a list of {name, args, applied} records, one per tool field
    that was actually present in the response, for logging and the rubric harness."""
    tool_calls = []
    for name in TOOL_KEYS:
        args = parsed_response.get(name)
        if not args:
            continue
        applied = _apply_one(name, args, session)
        tool_calls.append({"name": name, "args": args, "applied": applied})
    return tool_calls
