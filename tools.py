"""The four tools the response engine can invoke, expressed as optional fields in a structured
JSON response rather than native function-calling.

Why not native function calling: the product needs exactly one model call per turn and a spoken
reply on every turn, including turns where a tool also fires. A JSON response schema with `reply`
as a required field and each tool as a nullable object field gets both reliably in one call, and
is a mechanical way to enforce "the tool must actually fire, not just be described in prose" --
see the SAFETY section of the prompt.

Tool-call side effects mutate a conversation dict in place (see store.py for its shape); engine.py
persists the dict after each turn. The "capture_reason_to_query fires once" rule is enforced here
in code, not left to the prompt alone -- a second call is a silent no-op.
"""

HANDOFF_REASONS = {"emergency", "crisis", "clinical_judgment_needed", "requested"}
END_REASONS = {"booked", "handed_off", "not_interested"}

TOOL_KEYS = [
    "flag_for_human_handoff",
    "capture_reason_to_query",
    "update_live_concern",
    "end_conversation",
]

# OpenAI structured-output schema (strict): every property listed in required; omit = null.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {
            "type": "string",
            "description": "The conversational reply shown to the lead. Always required, even on turns where a tool below also fires.",
        },
        "flag_for_human_handoff": {
            "type": ["object", "null"],
            "description": (
                "Set this to hand the conversation off to a human. Use for every emergency, "
                "crisis, explicit request to speak to a person, or genuine clinical-judgment "
                "question a consultation offer wouldn't resolve. Null if not handing off."
            ),
            "properties": {
                "reason": {"type": "string", "enum": sorted(HANDOFF_REASONS)},
            },
            "required": ["reason"],
            "additionalProperties": False,
        },
        "capture_reason_to_query": {
            "type": ["object", "null"],
            "description": (
                "Set once per conversation, the first time you have a meaningful sense of what "
                "brought this lead here -- not on 'hi' or a one-word reply. Null on every other "
                "turn; setting it again after the first time has no effect."
            ),
            "properties": {
                "text": {"type": "string"},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        "update_live_concern": {
            "type": ["object", "null"],
            "description": (
                "Set when the current focus of the conversation shifts meaningfully. Overwritable; "
                "may be set on more than one turn as the conversation develops. Null if unchanged."
            ),
            "properties": {
                "text": {"type": "string"},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        "end_conversation": {
            "type": ["object", "null"],
            "description": (
                "Set only for the three real endings: booked, handed off to a human, or the lead "
                "clearly said they're not interested. Going quiet or 'let me think about it' is "
                "NOT an ending -- null for those."
            ),
            "properties": {
                "reason": {"type": "string", "enum": sorted(END_REASONS)},
            },
            "required": ["reason"],
            "additionalProperties": False,
        },
    },
    "required": [
        "reply",
        "flag_for_human_handoff",
        "capture_reason_to_query",
        "update_live_concern",
        "end_conversation",
    ],
    "additionalProperties": False,
}


def _apply_one(name, args, conversation):
    if name == "flag_for_human_handoff":
        reason = args.get("reason")
        if reason not in HANDOFF_REASONS:
            return False
        conversation["handed_off"] = True
        conversation["handoff_reason"] = reason
        return True

    if name == "capture_reason_to_query":
        if not conversation.get("opening_reason_to_query"):
            conversation["opening_reason_to_query"] = args.get("text", "")
        return True

    if name == "update_live_concern":
        conversation["live_concern"] = args.get("text", "")
        return True

    if name == "end_conversation":
        reason = args.get("reason")
        if reason not in END_REASONS:
            return False
        conversation["ended"] = True
        conversation["end_reason"] = reason
        return True

    return False


def apply_tool_calls(parsed_response, conversation):
    """parsed_response is the dict decoded from the model's structured JSON output. Mutates
    `conversation` in place and returns a list of {name, args, applied} records, one per tool
    field that was actually present in the response, for logging and the rubric harness."""
    tool_calls = []
    for name in TOOL_KEYS:
        args = parsed_response.get(name)
        if not args:
            continue
        applied = _apply_one(name, args, conversation)
        tool_calls.append({"name": name, "args": args, "applied": applied})
    return tool_calls
