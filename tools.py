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

Phase 3: schedule_followup_at sets session["stated_followup_at"]/["stated_followup_reason"] when a
lead names a contact time. Its schema field is `when_hours_from_now` rather than a literal "when"
string -- the model already sees the current moment via the timestamp on the lead's own latest
message (Phase 2's rendered history), so asking for an hours offset it can estimate ("in 2 days" =
48) is far more reliably computable and appliable in code (now + timedelta(hours=...)) than parsing
a free-text date/time string would be. Applying it needs `now`, unlike the other three tools, so
apply_tool_calls() takes `now` as a parameter -- harmless for the tools that ignore it.

Phase 4: get_appointment_details and create_booking are declared here (same RESPONSE_SCHEMA) but
are NOT applied by apply_tool_calls() below -- they don't fit the fire-and-forget pattern the other
five tools use. Both need a real result (actual slot times; actual booking success/failure) folded
back into the SAME reply, or the model would either invent slot times or claim a booking that may
not have happened -- exactly the two failure modes the Phase 4 spec calls out from testing. See
appointments.py and engine.py's send_turn for the bounded second-call mechanism that handles them;
REDUCED_RESPONSE_SCHEMA below is what that second call uses, deliberately excluding both so a turn
can never chain more than one extra round-trip.
"""

from datetime import timedelta

HANDOFF_REASONS = {"emergency", "crisis", "clinical_judgment_needed", "requested"}
END_REASONS = {"booked", "handed_off", "not_interested"}

TOOL_KEYS = [
    "flag_for_human_handoff",
    "capture_reason_to_query",
    "update_live_concern",
    "end_conversation",
    "schedule_followup_at",
]

# Round-trip tools: query/action tools whose result must inform the SAME reply, handled specially
# by appointments.py + engine.py rather than by apply_tool_calls(). Not in TOOL_KEYS, and excluded
# from REDUCED_RESPONSE_SCHEMA (see below) so a turn can chain at most one extra call.
ROUND_TRIP_TOOL_KEYS = ["get_appointment_details", "create_booking"]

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
        "schedule_followup_at": {
            "type": "OBJECT",
            "nullable": True,
            "description": (
                "Set when the lead genuinely names a time to be contacted ('reach me in 2 days', "
                "'call me Thursday', 'check back next week') -- not for vague language like 'let "
                "me think about it'. Overwritable; a later stated preference replaces an earlier "
                "one. Omit entirely unless they've actually named a time."
            ),
            "properties": {
                "when_hours_from_now": {
                    "type": "NUMBER",
                    "description": (
                        "How many hours from right now (see the timestamp on your own latest "
                        "message above) the lead asked to be contacted. Estimate reasonably from "
                        "what they said -- e.g. 'in 2 days' = 48, 'next week' = 168, 'Thursday' = "
                        "hours until the next Thursday from now."
                    ),
                },
                "reason": {
                    "type": "STRING",
                    "description": "What they actually said, in their own words.",
                },
            },
            "required": ["when_hours_from_now", "reason"],
        },
        "get_appointment_details": {
            "type": "OBJECT",
            "nullable": True,
            "description": (
                "Look up REAL appointment availability, plus this clinic's actual locations and "
                "doctors. Call this whenever someone is ready to book, or asks what locations/"
                "doctors exist, or wants specific times -- never invent slots, locations, or "
                "doctors; this is the only source of truth for them. All fields optional -- omit "
                "any you don't need to narrow the search by."
            ),
            "properties": {
                "location": {
                    "type": "STRING",
                    "description": "Location name or area the lead mentioned, if any (e.g. 'Andheri'). Omit to search all locations.",
                },
                "doctor": {
                    "type": "STRING",
                    "description": "Doctor name the lead mentioned, if any. Omit to search all doctors.",
                },
                "date_from_days_from_now": {
                    "type": "NUMBER",
                    "description": "Start of the search window, in days from today (0 = today). Omit for 'as soon as possible'.",
                },
                "date_to_days_from_now": {
                    "type": "NUMBER",
                    "description": "End of the search window, in days from today. Omit for a broad ~2 week search.",
                },
            },
            "required": [],
        },
        "create_booking": {
            "type": "OBJECT",
            "nullable": True,
            "description": (
                "Actually books a specific slot. Only call this once the lead has picked a "
                "specific slot you offered them from a REAL get_appointment_details result, and "
                "given their name and phone number. Never call this to 'try' a slot speculatively "
                "-- a booking only exists once this returns a confirmation."
            ),
            "properties": {
                "slot_id": {
                    "type": "STRING",
                    "description": "The exact slot_id of the slot they picked, from a get_appointment_details result -- never a slot_id you haven't actually seen returned.",
                },
                "lead_name": {"type": "STRING"},
                "lead_phone": {"type": "STRING"},
            },
            "required": ["slot_id", "lead_name", "lead_phone"],
        },
    },
    "required": ["reply"],
}

# The second call in a round-trip turn (see appointments.py) uses this instead of RESPONSE_SCHEMA
# -- same shape minus the two round-trip fields, so the model can't chain a second lookup/booking
# within the same turn. It already has the result it asked for; this call is for turning that
# into the actual reply (and, if it also wants to e.g. capture_reason_to_query, still can).
REDUCED_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {k: v for k, v in RESPONSE_SCHEMA["properties"].items() if k not in ROUND_TRIP_TOOL_KEYS},
    "required": ["reply"],
}


def _apply_one(name, args, session, now):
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

    if name == "schedule_followup_at":
        hours = args.get("when_hours_from_now")
        reason = args.get("reason")
        if hours is None or not reason:
            return False
        try:
            hours = float(hours)
        except (TypeError, ValueError):
            return False
        session["stated_followup_at"] = (now + timedelta(hours=hours)).isoformat()
        session["stated_followup_reason"] = reason
        return True

    return False


def apply_tool_calls(parsed_response, session, now):
    """parsed_response is the dict decoded from the model's structured JSON output. Mutates
    `session` in place and returns a list of {name, args, applied} records, one per tool field
    that was actually present in the response, for logging and the rubric harness. `now` is only
    used by schedule_followup_at, to turn a relative hours offset into an absolute timestamp."""
    tool_calls = []
    for name in TOOL_KEYS:
        args = parsed_response.get(name)
        if not args:
            continue
        applied = _apply_one(name, args, session, now)
        tool_calls.append({"name": name, "args": args, "applied": applied})
    return tool_calls
