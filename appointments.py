"""Appointment tool resolution: turns a model's get_appointment_details / create_booking request
into a real, deterministic result, formatted as text for engine.py's round-trip second call.

All storage access goes through store.py -- no raw SQL here, consistent with the rest of the
codebase (see store.py's HANDOVER NOTE).

Why this needs a round-trip at all (see engine.py's send_turn for the mechanism): these two tools
are fundamentally different from the other five in tools.py. The others are fire-and-forget --
flag_for_human_handoff, end_conversation, etc. are the model's own judgment calls, no external
system determines their outcome, so the model can write its reply and set the flag in the same
breath. get_appointment_details and create_booking are not judgment calls -- their result is
external, deterministic fact (real slot times; whether a specific slot was actually booked) that
the model cannot know until the query/write actually runs. Earlier testing (per the Phase 4 spec)
showed exactly what happens if you don't force this: the model invents a "system lag" excuse for a
location that doesn't exist, or claims a booking succeeded before create_booking ever returned. A
bounded second call, fed the real result, makes both structurally impossible rather than merely
discouraged in the prompt.
"""
from datetime import timedelta

import store

DEFAULT_SEARCH_WINDOW_DAYS = 14
MAX_SLOTS_IN_RESULT = 8  # enough to offer a genuine choice without dumping the whole calendar


def _format_time(dt):
    return dt.strftime("%I:%M%p").lstrip("0").lower()


def _format_slot_line(slot):
    dt = store.parse_ts(slot["start_time"])
    return (
        f"- slot_id={slot['slot_id']} | {dt.strftime('%a, %b %d')}, {_format_time(dt)} | "
        f"{slot['doctor_name']} ({slot['doctor_credentials']}) | {slot['location_name']}"
    )


def resolve_get_appointment_details(conn, clinic_id, args, now):
    """Returns (result_text, tool_call_record). result_text is the ground-truth block fed back to
    the model as a <tool_result> message for the round-trip's second call -- see engine.py.

    Always includes the clinic's real locations/doctors regardless of what was asked, so the model
    can answer "which locations do you have" directly and, on an invalid location/doctor, show the
    lead what actually exists instead of just saying no. The three outcomes below (invalid
    location/doctor / no slots in window / slots found) are kept structurally distinct in the
    output text -- not just three cases the model has to infer -- specifically so the model has no
    room to guess or invent a "system issue" explanation for a location that simply isn't real.
    """
    location_name = (args.get("location") or "").strip()
    doctor_name = (args.get("doctor") or "").strip()
    date_from_days = args.get("date_from_days_from_now")
    date_to_days = args.get("date_to_days_from_now")

    all_locations = store.get_locations(conn, clinic_id)
    all_doctors = store.get_doctors(conn, clinic_id)

    location, location_valid = None, True
    if location_name:
        location = store.find_location_by_name(conn, clinic_id, location_name)
        location_valid = location is not None

    doctor, doctor_valid = None, True
    if doctor_name:
        doctor = store.find_doctor_by_name(conn, clinic_id, doctor_name)
        doctor_valid = doctor is not None

    date_from = now + timedelta(days=date_from_days) if date_from_days is not None else now
    date_to = now + timedelta(days=date_to_days) if date_to_days is not None else date_from + timedelta(days=DEFAULT_SEARCH_WINDOW_DAYS)

    slots = []
    if location_valid and doctor_valid:
        slots = store.query_available_slots(
            conn, clinic_id,
            location_id=location["location_id"] if location else None,
            doctor_id=doctor["doctor_id"] if doctor else None,
            date_from=date_from.isoformat(), date_to=date_to.isoformat(),
            limit=MAX_SLOTS_IN_RESULT,
        )

    lines = ["APPOINTMENT LOOKUP RESULT (ground truth -- never state anything about availability, locations, or doctors beyond this):"]
    lines.append("This clinic's real locations: " + (", ".join(l["name"] for l in all_locations) or "(none configured)"))
    lines.append("This clinic's real doctors: " + (", ".join(f"{d['name']} ({d['credentials']})" for d in all_doctors) or "(none configured)"))

    if location_name and not location_valid:
        lines.append(f'REQUESTED LOCATION "{location_name}" DOES NOT EXIST at this clinic -- say so directly to the lead. This is a normal thing to say, never a reason to mention a system issue.')
    if doctor_name and not doctor_valid:
        lines.append(f'REQUESTED DOCTOR "{doctor_name}" DOES NOT EXIST at this clinic -- say so directly to the lead. This is a normal thing to say, never a reason to mention a system issue.')

    if location_valid and doctor_valid:
        window = f"{date_from.strftime('%b %d')}-{date_to.strftime('%b %d')}"
        if slots:
            lines.append(f"AVAILABLE SLOTS FOUND ({len(slots)} shown, window {window}):")
            lines.extend(_format_slot_line(s) for s in slots)
        else:
            lines.append(
                f"NO SLOTS AVAILABLE in the requested window ({window}) -- the location/doctor "
                f"requested IS valid, there's simply nothing open right now. Say so plainly; do "
                f"not invent a slot, and do not confuse this with the location/doctor not existing."
            )

    result_text = "\n".join(lines)
    outcome = "slots_found" if slots else ("no_availability" if (location_valid and doctor_valid) else "invalid_location_or_doctor")
    tool_call_record = {"name": "get_appointment_details", "args": args, "applied": True, "result_summary": outcome}
    return result_text, tool_call_record


def resolve_create_booking(conn, clinic_id, session, lead, args, now):
    """Returns (result_text, tool_call_record). Never lets a failed or race-lost booking look like
    a success in the text fed back to the model -- see module docstring."""
    slot_id = args.get("slot_id")
    lead_name = args.get("lead_name")
    lead_phone = args.get("lead_phone")

    if not slot_id or not lead_name or not lead_phone:
        result_text = "BOOKING FAILED: missing slot_id, lead_name, or lead_phone -- nothing was booked. Ask the lead for whatever's missing before trying again."
        return result_text, {"name": "create_booking", "args": args, "applied": False, "result_summary": "missing_fields"}

    slot = store.get_slot(conn, slot_id)
    if slot is None or slot["clinic_id"] != clinic_id:
        result_text = f"BOOKING FAILED: slot_id {slot_id} is not a real slot at this clinic -- nothing was booked. Do not claim a booking happened. Call get_appointment_details again for real options."
        return result_text, {"name": "create_booking", "args": args, "applied": False, "result_summary": "invalid_slot_id"}

    booking = store.create_booking(conn, slot_id, lead["lead_id"], session["session_id"], lead_name, lead_phone, now=now.isoformat())
    if booking is None:
        # Slot was taken between being offered and being booked. Surface real current
        # alternatives in the same result so the model can offer them immediately, rather than
        # reporting failure and leaving the lead to ask again.
        alt_text, _ = resolve_get_appointment_details(
            conn, clinic_id,
            {"location": None, "doctor": None, "date_from_days_from_now": None, "date_to_days_from_now": None},
            now,
        )
        result_text = (
            f"BOOKING FAILED: slot_id {slot_id} was just taken by someone else -- it is NO LONGER "
            f"AVAILABLE and nothing was booked. Do NOT tell the lead they're booked. Say plainly "
            f"that slot just got taken, and offer these current alternatives instead:\n\n{alt_text}"
        )
        return result_text, {"name": "create_booking", "args": args, "applied": False, "result_summary": "slot_taken"}

    location = store.get_location(conn, slot["location_id"])
    doctor = store.get_doctor(conn, slot["doctor_id"])
    dt = store.parse_ts(slot["start_time"])
    result_text = (
        f"BOOKING CONFIRMED. booking_id={booking['booking_id']} | {dt.strftime('%a, %b %d')} at "
        f"{_format_time(dt)} | {doctor['name']} | {location['name']}. This is real and final -- "
        f"read these exact details back to the lead once, including the confirmation ID."
    )
    return result_text, {"name": "create_booking", "args": args, "applied": True, "result_summary": f"booked:{booking['booking_id']}"}
