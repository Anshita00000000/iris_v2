"""Routing: decides what an inbound message means for a lead -- a brand new lead, picking up a
still-open session, or starting a new enquiry after the last one ended or went stale.

Pure DB logic, no LLM calls -- mirrors the routing pseudocode from the Phase 2 spec exactly.
"""
from datetime import timedelta

import prompt as prompt_mod
import store

# How long an open session can go untouched before a returning lead gets a fresh session instead
# of the old one being silently resumed. Checked lazily on inbound message (see resolve() below) --
# no scheduled sweep. That comes with Phase 3's job runner.
STALENESS_CUTOFF = timedelta(days=30)

OPEN = "OPEN"
REENGAGE_OPEN = "REENGAGE_OPEN"
REENGAGE_NEW = "REENGAGE_NEW"


def resolve(conn, lead_id, clinic_id, now):
    """Returns (lead, session, routing_state). Creates the lead and/or a new session as needed --
    the caller doesn't need to know which case it was to proceed."""
    lead = store.get_lead(conn, lead_id)
    if lead is None:
        lead = store.create_lead(conn, lead_id, clinic_id, now=now.isoformat())
        session = store.create_session(conn, lead_id, now=now.isoformat(), prompt_version=prompt_mod.PROMPT_VERSION)
        return lead, session, OPEN

    session = store.get_latest_session(conn, lead_id)
    if session is None:
        # A lead record exists with no sessions -- shouldn't happen via normal flow, but treat it
        # the same as a brand new lead rather than erroring.
        session = store.create_session(conn, lead_id, now=now.isoformat(), prompt_version=prompt_mod.PROMPT_VERSION)
        return lead, session, OPEN

    if session["ended"]:
        session = store.create_session(conn, lead_id, now=now.isoformat(), prompt_version=prompt_mod.PROMPT_VERSION)
        return lead, session, REENGAGE_NEW

    last_activity = store.parse_ts(session["last_activity_at"])
    if (now - last_activity) > STALENESS_CUTOFF:
        store.end_session(conn, session, end_reason="idle_timeout", now=now.isoformat())
        session = store.create_session(conn, lead_id, now=now.isoformat(), prompt_version=prompt_mod.PROMPT_VERSION)
        return lead, session, REENGAGE_NEW

    return lead, session, REENGAGE_OPEN
