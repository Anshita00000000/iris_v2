"""Deterministic follow-up trigger resolution -- no model call, by design.

Today the only available input is chat sessions, which the response engine has already read in
full -- a second model re-reading the same data to second-guess the first adds cost without new
information. A model-based "should we follow up at all" judgment (Tier 3) earns its place once
there's genuinely new data the chat engine never saw (CRM notes, call outcomes, enrichment). A
consequence accepted for now: an unwanted nudge (e.g. to someone who said they'd booked elsewhere
but whose conversation was never properly ended) will actually be sent. That's intentional -- it
surfaces as a visible rubric failure pointing at a real upstream end_conversation bug, rather than
being silently suppressed here.

Built as a separate component with a clean input/output contract (FollowupContext -> decide() ->
FollowupDecision) specifically so CRM/voice/enrichment data can become additional context fields
later without the chat engine, the scheduler, or this module's callers changing.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

import store

TIER_STATED = "stated"
TIER_HARD_RULE = "hard_rule"

MAX_FOLLOWUPS = 3

# Tier 2 spacing, measured from the LEAD's last message -- not last_activity_at, which also moves
# forward on our own follow-up sends (see followup.py). followup_count >= 3 is capped permanently.
_TIER2_SPACING_BY_COUNT = {
    0: timedelta(days=1),
    1: timedelta(days=3),
    2: timedelta(days=5),
}


@dataclass
class FollowupContext:
    session_id: str
    lead_id: str
    ended: bool
    followup_pending: bool
    followup_count: int
    lead_last_message_at: Optional[datetime]
    stated_followup_at: Optional[datetime]


@dataclass
class FollowupDecision:
    session_id: str
    due: bool
    tier: Optional[str]
    reason: str


def decide(context: FollowupContext, now) -> FollowupDecision:
    """Pure function: given a session's follow-up-relevant state at `now`, decide whether it's due
    and why. No I/O, no model call -- callers build FollowupContext from wherever (DB today, CRM
    context tomorrow) and this logic doesn't need to know or care."""
    if context.ended or context.followup_pending or context.followup_count >= MAX_FOLLOWUPS:
        return FollowupDecision(context.session_id, False, None, "not eligible")

    # Tier 1 -- lead-stated, highest priority, always wins. When set, this fully overrides Tier 2
    # regardless of whether Tier 2's own spacing would independently also be satisfied right now.
    if context.stated_followup_at is not None:
        if now >= context.stated_followup_at:
            return FollowupDecision(
                context.session_id, True, TIER_STATED,
                f"lead asked to be contacted around {context.stated_followup_at.isoformat()}",
            )
        return FollowupDecision(context.session_id, False, None, "stated time not yet reached")

    # Tier 2 -- hard spacing rules, the floor.
    spacing = _TIER2_SPACING_BY_COUNT.get(context.followup_count)
    if spacing is None:
        return FollowupDecision(context.session_id, False, None, "at follow-up cap")
    if context.lead_last_message_at is None:
        return FollowupDecision(context.session_id, False, None, "no lead message on record")
    gap = now - context.lead_last_message_at
    if gap >= spacing:
        return FollowupDecision(
            context.session_id, True, TIER_HARD_RULE,
            f"quiet for {gap.days} day(s) since their last message (due after {spacing.days})",
        )
    return FollowupDecision(context.session_id, False, None, "not due yet")


def _lead_last_message_at(session):
    for message in reversed(session["messages"]):
        if message["role"] == "user":
            return store.parse_ts(message["timestamp"])
    return None


def _context_from_session(session):
    stated = session.get("stated_followup_at")
    return FollowupContext(
        session_id=session["session_id"],
        lead_id=session["lead_id"],
        ended=session["ended"],
        followup_pending=session["followup_pending"],
        followup_count=session["followup_count"],
        lead_last_message_at=_lead_last_message_at(session),
        stated_followup_at=store.parse_ts(stated) if stated else None,
    )


def resolve_due_followups(conn, now):
    """The candidate query (plain SQL/Python, no model call): coarse-filters via SQL (ended=false,
    followup_pending=false, followup_count<3), then applies decide() per session. Returns only the
    decisions where due=True."""
    candidates = store.get_followup_candidate_sessions(conn)
    due = []
    for session in candidates:
        decision = decide(_context_from_session(session), now)
        if decision.due:
            due.append(decision)
    return due
