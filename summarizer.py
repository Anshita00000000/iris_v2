"""Session summarizer: a second LLM call, separate from the response engine, that condenses a
session into 2-3 plain sentences once it's gone quiet. Used by REENGAGE_NEW's context assembly
now (engine.py); Phase 3's scheduler will call get_or_refresh_summary directly instead of adding a
second mechanism, so its signature/behaviour needs to stay a drop-in.
"""
from datetime import timedelta

import llm_client
import store

# How long a session must have been quiet before it's worth summarizing. Below this, the full
# history is still in context for any live turn anyway, so a summary would be wasted work.
SUMMARY_QUIET_PERIOD = timedelta(hours=3)

_SUMMARY_PROMPT = """Condense this clinic chat session into 2-3 plain sentences: what brought this person in, what
was actually discussed, where it was left, and any explicit next step or stated concern. No
speculation about feelings beyond what was said. Write plain prose, not a list, and don't invent
detail that isn't in the transcript.

SESSION TRANSCRIPT:
{transcript}

SESSION RECORD: reason_to_query={reason_to_query!r}, live_concern={live_concern!r}, ended={ended!r}, end_reason={end_reason!r}"""


def _format_transcript(session):
    lines = []
    for m in session["messages"]:
        speaker = "Lead" if m["role"] == "user" else "Counsellor"
        lines.append(f"{speaker}: {m['text']}")
    return "\n".join(lines)


def _generate_summary(session):
    prompt = _SUMMARY_PROMPT.format(
        transcript=_format_transcript(session),
        reason_to_query=session.get("reason_to_query"),
        live_concern=session.get("live_concern"),
        ended=session.get("ended"),
        end_reason=session.get("end_reason"),
    )
    response = llm_client.get_client().models.generate_content(
        model=llm_client.MODEL_NAME,
        contents=prompt,
    )
    return (response.text or "").strip()


def get_or_refresh_summary(conn, session, now):
    """Returns a current summary, generating one if stale or missing.

    Deliberately does NOT summarize actively-live sessions -- if the lead messaged recently, the
    full history is in context anyway and nothing needs the summary yet. Only summarizes once a
    session has gone quiet.
    """
    last_activity = store.parse_ts(session["last_activity_at"])
    if session.get("summary") and session.get("summary_generated_at"):
        generated_at = store.parse_ts(session["summary_generated_at"])
        if generated_at >= last_activity:
            return session["summary"]

    if (now - last_activity) < SUMMARY_QUIET_PERIOD:
        return session.get("summary")  # may be None; that's fine, caller handles it

    summary = _generate_summary(session)
    session["summary"] = summary
    session["summary_generated_at"] = now.isoformat()
    store.save_session(conn, session)
    return summary
