"""Phase 3's scheduled sweep entrypoint. Runs hourly (see the crontab line below); two jobs.

Chosen: a cron entrypoint, not APScheduler. This project has no persistent server process --
app.py is a Streamlit script that Streamlit reruns per interaction, not a long-running process a
BackgroundScheduler could live inside without either duplicating across sessions or needing its
own separate process anyway (at which point it's a cron entrypoint with extra steps and an extra
dependency). A plain script invoked hourly by cron needs no new dependency, is trivial to test
synchronously (run_sweep_once() is called directly by both the rubric harness and the Streamlit
"run follow-up sweep now" button -- see app.py -- so there's exactly one implementation of the
sweep, not a parallel one for testing), and matches this project's existing bias toward plain,
inspectable code over framework machinery.

Suggested crontab line (adjust the path):
    0 * * * * cd /path/to/iris_v2 && /usr/bin/python3 scheduler.py >> logs/scheduler.log 2>&1
"""
import sys
from datetime import datetime, timezone

import followup
import routing
import store
import triggers


def staleness_sweep(conn, now):
    """Job A: closes any open session whose last_activity_at is older than STALENESS_CUTOFF (the
    same constant routing.py already uses for its lazy per-message check -- imported, not
    duplicated). This moves that check onto a schedule; the lazy path in routing.resolve() stays
    too, as a safety net for sessions that never get swept (e.g. this cron job not configured)."""
    closed = []
    for session in store.get_all_open_sessions(conn):
        last_activity = store.parse_ts(session["last_activity_at"])
        if (now - last_activity) > routing.STALENESS_CUTOFF:
            store.end_session(conn, session, end_reason="idle_timeout", now=now.isoformat())
            closed.append(session["session_id"])
    return closed


def followup_sweep(conn, now):
    """Job B: resolves due sessions (triggers.resolve_due_followups) and sends exactly one
    follow-up for each via followup.send_followup, which owns the idempotency guard. A per-session
    failure is logged and skipped rather than aborting the whole sweep."""
    sent = []
    for decision in triggers.resolve_due_followups(conn, now):
        try:
            result = followup.send_followup(conn, decision.session_id, decision.tier, decision.reason, now)
        except Exception as exc:
            print(f"followup sweep: session {decision.session_id} failed: {exc}", file=sys.stderr)
            continue
        if result is not None:
            sent.append(decision.session_id)
    return sent


def run_sweep_once(db_path=None, now=None):
    """The one sweep implementation -- called by cron (via __main__ below), the rubric harness,
    and the Streamlit "run follow-up sweep now" button. Job A runs before Job B so anything that
    just went stale is excluded from follow-up candidacy in the same pass (ended sessions are
    never followup candidates)."""
    now = now or datetime.now(timezone.utc)
    conn = store.get_connection(db_path) if db_path else store.get_connection()
    try:
        closed = staleness_sweep(conn, now)
        sent = followup_sweep(conn, now)
        return {"closed_stale_sessions": closed, "followups_sent": sent}
    finally:
        conn.close()


if __name__ == "__main__":
    result = run_sweep_once()
    print(f"[{datetime.now(timezone.utc).isoformat()}] staleness sweep closed {len(result['closed_stale_sessions'])} session(s): {result['closed_stale_sessions']}")
    print(f"[{datetime.now(timezone.utc).isoformat()}] followup sweep sent {len(result['followups_sent'])} follow-up(s): {result['followups_sent']}")
