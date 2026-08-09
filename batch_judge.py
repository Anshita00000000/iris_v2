"""Batch judging: samples unjudged sessions and runs judge.judge_session over them.

Not inline with conversations -- a real chat turn never triggers a judge call; this is a separate
job, run on a schedule or on demand, the same separation scheduler.py already draws between a chat
turn and its sweeps.

Sampling is biased toward sessions the cheap heuristics (judge.compute_flags) already flagged,
rather than sampling uniformly -- a uniform random sample mostly returns unremarkable sessions
that don't need a second opinion; the flagged ones are where a judge call actually earns its cost.

run_batch_judge() is the one implementation, called by this script's __main__ AND by the
dashboard's manual multi-select action -- same principle as scheduler.run_sweep_once() being the
one sweep implementation callable from both cron and the Streamlit button.

Run: python batch_judge.py [--sample-size N]
"""
import argparse
import sys

import config
import judge
import store

DEFAULT_SAMPLE_SIZE = 20
FLAGGED_FRACTION = 0.7  # bias toward heuristic-flagged sessions; the rest fills from the remainder


def _split_by_flag(sessions):
    flagged, unflagged = [], []
    for s in sessions:
        (flagged if judge.compute_flags(s) else unflagged).append(s)
    return flagged, unflagged


def select_sample(conn, sample_size=DEFAULT_SAMPLE_SIZE):
    """Picks up to sample_size unjudged sessions, biased toward heuristic-flagged ones."""
    candidates = store.get_unjudged_sessions(conn)
    flagged, unflagged = _split_by_flag(candidates)
    n_flagged = min(len(flagged), max(1, round(sample_size * FLAGGED_FRACTION)))
    sample = flagged[:n_flagged]
    sample += unflagged[: sample_size - len(sample)]
    return sample


def run_batch_judge(conn, session_ids=None, sample_size=DEFAULT_SAMPLE_SIZE):
    """Judges either an explicit list of session_ids (the dashboard's manual multi-select path) or
    a heuristic-biased sample of unjudged sessions (the default batch path). Returns the
    judgements created; a per-session failure is logged and skipped, not fatal to the batch."""
    if session_ids:
        sessions = [s for s in (store.get_session(conn, sid) for sid in session_ids) if s is not None]
    else:
        sessions = select_sample(conn, sample_size)

    clinic_cache = {}
    judgements = []
    for session in sessions:
        lead = store.get_lead(conn, session["lead_id"])
        if lead["clinic_id"] not in clinic_cache:
            clinic_cache[lead["clinic_id"]] = config.load_clinic(lead["clinic_id"])
        try:
            judgements.append(judge.judge_session(conn, session, clinic_cache[lead["clinic_id"]]))
        except Exception as exc:
            print(f"batch judge: session {session['session_id']} failed: {exc}", file=sys.stderr)
    return judgements


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    args = parser.parse_args()

    conn = store.get_connection()
    results = run_batch_judge(conn, sample_size=args.sample_size)
    print(f"Judged {len(results)} session(s).")
    conn.close()
