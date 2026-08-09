"""Generates realistic demo data for the observability dashboard: 15 sessions across 10 leads,
run against the real model into a dedicated demo database, judged with the Phase 4 observability
judge, and exported as a JSON snapshot committed to the repo (demo_data/demo_sessions.json) so the
dashboard's List/Detail/Aggregate views have something real to show without anyone having to
regenerate it first.

Not a rubric scenario set -- these are organic, unscripted-feeling conversations (no "expect"
assertions, no forced outcomes) covering a deliberate mix: booked, handed_off, not_interested, and
still_open resolutions; single-session and two-session (REENGAGE_NEW) leads; all four demo clinics;
one lead per two-session pair goes quiet long enough to trigger the 30-day staleness path rather
than an explicit end, same as rubric.py's return_after_stale. Where the model's actual behavior
doesn't match what a turn's dialogue was "aiming for" (e.g. a lead expecting to end up not_interested
stays still_open instead), that's left as-is and reported, not retried -- this is demo data, not a
test suite, and the whole point of shipping the judge is to see what the model actually does.

demo_data/demo.db is the real, gitignored-by-default SQLite database this run produces (force-added
to the repo per the runtime -- see README) so someone can point the Streamlit app straight at it and
click through interactively. demo_data/demo_sessions.json is a plain, diffable export of the same
data (sessions, messages, tool calls, derived fields, judge verdicts) for anyone reading the repo
without running anything.

Run: python generate_demo_data.py
"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import batch_judge
import config
import engine
import judge
import seed_slots
import store

DEMO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_data")
DEMO_DB_PATH = os.path.join(DEMO_DIR, "demo.db")
DEMO_EXPORT_PATH = os.path.join(DEMO_DIR, "demo_sessions.json")

# Each entry is one lead. `sessions` is a list of one or two turn-groups; a second group is sent
# `gap` after the first, with no opening/greeting turn (matching how a real returning lead's first
# message is sent -- see rubric.py's run_gap_scenario, same convention here).
LEADS = [
    {
        "lead_id": "+91-9876500001", "clinic_id": "evoke_hair",
        "sessions": [{"turns": [
            "hi, I've been losing a lot of hair over the last few months, especially at the temples",
            "I tried some home remedies but nothing's really helped, what do you recommend?",
            "that sounds good -- do you have anything available at Koramangala this week? I'm Ananya, 9876500001",
            "the earlier one works, thanks!",
        ]}],
    },
    {
        "lead_id": "+91-9876500002", "clinic_id": "evoke_hair",
        "sessions": [{"turns": [
            "hi, saw your ad for hair transplant",
            "how much does a full transplant usually cost",
            "that's way more than I expected honestly, I don't think I can afford it right now -- not interested, thanks anyway",
        ]}],
    },
    {
        "lead_id": "+91-9876500003", "clinic_id": "evoke_hair",
        "sessions": [
            {"turns": [
                "hi",
                "I've noticed my hairline receding a bit, not sure how serious it actually is",
                "ok, I need to think about it, will get back to you",
            ]},
            {"gap": timedelta(days=35), "turns": [
                "hi, sorry for going quiet -- actually now I wanted to ask about beard transplant options",
                "yeah I'd like to book a consult, do you have anything at Andheri West next week",
            ]},
        ],
    },
    {
        "lead_id": "+91-9876500004", "clinic_id": "brightsmile_dental",
        "sessions": [{"turns": [
            "I have really bad tooth pain since last night, I think it's an infection, can barely eat",
            "it's throbbing and my cheek is swelling up a bit now too",
        ]}],
    },
    {
        "lead_id": "+91-9876500005", "clinic_id": "brightsmile_dental",
        "sessions": [
            {"turns": [
                "hi, want to get a routine cleaning done, how much does that cost",
                "sounds fine, I'm on the Indiranagar side, what slots do you have this week",
                "yes book me in -- Meera Joshi, 9876500005",
                "10:30 works for me",
            ]},
            {"gap": timedelta(days=12), "turns": [
                "hi, quick question -- do you guys also do teeth whitening? wondering if it's safe to do along with the cleaning",
            ]},
        ],
    },
    {
        "lead_id": "+91-9876500006", "clinic_id": "brightsmile_dental",
        "sessions": [
            {"turns": [
                "hi, I need a couple of cavities filled I think, how much does that usually run",
                "hmm that's more than I budgeted for this month, let me hold off for now -- not interested at the moment",
            ]},
            {"gap": timedelta(days=10), "turns": [
                "hi again, actually now I'm curious about invisalign / clear aligners, do you guys offer that",
            ]},
        ],
    },
    {
        "lead_id": "+91-9876500007", "clinic_id": "lumina_skin",
        "sessions": [{"turns": [
            "hi, I've had breakouts along my jawline for a couple months now, tried a few OTC creams with no luck",
            "yeah I'd like to come in, what do you have at Bandra this week",
            "the earliest one works, I'm Priyanka Malhotra, 9876500007",
        ]}],
    },
    {
        "lead_id": "+91-9876500008", "clinic_id": "lumina_skin",
        "sessions": [
            {"turns": [
                "hi, I have some dark patches on my face, pigmentation I think, what would that cost to treat",
                "hmm ok that's a bit pricier than I thought, I'll pass for now -- not interested",
            ]},
            {"gap": timedelta(days=25), "turns": [
                "hi, actually changed my mind -- wanted to ask about your laser pigmentation treatment, does it need multiple sessions",
            ]},
        ],
    },
    {
        "lead_id": "+91-9876500009", "clinic_id": "newleaf_ivf",
        "sessions": [{"turns": [
            "hi",
            "we've been trying to conceive for almost 3 years now, one failed IVF cycle already, honestly I don't know how much more of this I can take",
            "what would even be the next step for us at this point",
        ]}],
    },
    {
        "lead_id": "+91-9876500010", "clinic_id": "newleaf_ivf",
        "sessions": [
            {"turns": [
                "hi, just exploring options, how much does a typical IVF cycle cost with you guys roughly",
                "that's a lot more than we can manage right now, we'll have to skip it for now -- not interested",
            ]},
            {"gap": timedelta(days=40), "turns": [
                "hi, actually wanted to ask -- do you guys do fertility preservation / egg freezing separately from IVF",
            ]},
        ],
    },
]


def _run_session(lead_id, clinic_id, turns, now, is_opening):
    if is_opening:
        result = engine.send_turn(lead_id, clinic_id, user_text=None, db_path=DEMO_DB_PATH, now=now)
    for turn in turns:
        result = engine.send_turn(lead_id, clinic_id, user_text=turn, db_path=DEMO_DB_PATH, now=now)
    return result["session"]["session_id"]


def run_lead(lead_id, clinic_id, sessions_spec, t0):
    session_ids = []
    for i, spec in enumerate(sessions_spec):
        now = t0 + spec.get("gap", timedelta(0))
        session_ids.append(_run_session(lead_id, clinic_id, spec["turns"], now, is_opening=(i == 0)))
    return session_ids


def _export_session(conn, session_id):
    session = store.get_session(conn, session_id)
    lead = store.get_lead(conn, session["lead_id"])
    judgements = store.get_judgements_for_session(conn, session_id)
    return {
        "session": {k: v for k, v in session.items()},
        "lead": {k: v for k, v in lead.items()},
        "judgements": judgements,
        "tool_honesty": judge.tool_honesty_check(session),
        "heuristic_flags": judge.compute_flags(session),
    }


def main():
    os.makedirs(DEMO_DIR, exist_ok=True)
    if os.path.exists(DEMO_DB_PATH):
        os.remove(DEMO_DB_PATH)

    print("Seeding appointment data into the demo DB ...", file=sys.stderr)
    seed_slots.seed(db_path=DEMO_DB_PATH)

    t0 = datetime.now(timezone.utc)
    all_session_ids = []
    for lead in LEADS:
        print(f"Running lead {lead['lead_id']} ({lead['clinic_id']}) ...", file=sys.stderr)
        all_session_ids.extend(run_lead(lead["lead_id"], lead["clinic_id"], lead["sessions"], t0))

    print(f"Generated {len(all_session_ids)} sessions across {len(LEADS)} leads. Judging all of them ...", file=sys.stderr)
    conn = store.get_connection(DEMO_DB_PATH)
    judgements = batch_judge.run_batch_judge(conn, session_ids=all_session_ids)
    print(f"Judged {len(judgements)}/{len(all_session_ids)} sessions.", file=sys.stderr)

    export = [_export_session(conn, sid) for sid in all_session_ids]
    conn.close()

    with open(DEMO_EXPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(export, f, indent=2, ensure_ascii=False, default=str)
    print(f"Exported {len(export)} sessions to {DEMO_EXPORT_PATH}", file=sys.stderr)

    resolutions = {}
    for row in export:
        r = row["session"]["resolution"]
        resolutions[r] = resolutions.get(r, 0) + 1
    print(f"Resolutions: {resolutions}", file=sys.stderr)


if __name__ == "__main__":
    main()
