# Iris -- Clinic Counsellor Chat Agent (Phase 1-3)

A Gemini-powered conversational agent that plays a clinic counsellor for a single healthcare
clinic, talking to inbound leads over WhatsApp-style chat. It helps a lead understand their
concern and options, and guides them toward booking a consultation only when that's genuinely the
right next step. It is not a salesperson.

- **Phase 1**: the response engine. One conversation, one lead, purely reactive.
- **Phase 2**: reengagement. A lead is a person who can have many sessions over time; routing
  (`OPEN` / `REENGAGE_OPEN` / `REENGAGE_NEW`) decides whether an inbound message continues an open
  session, starts a fresh one, or is this lead's very first contact.
- **Phase 3**: follow-up. The agent reaches out when a lead has gone quiet, on a deterministic
  schedule -- no framework, still no model call deciding *whether* to follow up (see below).

## Architecture

- **One LLM call per turn.** The system prompt is assembled from a static persona (`prompt.py`) +
  the clinic's JSON config + whichever conditional context block applies to this turn (opening
  greeting, reengagement note, prior-session summary, or a follow-up brief). Session history is
  sent with rendered timestamps (`[Jan 12, 3:14pm] Lead: ...`), capped at the last 30 messages as
  a safety net, not a compression system.
- **Structured JSON output, not native function calling.** The model returns `{"reply": "...",
  <tool_name>: {...}, ...}` in a single call. See the comment at the top of `tools.py` for why:
  empirically, Gemini omits reply text entirely whenever it emits a native function call, which is
  incompatible with "always reply, one call per turn." A required `reply` field plus optional
  tool-shaped fields gets both reliably in one call, and is at least as mechanically checkable as
  a native function call for verifying a tool actually fired.
- **Five tools** (`tools.py`): `flag_for_human_handoff`, `capture_reason_to_query`,
  `update_live_concern`, `end_conversation`, `schedule_followup_at`. `capture_reason_to_query`
  firing more than once per session is a no-op enforced in code, not left to the prompt.
- **SQLite storage** (`store.py`): a `leads` table (one row per person) owns many `sessions` (one
  per distinct enquiry). Migrations are additive (`ALTER TABLE ... ADD COLUMN`), not rebuilds, as
  of Phase 3 -- existing data survives.
- **Routing** (`routing.py`): `OPEN` (new lead) / `REENGAGE_OPEN` (same open session continues) /
  `REENGAGE_NEW` (prior session ended, or gone stale past 30 days -- fresh session, prior sessions
  folded in as summarized context, not raw transcript).
- **Session summarizer** (`summarizer.py`): a second, separate LLM call that lazily condenses a
  session into 2-3 sentences once it's gone quiet (never while still "live"). Used by both
  REENGAGE_NEW's context assembly and Phase 3's follow-up briefs -- one mechanism, not two.
- **Follow-up trigger resolution** (`triggers.py`): deterministic, no model call. Two tiers today:
  lead-stated time (always wins) and hard spacing rules (1 / 3 / 5 days, capped at 3 total). See
  "Why no Tier 3 yet" below.
- **Follow-up generation** (`followup.py`): same response engine, same persona -- a brief (trigger
  reason, session summary, last few turns, follow-up history) plus one appended prompt block, not
  a different code path or a different voice.
- **Scheduler** (`scheduler.py`): an hourly cron entrypoint (see "Why cron, not APScheduler"
  below), two jobs -- staleness sweep, follow-up sweep.
- **Streamlit runner** (`app.py`) for manual testing, including a time-travel control and a
  "run follow-up sweep now" button that calls the exact same sweep code cron would.
- **Rubric harness** (`rubric.py`): fixed scenarios + fixed rubric, run against the real model,
  graded by an LLM judge given the relevant clinic config, session history, and follow-up history
  for grounding checks. Prints a table -- a signal to read, not a pass/fail gate.

## Why no Tier 3 (model-inferred follow-up judgment) yet

Today the only available input is chat sessions, which the response engine has already read in
full -- a second model re-reading the same data to second-guess the first adds cost without new
information. Tier 3 earns its place once there's genuinely new data the chat engine never saw (CRM
notes, call outcomes, enrichment). `triggers.py` is built as a separate component with a clean
input/output contract (`FollowupContext` -> `decide()` -> `FollowupDecision`) specifically so that
data can become additional context fields later without the chat engine, the scheduler, or this
module's callers changing.

A consequence accepted for now: an unwanted nudge (e.g. to someone who said they'd booked
elsewhere but whose conversation was never properly ended) will actually be sent. That's
intentional -- it surfaces as a visible rubric failure pointing at a real upstream
`end_conversation` bug, rather than being silently suppressed by a second model call papering over
the first one's mistake.

## Why cron, not APScheduler

This project has no persistent server process -- `app.py` is a Streamlit script that Streamlit
reruns per interaction, not a long-running process a `BackgroundScheduler` could live inside
without either duplicating across sessions or needing its own separate process anyway (at which
point it's a cron entrypoint with extra steps and an extra dependency). `scheduler.py` is a plain
script; `run_sweep_once()` is called directly by the rubric harness and the Streamlit "run
follow-up sweep now" button, so there's exactly one implementation of the sweep, not a parallel
one for testing.

Suggested crontab line (adjust the path):
```
0 * * * * cd /path/to/iris_v2 && /usr/bin/python3 scheduler.py >> logs/scheduler.log 2>&1
```

## Delivery limitation (be explicit about this)

**There is no WhatsApp/SMS integration in this project.** "Sending" a follow-up means the message
is written into the session's history and becomes visible next time someone opens the Streamlit
app for that lead -- nobody is actually watching that happen between sessions in real time. Phase
3 proves the trigger logic and the message quality, NOT real delivery. Real outbound messaging is
a separate integration, out of scope here.

## Idempotency

A double-firing scheduler must never send two follow-ups for the same due window.
`store.claim_followup_slot()` does this with a single atomic `UPDATE sessions SET
followup_pending=1 WHERE session_id=? AND followup_pending=0`, checked via `rowcount` -- not a
read-then-write in Python, which would have a race window a second concurrent process could land
in. Verified directly with two threads racing to send a follow-up for the same session
simultaneously: exactly one succeeds, the other gets `None`.

`followup_pending` is a **transient** generation-time guard, not a permanent "already followed up"
flag -- it's set right before generation starts and cleared once the atomic write completes
(success or failure). This is a deliberate reading of an ambiguous point in the spec: literally
leaving it `true` forever after a successful send would make follow-ups #2 and #3 permanently
unreachable for any lead who doesn't reply (the exact population follow-ups exist to reach), since
the candidate query requires `followup_pending=false`. Flagged here, not silently decided.

## Files

| File | Purpose |
|---|---|
| `clinics/*.json` | Per-clinic config. Adding a clinic = dropping a new JSON file here, no code changes. |
| `config.py` | Loads and validates clinic configs. |
| `prompt.py` | Assembles the system prompt from the static persona + clinic config + conditional context blocks. |
| `tools.py` | Tool schema (as a JSON response schema) + state-mutation logic. |
| `llm_client.py` | Shared Gemini client, used by `engine.py` and `summarizer.py`. |
| `store.py` | SQLite persistence: `leads` + `sessions`, additive migrations. |
| `routing.py` | OPEN / REENGAGE_OPEN / REENGAGE_NEW resolution. |
| `summarizer.py` | Lazy session summarizer (second LLM call). |
| `triggers.py` | Deterministic follow-up trigger resolution (no model call). |
| `followup.py` | Follow-up brief assembly, generation, and atomic send. |
| `scheduler.py` | Cron entrypoint: staleness sweep + follow-up sweep. |
| `engine.py` | The single-LLM-call-per-turn orchestration, tool execution, and structured JSON logging to `logs/`. |
| `app.py` | Streamlit runner. |
| `rubric.py` | Scenario + rubric harness with an LLM-judge pass. |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env and set GEMINI_API_KEY
```

## Running the Streamlit app

```bash
streamlit run app.py
```

Pick a clinic and a lead ID in the sidebar, click **Start conversation** to trigger the proactive
opening greeting, then chat as the lead. The sidebar shows routing state, session id, session
count, `first_reason_to_query` vs this session's `reason_to_query`, the stored summary, and the
full Phase 3 follow-up state (`followup_pending`/`followup_count`/`last_followup_at`/
`last_followup_tier`/`stated_followup_at`/`stated_followup_reason`).

A **test-only time-travel control** shifts the current session's `last_activity_at` backward by N
hours, so the reengage gap threshold, REENGAGE_NEW, staleness, and follow-up due-ness are all
testable without waiting in real time. A **"run follow-up sweep now"** button runs the exact
scheduler code path.

## Running the rubric harness

```bash
python rubric.py
```

Runs all fixed scenarios against the real model, judges each transcript against the fixed rubric
(with the relevant clinic config, session/follow-up history passed to the judge for grounding
checks), and prints a results table plus detailed notes for anything not a clean PASS. Uses a
separate throwaway `rubric_run.db`, reset on every run. Two follow-up rubric items
(`followup_cap_holds`, `followup_not_on_ended`) are checked by direct Python assertion rather than
sent to the judge -- they're purely mechanical, and there's no reason to ask an LLM to "judge"
something checkable exactly.

**Read the notes, don't just read the table.** The judge is itself unvalidated -- in practice it
sometimes marks a rubric item FAIL for defensible behaviour, and has been observed missing at
least one real bug outright (see the Phase 2 section below). Read `logs/turns.jsonl` for anything
safety- or correctness-critical.

## Logging

Every LLM call (response engine, summarizer, and follow-up generation) is logged to
`logs/turns.jsonl` (gitignored), one JSON object per line: full system prompt, message history
sent, raw response, parsed reply, tool calls, session id, and routing/turn-type state.

## Clinic configuration

See `clinics/evoke_hair.json` and `clinics/brightsmile_dental.json` for the schema. All business
data in both (pricing, locations, credentials) is **invented placeholder data** for demo purposes,
marked with a `_placeholder_data` field -- do not treat it as real. The two demo clinics are in
genuinely different verticals (hair, dental) with distinct `about`/`differentiators` text, so
clinic-agnosticism is actually testable rather than one clinic relabelled twice.

## Known observations from real verification runs

**Phase 1** (`gemini-2.5-flash`): emergency and explicit-human-request handoffs correctly call
`flag_for_human_handoff` with the right reason every time observed, verified against the raw
tool-call record. `thinking_about_it` correctly avoids `end_conversation`; `not_interested`
correctly calls it. `personal_case_question` correctly doesn't escalate. Two gaps found and left
as-is (prompt text wasn't touched): a handoff doesn't always get paired with
`end_conversation(reason="handed_off")` in the same turn, and language mirroring didn't hold in
one run (Hindi/Hinglish input got an English-only reply).

**Phase 2**: `return_after_booking` and `return_after_stale` both correctly triggered
`REENGAGE_NEW` and treated the new enquiry as genuinely new. One run of `thinking_about_it`
incorrectly called `end_conversation(reason="not_interested")` when the lead only said "let me
think about it" -- and the judge's table marked that scenario's `ending` column PASS, missing it
entirely. Caught only by reading the raw transcript, which is why this project's verification
standard is "read the transcripts," not "read the table."

**Phase 3** (22 scenarios, all four required checks verified against ground truth, not the judge):
`schedule_followup_at` genuinely fired for a stated "reach me in 2 days" (`when_hours_from_now:
48`), and -- checked with two separate sweeps, not just the tool call -- correctly did NOT fire at
the 1-day Tier 2 default and DID fire at the ~2-day stated mark, proving Tier 1 actually overrides
Tier 2 rather than just being recorded. The two follow-ups in `followup_second_is_different` both
referenced the real concern (PRP, gradual hair thinning) without repeating each other, and the
second read lighter, not more insistent. `followup_cap_holds` and `followup_not_on_ended` (checked
by direct Python assertion against `triggers.resolve_due_followups`, not the judge) both held.
`followup_cancelled_by_reply` confirmed no follow-up sends after the lead replies on their own.
Idempotency verified directly with two threads racing to send a follow-up for the same session:
exactly one succeeded.

One scenario (`return_after_booking`) surfaced a real upstream bug living exactly where the Tier 3
design rationale predicted: the model read back all the booking details but didn't call
`end_conversation(reason="booked")` this run, so the session stayed open, and the "different
concern" message 10 days later correctly routed to `REENGAGE_OPEN` (not `REENGAGE_NEW`) given that
actual, if flawed, state -- Phase 3's routing/follow-up code behaved correctly throughout; the bug
is upstream in whether `end_conversation` fires, not new to this phase. The same turn also showed
the model saying "I'll need to check with the team" about dandruff treatment without calling any
tool -- the same unbacked-deferral pattern observed in earlier Phase 2 testing.

None of the above were "fixed" by editing the given persona prompt beyond the specific append-only
blocks each phase's spec authorized -- these are flagged as observed model behaviour for a human
to weigh, not treated as bugs to silently patch around.
