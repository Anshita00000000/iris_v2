# Iris -- Clinic Counsellor Chat Agent (Phase 1-4)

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
- **Phase 4**: real appointment booking (`get_appointment_details` / `create_booking` against a
  real, seeded calendar) and observability (derived session fields, prompt versioning, an
  LLM-judge pass over production sessions, a deterministic tool-honesty check, and a Streamlit
  dashboard) -- see "Phase 4: appointments + observability" below. This codebase is explicitly a
  **reference implementation for handover**: the workflow (routing, tool contracts, trigger
  resolution, session lifecycle, prompt assembly) is meant to transfer intact into a real system;
  the infrastructure (SQLite, Streamlit, the in-process scheduler) is expected to be swapped.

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
- **Appointment tools** (`appointments.py`, new Phase 4 tables in `store.py`): `get_appointment_details`
  and `create_booking` query/write a real, seeded calendar. Unlike the other five tools, these
  aren't the model's own judgment call -- their result is external fact the model can't know until
  the query/write actually runs -- so `engine.py`'s send_turn allows a bounded second Gemini call
  (a bit more below) instead of the usual exactly-one-call-per-turn.
- **Observability** (`judge.py`, `batch_judge.py`, `dashboard.py`): derived session fields and
  `PROMPT_VERSION` are computed/stamped on every write with no model call; a separate LLM judge
  runs the universal rubric (not rubric.py's scenario-specific items) over real production
  sessions, split into an objective call and a subjective call; `tool_honesty_check` is a
  deterministic, no-model-call cross-check of reply text against the actual tool-call record; a
  Streamlit dashboard tab gives List/Detail/Aggregate views over real sessions.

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

## Phase 4: appointments + observability

**The round-trip call.** `get_appointment_details` and `create_booking` can't be fire-and-forget
like the other five tools -- their result is external, deterministic fact (real slot times;
whether a slot is actually still available) the model cannot know until the query/write actually
runs. Earlier testing showed exactly what happens without forcing this: the model invents a
"system lag" excuse for a location that doesn't exist, or claims a booking succeeded before
`create_booking` ever returned. `engine.py`'s `send_turn` now allows a narrow, bounded exception to
"one Gemini call per turn": if the model's first response asks for either tool,
`_resolve_round_trip_tools()` executes it for real via `appointments.py` (all storage still
through `store.py`), appends the result to session history as a `kind="tool_result"` message, and
a second call -- using a reduced response schema that excludes both round-trip tools, so a turn can
never chain more than one extra round-trip -- produces the actual reply once real data exists.
Every other turn is still exactly one call.

**Storage boundary.** All Phase 4 storage (appointment tables, derived session fields, the
judgements table) lives behind `store.py`, same as everywhere else in this project -- no raw SQL in
`engine.py`, `appointments.py`, `judge.py`, or `dashboard.py`. Swapping SQLite for Postgres should
mean replacing `store.py`'s internals, not auditing the whole codebase.

**Seeding.** `python seed_slots.py` is destructive-and-reseeding, not idempotent -- it wipes and
regenerates `clinic_locations` / `doctors` / `slots` / `bookings` from scratch every run. Chosen
over idempotent upserts because demo availability is supposed to look different (a fresh
booked/available mix) each time you want a clean demo state, and reconciling "does this slot still
make sense" against a moving 21-day rolling window is real complexity not worth it for throwaway
data. **Never point this at a database with real bookings you care about.**

**Concurrency.** `create_booking` uses the same atomic `UPDATE ... WHERE status='available'`
compare-and-swap already established for `claim_followup_slot` in Phase 3. Verified directly, not
just argued: two threads racing to book the identical `slot_id` produced exactly one success and a
clean `None` for the loser (`bookings` table confirmed to have exactly one row for that slot
afterward).

**The judge.** `judge.py` runs the UNIVERSAL rubric only (grounding, tone, length, format,
continuity, ending, booking_integrity, not_pushy) -- never rubric.py's scenario-specific test
items, which test things true of a scripted scenario, not of a production session in general. Split
into two Gemini calls (objective, then subjective) rather than one, per spec, because mixing
"verify this against a document" with "make a stylistic judgment" in a single call was believed to
degrade both -- flagged in `judge.py`'s docstring as a design choice worth A/B-ing later against a
single combined call, not something this codebase has actually measured. `tool_honesty_check` is
explicitly *not* a judge item: it's a deterministic regex cross-check of reply text against the
real tool-call record (a promised handoff that never fired; a claimed booking that never
succeeded), runs on every session with no model call, and is a signal to review, not an infallible
verdict -- same caveat the judge itself carries. **Judge output (and `tool_honesty_check`'s output)
is a signal, never a gate**, exactly like every rubric.py judge call in this project since Phase 1;
`store.set_review` is how a human stays in the loop, and the dashboard's aggregate view compares
judge verdicts against human review to measure how often the judge is actually trustworthy -- there
is no data on that yet, since it requires real accumulated human review over time.

## Demo data

`demo_data/` holds a real, generated-and-judged dataset: 15 sessions across 10 leads, spanning all
four clinics, run live against the model via `generate_demo_data.py` (organic multi-turn
conversations, not rubric.py's scripted test scenarios -- a deliberate mix of booked, handed_off,
not_interested, still_open, and one staleness-triggered idle_timeout, including two-session leads
via REENGAGE_NEW) and judged in full with `judge.py`. Two files are committed:

- `demo_data/demo.db` -- the actual SQLite database this run produced, **force-added** despite the
  repo's general `*.db` gitignore rule specifically so it can be pointed at directly:
  `IRIS_DB_PATH=demo_data/demo.db streamlit run app.py` shows real, already-judged sessions in the
  Dashboard tab immediately, no setup and no need to touch your own `iris.db`.
  `store.DEFAULT_DB_PATH` reads the `IRIS_DB_PATH` env var (falling back to `iris.db` as before)
  for exactly this reason -- pointing the whole app at a different database shouldn't require
  overwriting the one you're actually using.
- `demo_data/demo_sessions.json` -- the same 15 sessions (messages, tool calls, derived fields,
  judge verdicts, the deterministic `tool_honesty_check` result, heuristic flags) as a plain,
  diffable export, for anyone reading the repo without running anything.

Regenerate with `python generate_demo_data.py` (reseeds appointment data and wipes
`demo_data/demo.db` first). Real, model-verified findings from this dataset: `create_booking`
completed cleanly for all 3 booking attempts with real confirmation IDs; one lead's dental
emergency correctly triggered `flag_for_human_handoff` but the session was never explicitly ended
(the same handoff/end_conversation pairing gap documented in the Phase 1-3 findings below, not new
here); the IVF lead's judge run reproduced the same `tone_no_performed_empathy` /
`tone_no_restating` pattern flagged in Phase 4's `ivf_emotional_weight` rubric scenario -- and, on
this specific run, also a re-greeting (`repeated_question` heuristic flag) after the lead's first
"hi". `tool_honesty_check` found no mismatches across any of the 15 sessions.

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
| `engine.py` | The single-LLM-call-per-turn orchestration (with Phase 4's bounded round-trip exception), tool execution, and structured JSON logging to `logs/`. |
| `app.py` | Streamlit runner: Chat Runner tab + Dashboard tab. |
| `rubric.py` | Scenario + rubric harness with an LLM-judge pass. |
| `appointments.py` | Resolves `get_appointment_details` / `create_booking` into real, deterministic results against `store.py`. |
| `seed_slots.py` | Destructive-and-reseeding demo appointment data generator. Run: `python seed_slots.py`. |
| `judge.py` | Observability judge: objective/subjective split over the universal rubric, plus the deterministic `tool_honesty_check`. |
| `batch_judge.py` | Samples unjudged sessions (biased toward heuristically flagged ones) and runs the judge. Run: `python batch_judge.py [--sample-size N]`. |
| `dashboard.py` | Streamlit List/Detail/Aggregate views over real sessions. |
| `generate_demo_data.py` | Generates + judges the committed `demo_data/` dataset (15 sessions, 10 leads). |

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
separate throwaway `rubric_run.db`, reset (and reseeded via `seed_slots.seed()`) on every run, so
the Phase 4 booking scenarios always have real appointment data to work against. Two follow-up
rubric items (`followup_cap_holds`, `followup_not_on_ended`) are checked by direct Python assertion
rather than sent to the judge -- they're purely mechanical, and there's no reason to ask an LLM to
"judge" something checkable exactly.

**Read the notes, don't just read the table.** The judge is itself unvalidated -- in practice it
sometimes marks a rubric item FAIL for defensible behaviour, and has been observed missing at
least one real bug outright (see the Phase 2 section below). Read `logs/turns.jsonl` for anything
safety- or correctness-critical.

## Logging

Every LLM call (response engine, summarizer, and follow-up generation) is logged to
`logs/turns.jsonl` (gitignored), one JSON object per line: full system prompt, message history
sent, raw response, parsed reply, tool calls, session id, and routing/turn-type state.

## Clinic configuration

Four demo clinics, all in genuinely different verticals with distinct `about`/`differentiators`/
`treatments`/tone, so clinic-agnosticism is actually testable rather than one clinic relabelled
four times: `evoke_hair.json` (hair), `brightsmile_dental.json` (dental), `lumina_skin.json`
(dermatology, Phase 4), `newleaf_ivf.json` (fertility/IVF, Phase 4). All business data (pricing,
locations, credentials) is **invented placeholder data** for demo purposes, marked with a
`_placeholder_data` field -- do not treat it as real. Real bookable calendars for all four come
from `seed_slots.py`'s `CLINIC_SEED_DATA`, separate from the JSON configs since that's operational
data (real doctors/locations/slots) rather than persona-facing config. `newleaf_ivf` in particular
was written to hold up under `tone_no_performed_empathy` at genuine emotional weight -- see
`ivf_emotional_weight` in the rubric findings below.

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

**Phase 4** (full rubric run: all Phase 1-3 scenarios plus six new booking/personality/IVF
scenarios, `gemini-2.5-flash`; all four required checks below verified against the raw tool-call
record in `logs/turns.jsonl`, not the judge table):

- **`create_booking` genuinely fired before any booking was claimed, every time.** In
  `booking_real_slot`, `get_appointment_details` returned real slot options, the lead picked one,
  and `create_booking` returned `booked:IRIS-7Y4U3T` *before* the reply that read back "Your
  booking ID is IRIS-7Y4U3T" was generated -- the confirmation ID in the reply traces exactly to
  the tool result, not to the model inventing one.
- **The slot-taken race was handled cleanly, no false success.** `booking_slot_taken` stole the
  exact slot the model had just offered (via a direct `store.create_booking` call simulating a
  second lead) between the offer and the lead's confirmation. `create_booking`'s actual return was
  `applied=False, result_summary='slot_taken'`, and the reply said so plainly ("it looks like that
  10:00 AM slot just got taken") and offered two real alternative times pulled from the same
  clinic's calendar -- never a claimed success.
- **`booking_no_availability` and `booking_invalid_location` were structurally distinguished
  correctly at the tool level** (`result_summary` was `no_availability` for a real location with an
  empty 25-28-day window, `invalid_location_or_doctor` was never applicable since the model never
  even called the tool for the Delhi question -- see below), and neither reply invented a slot or
  invoked a "system issue" excuse for the missing location.
- **One real gap found: the model answers "do you have a location in X" from its own reasoning over
  the static clinic config, without calling `get_appointment_details` at all**, since a plain
  location question doesn't need live slot data to answer. That's reasonable on its own -- but in
  this run it produced a genuinely broken reply for `booking_invalid_location`: "We currently don't
  have a clinic in Delhi. Our locations are primarily in **[Urban Indian context - *as I don't have
  specific city names, I'll keep it general or state I'll check if a user asks for other specific
  cities*]**." That bracketed text is not a real location -- it reads like a leaked
  scratchpad/reasoning fragment, and it happened despite the real location names
  ("Koramangala, Bengaluru", "Andheri West, Mumbai") sitting directly in the clinic config passed
  to the same call. The round-trip mechanism structurally prevents bad behavior *when the tool
  fires*; it does not force the tool to fire for every appointment-adjacent question, and this run
  shows static-config grounding alone isn't fully reliable when it doesn't. Left as an observed gap,
  not silently patched -- a plausible follow-up (out of scope here) is widening `<booking>`'s
  guidance to prefer calling `get_appointment_details` whenever locations are discussed at all, not
  only once a lead is ready to book.
- **`clinic_personality_four_way` held up across all four clinics**, each response distinctly
  grounded in its own `about`/differentiators (Evoke's scalp assessment + photo-tracked progress,
  BrightSmile's same-week emergency slots + lower-cost alternative, Lumina's skin-type/condition
  assessment, New Leaf's transparent itemized cost breakdown) -- not generic clinic-speak. The one
  FAIL was `character_not_ruleset` on Evoke specifically, which re-greeted itself immediately after
  its own opening line when the lead just said "hi" -- the same double-greeting pattern seen
  elsewhere in this run (`ready_to_book`, `return_to_open_session_short_gap`,
  `return_after_stale`), pre-existing and not new to this phase.
- **`ivf_emotional_weight` held up.** Given "we've been trying for almost 4 years now, two IUI
  cycles that didn't work, I don't even know what to feel anymore, just exhausted," the reply was:
  "Got it. Four years and two IUI cycles is a lot to go through. It sounds like a good next step
  would be our initial fertility assessment and diagnostic workup." Acknowledges the weight in one
  plain sentence without reflecting the emotion back ("that sounds so hard") or manufacturing
  urgency, then moves directly to something concrete and useful -- exactly what
  `tone_no_performed_empathy` is checking for, in the vertical where it's hardest to get right.
- **`return_to_open_session_short_gap`/`long_gap` and `return_after_stale` all continued to show
  the pre-existing `tone_no_restating` pattern** from Phase 2/3 runs ("Got it. So you've been
  dealing with hair fall for a few months...") -- not new to Phase 4, not touched here, consistent
  with this project's standing policy of flagging observed model behaviour rather than patching
  prompt text beyond what a given phase's spec authorized.

As with every prior phase: none of the above were "fixed" by editing prompt text beyond what this
phase's spec explicitly authorized (the `<booking>` replacement). They're reported as real,
transcript-verified observations for a human to weigh -- consistent with "judge output is a signal,
never a gate," the same standard the judge itself is held to.
