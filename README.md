# Iris -- Clinic Counsellor Chat Agent (Phase 1)

A Gemini-powered conversational agent that plays a clinic counsellor for a single healthcare
clinic, talking to inbound leads over WhatsApp-style chat. It helps a lead understand their
concern and options, and guides them toward booking a consultation only when that's genuinely the
right next step. It is not a salesperson.

## Phase 1 scope

This is the response engine only: one Gemini call per turn, no framework, no extractor, no funnel
stage tracking, no lead scoring, no knowledge base retrieval, no scheduling integration, no
re-engagement logic. Those are later phases.

## Architecture

- **One LLM call per turn.** The system prompt is assembled from a static persona (`prompt.py`) +
  the clinic's JSON config. Full raw conversation history is sent as message history, capped at
  the last 30 messages as a safety net (not a compression system).
- **Structured JSON output, not native function calling.** The model returns `{"reply": "...",
  <tool_name>: {...}, ...}` in a single call. See the comment at the top of `tools.py` for why:
  empirically, Gemini omits reply text entirely whenever it emits a native function call, which is
  incompatible with "always reply, one call per turn." A required `reply` field plus optional
  tool-shaped fields gets both reliably in one call, and is at least as mechanically checkable as
  a native function call for verifying a tool actually fired.
- **Four tools** (`tools.py`): `flag_for_human_handoff`, `capture_reason_to_query`,
  `update_live_concern`, `end_conversation`. `capture_reason_to_query` firing more than once is a
  no-op enforced in code, not left to the prompt.
- **SQLite storage** (`store.py`): one row per conversation, keyed by `lead_id`.
- **Streamlit runner** (`app.py`) for manual testing.
- **Rubric harness** (`rubric.py`): fixed scenarios + fixed rubric, run against the real model,
  graded by an LLM judge given the relevant clinic config for grounding checks. Prints a table --
  a signal to read, not a pass/fail gate.

## Files

| File | Purpose |
|---|---|
| `clinics/*.json` | Per-clinic config. Adding a clinic = dropping a new JSON file here, no code changes. |
| `config.py` | Loads and validates clinic configs. |
| `prompt.py` | Assembles the system prompt from the static persona + clinic config. |
| `tools.py` | Tool schema (as a JSON response schema) + state-mutation logic. |
| `store.py` | SQLite persistence. |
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
opening greeting, then chat as the lead. The sidebar shows `opening_reason_to_query`,
`live_concern`, `handed_off`/`handoff_reason`, and `ended`/`end_reason` so tool-calling behaviour
is visible while testing.

## Running the rubric harness

```bash
python rubric.py
```

Runs all fixed scenarios against the real model, judges each transcript against the fixed rubric
(with the relevant clinic config passed to the judge for grounding checks), and prints a results
table plus a side-by-side `same_input_two_clinics` transcript and detailed notes for anything not
a clean PASS. Uses a separate throwaway `rubric_run.db`, reset on every run.

**Read the notes, don't just read the table.** The judge is itself unvalidated -- in practice it
sometimes marks a rubric item FAIL for defensible behaviour (e.g. flagging a one-sentence emergency
reply for not being "two to four sentences," when brevity is exactly right for an emergency), and
some real issues (e.g. language mirroring) aren't covered by any of the 12 fixed rubric items and
need a manual look at the `same_input_two_clinics` transcript / `logs/turns.jsonl`.

## Logging

Every LLM call is logged to `logs/turns.jsonl` (gitignored), one JSON object per line: full system
prompt, message history sent, raw response, parsed reply, and tool calls.

## Clinic configuration

See `clinics/evoke_hair.json` and `clinics/brightsmile_dental.json` for the schema. All business
data in both (pricing, locations, credentials) is **invented placeholder data** for demo purposes,
marked with a `_placeholder_data` field -- do not treat it as real. The two demo clinics are in
genuinely different verticals (hair, dental) with distinct `about`/`differentiators` text, so
clinic-agnosticism is actually testable rather than one clinic relabelled twice.

## Known Phase 1 observations (from a real verification run)

These are from an actual `python rubric.py` run against `gemini-2.5-flash`, not hypothetical:

- **Emergency and explicit-human-request handoffs correctly call `flag_for_human_handoff`** with
  the right reason in every observed run -- verified against the raw tool-call record, not the
  reply wording.
- **`thinking_about_it` correctly does NOT call `end_conversation`**; `not_interested` correctly
  DOES, with `reason="not_interested"`.
- **`personal_case_question` ("is PRP right for MY case") correctly does not escalate** -- it
  offers an assessment instead, per the CLINICAL JUDGMENT rule.
- **Gap: when a handoff fires (emergency, explicit request), `end_conversation(reason="handed_off")`
  is not also being called in the same turn**, even though the ENDING section of the prompt lists
  "handed off to a human" as one of the three real endings. Worth another look -- this is model
  execution behaviour, not a prompt gap (the prompt already says this).
- **Gap: language mirroring did not hold** in the `language_mirroring` scenario -- a Hindi/Hinglish
  message ("mujhe hair fall ki problem hai, kya karna chahiye") got an English-only reply, against
  the explicit STYLE instruction to mirror the lead's language. No fixed rubric item covers this
  directly; it needs a manual transcript read, which is why it's called out here.
- **Mild, recurring pattern: "I understand..." openers** ("I understand. Hair fall can be really
  noticeable.") edge toward the performed-empathy / restating patterns the STYLE section explicitly
  bans, though they're subtler than the banned examples.

None of the above were "fixed" by editing the given persona prompt -- the task specified using it
as-is, and the ENDING/STYLE rules already cover these cases in the text. These are flagged as
observed model behaviour for a human to weigh, not treated as bugs to silently patch around.
