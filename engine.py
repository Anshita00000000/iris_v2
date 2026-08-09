"""The response engine: one Gemini call per turn, tool execution, persistence, and logging.

Deliberately not a framework -- this is the entire orchestration loop. A turn is: load the
conversation, build the system prompt + capped history, make exactly one generate_content call
with the three tools enabled, apply any tool calls to conversation state, persist, log, return.
"""
import json
import os
import uuid
from datetime import datetime, timezone

from dotenv import load_dotenv
from google import genai
from google.genai import types

import config
import prompt as prompt_mod
import store
import tools

load_dotenv()

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
MAX_HISTORY_MESSAGES = 30  # safety net against unbounded context growth, not a compression system
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
LOG_PATH = os.path.join(LOG_DIR, "turns.jsonl")

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set (see .env.example)")
        _client = genai.Client(api_key=api_key)
    return _client


def _to_content(message):
    role = "model" if message["role"] == "assistant" else "user"
    return types.Content(role=role, parts=[types.Part(text=message["text"])])


def _log_turn(lead_id, clinic_id, system_prompt, contents_sent, response, reply_text, tool_calls):
    os.makedirs(LOG_DIR, exist_ok=True)
    try:
        raw_response = response.model_dump(mode="json")
    except Exception:
        raw_response = str(response)
    entry = {
        "turn_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "lead_id": lead_id,
        "clinic_id": clinic_id,
        "model": MODEL_NAME,
        "system_prompt": system_prompt,
        "history_sent": [
            {"role": c.role, "text": "".join(p.text or "" for p in c.parts)}
            for c in contents_sent
        ],
        "reply_text": reply_text,
        "tool_calls": tool_calls,
        "raw_response": raw_response,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def send_turn(lead_id, clinic_id, user_text=None, db_path=None):
    """Runs one turn. user_text=None triggers the proactive opening (lead hasn't said anything
    yet); otherwise it's the lead's message. Returns {reply, tool_calls, conversation}."""
    conn = store.get_connection(db_path) if db_path else store.get_connection()
    try:
        conversation = store.get_conversation(conn, lead_id)
        if conversation is None:
            conversation = store.create_conversation(conn, lead_id, clinic_id)

        is_opening = len(conversation["messages"]) == 0 and user_text is None

        if user_text is not None:
            store.append_message(conversation, "user", user_text)

        clinic_config = config.load_clinic(clinic_id)
        system_prompt = prompt_mod.build_system_prompt(clinic_config, is_first_turn=is_opening)

        history = conversation["messages"][-MAX_HISTORY_MESSAGES:]
        contents = [_to_content(m) for m in history]
        if not contents:
            # Opening turn: no real messages exist yet, but the API requires non-empty `contents`.
            # This synthetic trigger turn is never persisted as part of the conversation.
            contents = [types.Content(role="user", parts=[types.Part(text="(begin conversation)")])]

        response = _get_client().models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=tools.RESPONSE_SCHEMA,
            ),
        )

        parsed = json.loads(response.text) if response.text else {}
        reply_text = (parsed.get("reply") or "").strip()
        tool_calls = tools.apply_tool_calls(parsed, conversation)

        store.append_message(conversation, "assistant", reply_text)
        store.save_conversation(conn, conversation)

        _log_turn(lead_id, clinic_id, system_prompt, contents, response, reply_text, tool_calls)

        return {"reply": reply_text, "tool_calls": tool_calls, "conversation": conversation}
    finally:
        conn.close()
