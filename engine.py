"""The response engine: one OpenAI call per turn, tool execution, persistence, and logging.

Deliberately not a framework -- this is the entire orchestration loop. A turn is: load the
conversation, build the system prompt + capped history, make exactly one chat completion call
with structured JSON output, apply any tool calls to conversation state, persist, log, return.
"""
import json
import os
import uuid
from datetime import datetime, timezone

from dotenv import load_dotenv
from openai import OpenAI

import config
import prompt as prompt_mod
import store
import tools

load_dotenv()

MODEL_NAME = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")
MAX_HISTORY_MESSAGES = 30  # safety net against unbounded context growth, not a compression system
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
LOG_PATH = os.path.join(LOG_DIR, "turns.jsonl")

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set (see .env.example)")
        _client = OpenAI(api_key=api_key)
    return _client


def _to_message(message):
    role = "assistant" if message["role"] == "assistant" else "user"
    return {"role": role, "content": message["text"]}


def _log_turn(lead_id, clinic_id, system_prompt, messages_sent, response, reply_text, tool_calls):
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
            {"role": m["role"], "text": m["content"]}
            for m in messages_sent
            if m["role"] != "system"
        ],
        "reply_text": reply_text,
        "tool_calls": tool_calls,
        "raw_response": raw_response,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def generate_structured(system_prompt, user_messages, response_schema, schema_name):
    """One chat completion with JSON schema response format. user_messages are OpenAI message
    dicts (role/content) excluding the system message."""
    messages = [{"role": "system", "content": system_prompt}, *user_messages]
    response = _get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": response_schema,
            },
        },
    )
    content = response.choices[0].message.content or "{}"
    return response, json.loads(content)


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
        messages = [_to_message(m) for m in history]
        if not messages:
            # Opening turn: no real messages exist yet, but the API requires a non-empty user turn.
            # This synthetic trigger turn is never persisted as part of the conversation.
            messages = [{"role": "user", "content": "(begin conversation)"}]

        response, parsed = generate_structured(
            system_prompt,
            messages,
            tools.RESPONSE_SCHEMA,
            "counsellor_turn",
        )
        reply_text = (parsed.get("reply") or "").strip()
        tool_calls = tools.apply_tool_calls(parsed, conversation)

        store.append_message(conversation, "assistant", reply_text)
        store.save_conversation(conn, conversation)

        _log_turn(lead_id, clinic_id, system_prompt, messages, response, reply_text, tool_calls)

        return {"reply": reply_text, "tool_calls": tool_calls, "conversation": conversation}
    finally:
        conn.close()
