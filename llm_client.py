"""Shared Gemini client, used by engine.py (response engine) and summarizer.py (session
summarizer) so both LLM-calling modules share one client/model without importing each other."""
import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

_client = None


def get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set (see .env.example)")
        _client = genai.Client(api_key=api_key)
    return _client
