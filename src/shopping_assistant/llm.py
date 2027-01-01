"""Language model access. OpenRouter serves models of several companies through one API and one key.

Any other service with an OpenAI-compatible Responses API works too: set LLM_BASE_URL and the model names.
"""

import os
import threading
import time
from collections import Counter

import openai

BASE_URL = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
ASSISTANT_MODEL = os.environ.get("ASSISTANT_MODEL", "openai/gpt-6.2-sol")
SHOPPER_MODEL = os.environ.get("SHOPPER_MODEL", "openai/gpt-6.2-sol")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "anthropic/claude-opus-5.6")
FACT_CHECK_MODEL = os.environ.get("FACT_CHECK_MODEL", "anthropic/claude-haiku-5.5")

# Optional limit per model. New OpenRouter accounts get 20 requests a minute, and a test run would exceed that.
REQUESTS_PER_MINUTE = float(os.environ.get("LLM_REQUESTS_PER_MINUTE", 0))

spent: Counter[str] = Counter()  # US dollars by role since the process started
_next_slot: dict[str, float] = {}
_lock = threading.Lock()


def make_client(**options) -> openai.OpenAI:
    """Reads the key from OPENROUTER_API_KEY."""
    return openai.OpenAI(base_url=BASE_URL, api_key=os.environ.get("OPENROUTER_API_KEY"), timeout=90, **options)


def wait_turn(model: str):
    """Spread the calls to one model evenly over time when a limit is set."""
    if not REQUESTS_PER_MINUTE:
        return
    with _lock:
        slot = max(time.monotonic(), _next_slot.get(model, 0.0))
        _next_slot[model] = slot + 60 / REQUESTS_PER_MINUTE
    time.sleep(max(0.0, slot - time.monotonic()))


def record_cost(role: str, response) -> float:
    """OpenRouter reports the price of every call. Other services may not, and then this is 0."""
    cost = getattr(response.usage, "cost", None) or 0.0
    with _lock:
        spent[role] += cost
    return cost
