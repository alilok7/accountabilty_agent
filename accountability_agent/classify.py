"""
classify.py — Classify user messages into action types.

Primary: LLM with a tight JSON-only instruction.
Fallback: keyword heuristic so it works even if the API hiccups.

Types: action_report | excuse | commitment | journal
"""

from __future__ import annotations

import logging
import re

from .llm import LLMClient
from .persona import (
    TASK_EXTRACT_SYSTEM,
    TASK_FEEDBACK_SYSTEM,
    build_task_feedback_prompt,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Recurring-task intent extraction
# ---------------------------------------------------------------------------

_TIME_RE = re.compile(r"^\d{1,2}:\d{2}$")


def detect_task_intent(llm: LLMClient, text: str) -> dict | None:
    """Detect whether *text* asks to create a recurring task. Returns the parsed
    intent dict, or None if it isn't one. Defensive against malformed LLM JSON."""
    result = llm.complete_json(system=TASK_EXTRACT_SYSTEM, prompt=text)
    if not result or not result.get("is_task"):
        return None
    if not result.get("prompt"):
        return None
    # Normalise the time; default to 08:00 if missing/malformed.
    t = str(result.get("schedule_time", "")).strip()
    if not _TIME_RE.match(t):
        t = "08:00"
    # Zero-pad single-digit hour ("8:00" -> "08:00")
    h, m = t.split(":")
    result["schedule_time"] = f"{int(h):02d}:{int(m):02d}"
    result.setdefault("days", "daily")
    result.setdefault("description", "your daily task")
    return result

# Cheap pre-filter: only run the (LLM) feedback detector when the message looks
# like it's tuning how something is produced — keeps normal messages cheap.
_FEEDBACK_HINT = re.compile(
    r"\b(simpl\w*|easier|easy|harder|hard|difficult|too\s+\w+|shorter|longer|"
    r"repeat\w*|same|different|vary|change|instead|less|more|add|include|"
    r"stop|don'?t|boring|complex|complicated|advanced|basic)\b",
    re.IGNORECASE,
)


def looks_like_task_feedback(text: str) -> bool:
    """Cheap regex pre-filter before paying for the LLM feedback detector."""
    return bool(_FEEDBACK_HINT.search(text))


def detect_task_feedback(llm: LLMClient, text: str, tasks: list[dict]) -> dict | None:
    """Detect whether *text* is a standing instruction to change how a recurring
    task is produced. Returns {"task_id": int, "adjustment": str} or None.

    `tasks` is the list of active tasks (so the LLM can attribute the feedback).
    """
    if not tasks:
        return None
    result = llm.complete_json(
        system=TASK_FEEDBACK_SYSTEM,
        prompt=build_task_feedback_prompt(tasks, text),
    )
    if not result or not result.get("is_feedback"):
        return None
    adjustment = str(result.get("adjustment") or "").strip()
    if not adjustment:
        return None

    task_id = result.get("task_id")
    valid_ids = {t["id"] for t in tasks}
    if task_id not in valid_ids:
        # Fall back to the single task if there's only one; otherwise give up.
        if len(tasks) == 1:
            task_id = tasks[0]["id"]
        else:
            return None
    return {"task_id": task_id, "adjustment": adjustment}


CLASSIFY_SYSTEM = """You are a message classifier for an accountability coach bot.
Classify the user's message into exactly ONE of these types:
- "action_report": they DID something (worked out, studied, completed a task)
- "excuse": they DIDN'T do something and are explaining why (skipped, too busy, tired)
- "commitment": they're PROMISING to do something (I will, I'll, I commit, planning to)
- "journal": general venting, reflection, or emotional expression (not about doing/not doing)

Also assign:
- "tags": a list of 1-3 short keyword tags
- "importance": a float 0.0-1.0 (commitments and excuses are high ~0.7-0.9, journal entries lower ~0.3)

Respond with ONLY a JSON object:
{"type": "...", "tags": [...], "importance": 0.X}
"""


# ---------------------------------------------------------------------------
# Keyword fallback
# ---------------------------------------------------------------------------

_EXCUSE_PATTERNS = re.compile(
    r"\b(didn'?t|couldn'?t|can'?t|too busy|too tired|wasn'?t able|"
    r"skipped|missed|forgot|couldn't make it|no time|don'?t feel|"
    r"not today|took a rest|rest day|slept in)\b",
    re.IGNORECASE,
)
_COMMITMENT_PATTERNS = re.compile(
    r"\b(i will|i'?ll|i'?m going to|planning to|commit|promise|"
    r"starting|from now on|gonna|going to start|tomorrow i)\b",
    re.IGNORECASE,
)
_ACTION_PATTERNS = re.compile(
    r"\b(did|done|finished|completed|went|ran|lifted|worked out|"
    r"studied|practiced|hit the gym|just got back|crushed|smashed|"
    r"nailed|achieved|ate clean|cooked)\b",
    re.IGNORECASE,
)


def _keyword_fallback(text: str) -> dict:
    """Heuristic classification when the LLM is unavailable."""
    if _EXCUSE_PATTERNS.search(text):
        return {"type": "excuse", "tags": ["fallback"], "importance": 0.7}
    if _COMMITMENT_PATTERNS.search(text):
        return {"type": "commitment", "tags": ["fallback"], "importance": 0.8}
    if _ACTION_PATTERNS.search(text):
        return {"type": "action_report", "tags": ["fallback"], "importance": 0.6}
    return {"type": "journal", "tags": ["fallback"], "importance": 0.3}


# ---------------------------------------------------------------------------
# Main classifier
# ---------------------------------------------------------------------------

def classify_message(llm: LLMClient, text: str) -> dict:
    """Classify a user message. Returns {type, tags, importance}.

    Uses LLM primary, keyword fallback on failure.
    """
    result = llm.complete_json(system=CLASSIFY_SYSTEM, prompt=text)

    # Validate the result
    valid_types = {"action_report", "excuse", "commitment", "journal"}
    msg_type = result.get("type", "")

    if msg_type not in valid_types:
        logger.warning("LLM returned invalid type '%s'; falling back to keywords", msg_type)
        return _keyword_fallback(text)

    # Ensure tags is a list
    tags = result.get("tags", [])
    if not isinstance(tags, list):
        tags = []

    # Ensure importance is a float
    importance = result.get("importance", 0.5)
    try:
        importance = float(importance)
        importance = max(0.0, min(1.0, importance))
    except (ValueError, TypeError):
        importance = 0.5

    return {"type": msg_type, "tags": tags, "importance": importance}
