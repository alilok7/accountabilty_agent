"""
onboarding.py — Guided-but-natural intake (Learned Rule #1).

The agent holds a real conversation; we extract the structured profile in the
background and only nudge toward what is still missing. No rigid step-machine,
no fixed-format questions.

Flow:
  1. User sends text during onboarding (onboarding_complete == 0).
  2. We call the LLM with ONBOARDING_SYSTEM + known/missing fields + user text.
  3. LLM returns JSON: {extracted: {}, reply: str, complete: bool}.
  4. We upsert extracted fields to profile.
  5. If complete (model says so OR all fields non-empty), flip onboarding_complete.
"""

from __future__ import annotations

import logging

import psycopg

from .llm import LLMClient
from .memory.store import get_profile, upsert_profile, set_onboarding_complete
from .persona import ONBOARDING_SYSTEM, build_onboarding_prompt

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = ["goals", "target_metrics", "current_stats", "schedule", "persona_prefs"]


def _still_missing(conn: psycopg.Connection) -> list[str]:
    """Return list of required profile fields that are still empty."""
    profile = get_profile(conn)
    if profile is None:
        return REQUIRED_FIELDS[:]
    return [f for f in REQUIRED_FIELDS if not profile.get(f)]


async def handle_onboarding(
    conn: psycopg.Connection,
    llm: LLMClient,
    user_text: str,
    user_id: int,
) -> str:
    """Process a message during the onboarding phase.

    Returns the bot's reply text.
    """
    profile = get_profile(conn) or {}
    known = {f: profile.get(f) for f in REQUIRED_FIELDS}
    missing = [f for f in REQUIRED_FIELDS if not known.get(f)]

    # Build the onboarding prompt and get JSON response
    prompt = build_onboarding_prompt(known, missing, user_text)
    result = llm.complete_json(system=ONBOARDING_SYSTEM, prompt=prompt)

    # Extract and upsert any new fields
    extracted = result.get("extracted", {})
    if extracted and isinstance(extracted, dict):
        # Only upsert known field names
        valid_fields = {k: v for k, v in extracted.items() if k in REQUIRED_FIELDS and v}
        if valid_fields:
            upsert_profile(conn, user_id=user_id, **valid_fields)
            logger.info("Onboarding extracted fields: %s", list(valid_fields.keys()))

    reply = result.get("reply", "")
    if not reply:
        # Fallback: if JSON extraction failed, do a plain completion
        reply = llm.complete(
            system=ONBOARDING_SYSTEM,
            messages=[{"role": "user", "content": user_text}],
        )

    # Check completion
    model_says_complete = result.get("complete", False)
    still_missing = _still_missing(conn)

    if model_says_complete or not still_missing:
        set_onboarding_complete(conn, True)
        logger.info("Onboarding complete! All fields covered.")
        # Append a natural transition if the model didn't already
        if "ready" not in reply.lower() and "coach" not in reply.lower() and "start" not in reply.lower():
            reply += "\n\nAlright, I've got everything I need. Let's get to work. 💪"

    return reply
