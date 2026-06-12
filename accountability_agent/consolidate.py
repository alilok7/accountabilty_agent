"""
consolidate.py — Weekly pattern consolidation.

Summarizes the past week's episodic entries into derived patterns
(e.g. "skips Mondays", "blames work travel") and generates a review
message with wins, slips, and a prompt to renegotiate commitments.
"""

from __future__ import annotations

import logging

import psycopg

from .llm import LLMClient
from .memory.store import add_derived, recent_episodic, get_profile

logger = logging.getLogger(__name__)

CONSOLIDATION_SYSTEM = """You are analyzing a week of accountability data for a user.
Your job is to:
1. Identify PATTERNS — recurring behaviors, excuses, strong days, weak days.
2. Summarize WINS — what they actually did well.
3. Summarize SLIPS — what they missed or made excuses about.
4. Suggest whether they should ADJUST their commitments (up or down).

Be specific. Name dates and actions. Don't be vague."""


def run(
    conn: psycopg.Connection,
    llm: LLMClient,
) -> str:
    """Run weekly consolidation. Returns the review message text."""
    profile = get_profile(conn) or {}
    entries = recent_episodic(conn, days=7)

    if not entries:
        return "No activity this week. That's a pattern worth noticing. What happened?"

    # Build a summary of the week's entries for the LLM
    entries_text = ""
    for entry in entries:
        ts = entry.get("timestamp", "")[:10]
        entries_text += f'[{ts}] ({entry["type"]}) {entry["content"]}\n'

    goals = profile.get("goals", "not set")
    if isinstance(goals, list):
        goals = ", ".join(goals)

    # Step 1: Extract patterns via LLM
    pattern_prompt = f"""Here is this user's activity for the past week:

{entries_text}

Their goal: {goals}

Identify 2-4 specific behavioral PATTERNS from this data.
For each pattern, name the evidence (which entries support it).

Respond with ONLY a JSON object:
{{
  "patterns": [
    {{"pattern": "description of pattern", "evidence_summary": "which entries show this"}},
    ...
  ]
}}"""

    pattern_result = llm.complete_json(system=CONSOLIDATION_SYSTEM, prompt=pattern_prompt)
    patterns = pattern_result.get("patterns", [])

    # Store derived patterns
    for p in patterns:
        if isinstance(p, dict) and p.get("pattern"):
            add_derived(conn, p["pattern"], p.get("evidence_summary"))
            logger.info("Derived pattern: %s", p["pattern"])

    # Step 2: Generate the review message
    patterns_text = ""
    if patterns:
        patterns_text = "\n\nPatterns I found:\n"
        for p in patterns:
            if isinstance(p, dict):
                patterns_text += f'- {p.get("pattern", "?")}\n'

    review_prompt = f"""Write a weekly review message for this user.

Their goal: {goals}
Their week's activity:
{entries_text}
{patterns_text}

The review should:
1. Open with their biggest WIN this week (be specific, cite a date/action).
2. Name their biggest SLIP or pattern of avoidance (be specific).
3. Mention any patterns you noticed.
4. End by asking them to confirm or adjust their commitments for next week.

Keep it to 4-6 sentences. Be direct. Use "you" language."""

    review = llm.complete(
        system=CONSOLIDATION_SYSTEM,
        messages=[{"role": "user", "content": review_prompt}],
    )

    return review
