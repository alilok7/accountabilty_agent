"""
coach.py — The central decision engine.

Routes each user message through the appropriate path:
  1. Onboarding (if not complete)
  2. Pending confirmation (media interpretation OR a recurring task) — yes/no
  3. Recurring-task creation intent ("give me 5 vocab words every day at 8am")
  4. Journal mode (store without judgment)
  5. Accountability mode (classify → store → retrieve → confront/encourage)

Confrontation is driven by retrieved memories containing prior commitments that the
current excuse contradicts. Recent dialogue is included for conversational continuity.
"""

from __future__ import annotations

import logging
import re

import psycopg

from .classify import (
    classify_message,
    detect_task_feedback,
    detect_task_intent,
    looks_like_task_feedback,
)
from .llm import LLMClient
from .memory.store import (
    active_tasks,
    add_episodic,
    add_task,
    append_task_adjustment,
    get_pending_action,
    get_profile,
    recent_episodic,
    set_pending_action,
)
from .memory.retrieval import recall
from .onboarding import handle_onboarding
from .persona import JOURNAL_SYSTEM, build_coach_prompt

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Affirmative / negative detection for confirmations
# ---------------------------------------------------------------------------

_YES = re.compile(r"^\s*(yes|yeah|yep|yup|y|sure|ok|okay|correct|right|do it|log it|confirm|👍)\s*[.!]?\s*$", re.IGNORECASE)
_NO = re.compile(r"^\s*(no|nah|nope|n|wrong|incorrect|don'?t|cancel|discard|nevermind|👎)\s*[.!]?\s*$", re.IGNORECASE)

# Cheap pre-filter: only run the (LLM) task extractor when the message looks
# like it's asking for something recurring/scheduled — keeps normal messages cheap.
_TASK_HINT = re.compile(
    r"\b(every\s*day|everyday|each\s*day|daily|every\s*morning|every\s*night|"
    r"each\s*morning|each\s*night|every\s*week|weekly|remind\s*me|send\s*me)\b",
    re.IGNORECASE,
)


def _is_affirmative(text: str) -> bool:
    return bool(_YES.match(text.strip()))


def _is_negative(text: str) -> bool:
    return bool(_NO.match(text.strip()))


# ---------------------------------------------------------------------------
# Pending confirmation resolution (media OR task)
# ---------------------------------------------------------------------------

def _resolve_pending(conn: psycopg.Connection, text: str, schedule_task=None) -> str:
    """Handle a yes/no response to a staged media interpretation or task."""
    pending = get_pending_action(conn)
    if pending is None:
        return ""

    kind = pending.get("kind", "media")

    if _is_affirmative(text):
        if kind == "task":
            task_id = add_task(
                conn,
                description=pending["description"],
                prompt=pending["prompt"],
                schedule_time=pending["schedule_time"],
                days=pending.get("days", "daily"),
                timezone_name=pending.get("timezone"),
            )
            set_pending_action(conn, None)
            if schedule_task is not None:
                schedule_task(task_id)
            logger.info("Recurring task #%d created: %s", task_id, pending["description"])
            return (
                f"Done. I'll send you \"{pending['description']}\" "
                f"every day at {pending['schedule_time']}. "
                f"Manage it anytime with /tasks."
            )
        # media
        eid, _ = add_episodic(
            conn,
            type_=pending["type"],
            content=pending["content"],
            tags=pending.get("tags"),
            importance=pending.get("importance", 0.6),
        )
        set_pending_action(conn, None)
        logger.info("Media confirmed and logged as episodic #%d", eid)
        return "Logged — that's on the record now. Keep it up."

    if _is_negative(text):
        set_pending_action(conn, None)
        logger.info("Pending %s rejected by user.", kind)
        if kind == "task":
            return "No problem — I won't set that up. Tell me again if you change your mind."
        return "Got it — scrapped. Tell me what actually happened, or just move on."

    # Ambiguous — re-ask
    if kind == "task":
        return (
            f"Just to confirm — \"{pending['description']}\" every day at "
            f"{pending['schedule_time']}? **yes** or **no**?"
        )
    return (
        f"I read that as: \"{pending['content']}\"\n\n"
        "Should I log it? Just say **yes** or **no**."
    )


# ---------------------------------------------------------------------------
# Main handler
# ---------------------------------------------------------------------------

async def handle_user_message(
    conn: psycopg.Connection,
    llm: LLMClient,
    text: str,
    user_id: int,
    schedule_task=None,
) -> str:
    """Process a user text message and return the bot's reply.

    schedule_task: optional callback (task_id -> None) that registers a confirmed
    recurring task's job on the live JobQueue. Provided by bot.py.
    """
    profile = get_profile(conn)

    # 0. Still onboarding?
    if profile is None or not profile.get("onboarding_complete"):
        return await handle_onboarding(conn, llm, text, user_id)

    # 1. Pending confirmation (media or task)?
    if get_pending_action(conn) is not None:
        return _resolve_pending(conn, text, schedule_task=schedule_task)

    # 2. Recurring-task creation intent?
    if _TASK_HINT.search(text):
        intent = detect_task_intent(llm, text)
        if intent and intent.get("is_task") and intent.get("schedule_time"):
            set_pending_action(conn, {
                "kind": "task",
                "description": intent.get("description", "your daily task"),
                "prompt": intent["prompt"],
                "schedule_time": intent["schedule_time"],
                "days": intent.get("days", "daily"),
            })
            return (
                f"Got it — \"{intent.get('description', 'that')}\" every day at "
                f"{intent['schedule_time']}. Want me to set that up? (yes/no)"
            )

    # 2b. Chat-driven tuning of an existing recurring task?
    #     e.g. "make the vocab sentences simpler", "stop repeating words".
    #     Persisted to the task so it applies every day, not just once.
    if looks_like_task_feedback(text):
        tasks = active_tasks(conn)
        if tasks:
            fb = detect_task_feedback(llm, text, tasks)
            if fb:
                append_task_adjustment(conn, fb["task_id"], fb["adjustment"])
                add_episodic(conn, type_="agent_message",
                             content=f"(task #{fb['task_id']} adjustment saved: {fb['adjustment']})",
                             importance=0.2, embed=False)
                logger.info("Task #%s adjustment saved: %s", fb["task_id"], fb["adjustment"])
                return (
                    f"Got it — from now on: {fb['adjustment']} "
                    f"I'll apply that to every future delivery, starting with the next one."
                )

    # 3. Journal mode — store without judgment
    if profile.get("mode") == "journal":
        add_episodic(conn, type_="journal", content=text, importance=0.3)
        return llm.complete(system=JOURNAL_SYSTEM, messages=[{"role": "user", "content": text}])

    # 4. Accountability mode — the full loop
    # a. Recent dialogue (for continuity) — fetch BEFORE storing the new message
    history = recent_episodic(conn, types=["agent_message", "commitment", "excuse", "action_report", "journal"], limit=5)

    # b. Classify + store
    cls = classify_message(llm, text)
    logger.info("Classified as: %s (importance=%.2f)", cls["type"], cls["importance"])
    add_episodic(conn, type_=cls["type"], content=text, tags=cls.get("tags"), importance=cls["importance"])

    # c. Retrieve relevant memories (semantic + recency + importance)
    retrieved = recall(conn, text, k=5)

    # d. Build prompt + respond
    system_prompt, messages = build_coach_prompt(profile, retrieved, cls, text, history=history)
    reply = llm.complete(system=system_prompt, messages=messages)

    # e. Store the agent's reply too
    add_episodic(conn, type_="agent_message", content=reply, importance=0.2)
    return reply
