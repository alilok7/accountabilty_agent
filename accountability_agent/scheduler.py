"""
scheduler.py — Daily check-in, weekly review, and recurring user tasks.

Uses python-telegram-bot's built-in JobQueue (APScheduler) so there's no external
cron dependency. Recurring tasks are (re)registered on startup from the `tasks`
table, so they survive restarts.
"""

from __future__ import annotations

import logging
from datetime import time as dt_time
from zoneinfo import ZoneInfo

from telegram.ext import Application, ContextTypes

from .consolidate import run as run_consolidation
from .memory.db import connect
from .memory.store import (
    active_tasks,
    get_profile,
    get_task,
    mark_task_run,
    recent_episodic,
)
from .llm import get_client
from .persona import ACCOUNTABILITY_SYSTEM, TASK_RUN_SYSTEM, build_task_run_prompt

logger = logging.getLogger(__name__)


def _parse_time(hhmm: str, tz: ZoneInfo) -> dt_time:
    h, m = map(int, hhmm.split(":"))
    return dt_time(hour=h, minute=m, tzinfo=tz)


def register_jobs(application: Application, settings) -> None:
    """Register the daily check-in, weekly review, and all active recurring tasks."""
    tz = ZoneInfo(settings.timezone)
    jq = application.job_queue

    jq.run_daily(daily_checkin, time=_parse_time(settings.checkin_time, tz),
                 data={"settings": settings}, name="daily_checkin")
    logger.info("Daily check-in scheduled at %s %s", settings.checkin_time, settings.timezone)

    jq.run_daily(weekly_review, time=_parse_time(settings.weekly_time, tz),
                 days=(settings.weekly_day,), data={"settings": settings}, name="weekly_review")
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    logger.info("Weekly review scheduled: %s %s %s",
                day_names[settings.weekly_day], settings.weekly_time, settings.timezone)

    # Re-register recurring tasks from the DB (survive restarts).
    conn = connect(settings.database_url)
    try:
        tasks = active_tasks(conn)
    finally:
        conn.close()
    for task in tasks:
        schedule_task(application, settings, task)
    logger.info("Re-registered %d active recurring task(s).", len(tasks))


def schedule_task(application: Application, settings, task: dict) -> None:
    """Register a single recurring task's daily job. Replaces any existing job
    with the same name so re-scheduling is idempotent."""
    tz = ZoneInfo(task.get("timezone") or settings.timezone)
    name = f"task_{task['id']}"
    for old in application.job_queue.get_jobs_by_name(name):
        old.schedule_removal()

    days_field = (task.get("days") or "daily").strip().lower()
    if days_field in ("", "daily"):
        days = tuple(range(7))
    else:
        days = tuple(int(d) for d in days_field.split(",") if d.strip().isdigit())

    application.job_queue.run_daily(
        run_task,
        time=_parse_time(task["schedule_time"], tz),
        days=days or tuple(range(7)),
        data={"settings": settings, "task_id": task["id"]},
        name=name,
    )
    logger.info("Scheduled task #%s '%s' at %s", task["id"], task.get("description"), task["schedule_time"])


# ---------------------------------------------------------------------------
# Job callbacks
# ---------------------------------------------------------------------------

async def daily_checkin(context: ContextTypes.DEFAULT_TYPE) -> None:
    settings = context.job.data["settings"]
    conn = connect(settings.database_url)
    try:
        profile = get_profile(conn)
        if not profile or not profile.get("onboarding_complete") or not profile.get("chat_id"):
            logger.info("Daily check-in skipped: onboarding incomplete or no chat_id.")
            return

        recent = recent_episodic(conn, days=3, types=["commitment", "action_report", "excuse"], limit=10)
        llm = get_client(settings)
        memory_context = ""
        if recent:
            memory_context = "\n\nRecent activity:\n"
            for entry in recent:
                ts = (entry.get("timestamp") or "")[:10]
                memory_context += f'- [{ts}] ({entry["type"]}) {entry["content"]}\n'

        goals = profile.get("goals", "their goals")
        if isinstance(goals, list):
            goals = ", ".join(goals)

        checkin_prompt = f"""Generate a brief daily check-in message (2-3 sentences max).
The user's goal: {goals}
{memory_context}

Reference specific recent commitments or actions. Ask what they're doing today.
Be direct, not chatty. This is a push notification — keep it punchy."""

        reply = llm.complete(system=ACCOUNTABILITY_SYSTEM, messages=[{"role": "user", "content": checkin_prompt}])
        await context.bot.send_message(chat_id=profile["chat_id"], text=f"⏰ Daily check-in\n\n{reply}")
        logger.info("Daily check-in sent to chat %s", profile["chat_id"])
    except Exception as e:
        logger.error("Daily check-in failed: %s", e, exc_info=True)
    finally:
        conn.close()


async def weekly_review(context: ContextTypes.DEFAULT_TYPE) -> None:
    settings = context.job.data["settings"]
    conn = connect(settings.database_url)
    try:
        profile = get_profile(conn)
        if not profile or not profile.get("onboarding_complete") or not profile.get("chat_id"):
            logger.info("Weekly review skipped: onboarding incomplete or no chat_id.")
            return
        llm = get_client(settings)
        review_text = run_consolidation(conn, llm)
        await context.bot.send_message(chat_id=profile["chat_id"], text=f"📊 Weekly Review\n\n{review_text}")
        logger.info("Weekly review sent to chat %s", profile["chat_id"])
    except Exception as e:
        logger.error("Weekly review failed: %s", e, exc_info=True)
    finally:
        conn.close()


async def run_task(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Fire a recurring task: generate its content and send it."""
    settings = context.job.data["settings"]
    task_id = context.job.data["task_id"]
    conn = connect(settings.database_url)
    try:
        task = get_task(conn, task_id)
        if not task or not task.get("active"):
            logger.info("Task #%s skipped (missing or inactive).", task_id)
            return
        profile = get_profile(conn)
        if not profile or not profile.get("chat_id"):
            logger.info("Task #%s skipped: no chat_id.", task_id)
            return

        llm = get_client(settings)
        content = llm.complete(
            system=TASK_RUN_SYSTEM,
            messages=[{"role": "user", "content": build_task_run_prompt(task["description"], task["prompt"])}],
        )
        await context.bot.send_message(chat_id=profile["chat_id"], text=content)
        mark_task_run(conn, task_id)
        logger.info("Task #%s '%s' delivered.", task_id, task.get("description"))
    except Exception as e:
        logger.error("Task #%s failed: %s", task_id, e, exc_info=True)
    finally:
        conn.close()
