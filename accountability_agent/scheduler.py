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

from datetime import datetime, timezone

from .consolidate import run as run_consolidation
from .memory.db import connect
from .memory.store import (
    active_tasks,
    add_episodic,
    days_since_last_user_message,
    get_profile,
    get_task,
    mark_task_run,
    recent_episodic,
    recent_task_outputs,
)
from .llm import LLMClient, get_client
from .persona import (
    CHECKIN_SYSTEM,
    TASK_RUN_SYSTEM,
    build_checkin_prompt,
    build_task_run_prompt,
)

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

def generate_checkin_text(conn, llm: LLMClient) -> str:
    """Build a silence-aware daily check-in. Shared by the scheduled job and the
    /checkin command so both behave identically.

    Reads how many days it's been since the user last said anything and adapts the
    tone — from a light nudge to a pointed "it's been N days, are you even doing this?".
    """
    profile = get_profile(conn)
    recent = recent_episodic(conn, days=7, types=["commitment", "action_report", "excuse"], limit=10)
    memory_context = ""
    if recent:
        memory_context = "\nRecent activity:\n"
        for entry in recent:
            ts = (entry.get("timestamp") or "")[:10]
            memory_context += f'- [{ts}] ({entry["type"]}) {entry["content"]}\n'

    goals = (profile or {}).get("goals", "their goals")
    if isinstance(goals, list):
        goals = ", ".join(goals)

    days_silent = days_since_last_user_message(conn)
    today_str = datetime.now(timezone.utc).strftime("%A, %d %B %Y")
    prompt = build_checkin_prompt(goals, memory_context, days_silent, today_str)
    return llm.complete(system=CHECKIN_SYSTEM, messages=[{"role": "user", "content": prompt}])


async def daily_checkin(context: ContextTypes.DEFAULT_TYPE) -> None:
    settings = context.job.data["settings"]
    conn = connect(settings.database_url)
    try:
        profile = get_profile(conn)
        if not profile or not profile.get("onboarding_complete") or not profile.get("chat_id"):
            logger.info("Daily check-in skipped: onboarding incomplete or no chat_id.")
            return

        llm = get_client(settings)
        reply = generate_checkin_text(conn, llm)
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

        # Pull what we've already sent (so we don't repeat) and the user's standing
        # adjustments (chat feedback like "use simpler sentences"), plus today's date.
        recent_outputs = recent_task_outputs(conn, task_id, limit=30)
        today_str = datetime.now(timezone.utc).strftime("%A, %d %B %Y")
        day_number = (task.get("run_count") or 0) + 1

        llm = get_client(settings)
        content = llm.complete(
            system=TASK_RUN_SYSTEM,
            messages=[{"role": "user", "content": build_task_run_prompt(
                description=task["description"],
                prompt=task["prompt"],
                adjustments=task.get("adjustments") or "",
                recent_outputs=recent_outputs,
                today_str=today_str,
                day_number=day_number,
            )}],
        )
        await context.bot.send_message(chat_id=profile["chat_id"], text=content)
        # Record what we sent so future runs can avoid repeating it. embed=False:
        # task output shouldn't pollute semantic recall or burn embedding quota.
        add_episodic(conn, type_="task_output", content=content,
                     tags=[f"task:{task_id}"], importance=0.1, embed=False)
        mark_task_run(conn, task_id)
        logger.info("Task #%s '%s' delivered (day #%d).", task_id, task.get("description"), day_number)
    except Exception as e:
        logger.error("Task #%s failed: %s", task_id, e, exc_info=True)
    finally:
        conn.close()
