"""
bot.py — Main entry point for the Accountability Agent Telegram bot.

Wires together all modules:
  - Config, LLM client, Postgres + pgvector, Gemini embeddings
  - Command handlers: /start, /goal, /status, /journal, /coach, /checkin, /tasks
  - Message handlers: text, photo, document
  - Scheduled jobs: daily check-in, weekly review, recurring user tasks

Security: only responds to the configured TELEGRAM_USER_ID.

Run with: python -m accountability_agent
"""

from __future__ import annotations

import logging

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .config import load_settings
from .coach import handle_user_message
from .llm import get_client
from .media import handle_media
from .memory.db import connect, init_db
from .memory.embeddings import init_embeddings
from .memory.store import (
    active_tasks,
    deactivate_task,
    get_profile,
    get_task,
    set_mode,
    upsert_profile,
)
from .scheduler import register_jobs, schedule_task

logging.basicConfig(
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# Globals (set at startup)
_settings = None
_llm = None


def _get_conn():
    return connect(_settings.database_url)


def _is_authorized(update: Update) -> bool:
    user = update.effective_user
    if user is None or user.id != _settings.telegram_user_id:
        logger.warning("Unauthorized access attempt from user %s", user.id if user else "unknown")
        return False
    return True


def _make_schedule_cb(application: Application, conn):
    """Return a callback (task_id -> None) that registers a confirmed task's job."""
    def cb(task_id: int) -> None:
        task = get_task(conn, task_id)
        if task:
            schedule_task(application, _settings, task)
    return cb


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        await update.message.reply_text("🔒 This bot is private.")
        return
    conn = _get_conn()
    try:
        user_id = update.effective_user.id
        chat_id = update.effective_chat.id
        if get_profile(conn) is None:
            upsert_profile(conn, user_id=user_id, chat_id=chat_id)
            logger.info("New profile created for user %d, chat %d", user_id, chat_id)
        else:
            upsert_profile(conn, chat_id=chat_id)
        await update.message.reply_text(
            "Hey! I'm your accountability coach. 💪\n\n"
            "Tell me — what are you working on? What's the goal you want to stay on track with?\n\n"
            "Just talk to me naturally. I'll figure out the rest."
        )
    finally:
        conn.close()


async def cmd_goal(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    text = " ".join(context.args) if context.args else ""
    if not text:
        await update.message.reply_text("Usage: /goal <your new goal>")
        return
    conn = _get_conn()
    try:
        upsert_profile(conn, goals=text)
        await update.message.reply_text(f"🎯 Goal updated: {text}\n\nI'll hold you to it.")
    finally:
        conn.close()


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    conn = _get_conn()
    try:
        profile = get_profile(conn)
        if not profile:
            await update.message.reply_text("No profile yet. Use /start first.")
            return

        from .memory.store import recent_episodic
        recent = recent_episodic(conn, types=["commitment"], limit=5)

        goals = profile.get("goals", "Not set")
        if isinstance(goals, list):
            goals = ", ".join(goals)
        stats = profile.get("current_stats", "Not set")
        if isinstance(stats, dict):
            stats = ", ".join(f"{k}: {v}" for k, v in stats.items())
        mode = profile.get("mode", "accountability")
        schedule = profile.get("schedule", "Not set")

        status_text = (
            f"📋 Your Profile\n\n"
            f"🎯 Goal: {goals}\n"
            f"📊 Current stats: {stats}\n"
            f"📅 Schedule: {schedule}\n"
            f"⚙️ Mode: {mode}\n"
        )
        if recent:
            status_text += "\n📌 Recent commitments:\n"
            for entry in recent:
                ts = (entry.get("timestamp") or "")[:10]
                status_text += f"  • [{ts}] {entry['content']}\n"
        # Plain text (no parse_mode) — content can contain *, _, [ which would
        # make Telegram's Markdown parser reject the whole message.
        await update.message.reply_text(status_text)
    finally:
        conn.close()


async def cmd_journal(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    conn = _get_conn()
    try:
        set_mode(conn, "journal")
        await update.message.reply_text(
            "📓 Journal mode activated.\n\n"
            "Speak freely — I'll listen and store, no judgment, no pushing.\n"
            "Use /coach when you want me to hold you accountable again."
        )
    finally:
        conn.close()


async def cmd_coach(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    conn = _get_conn()
    try:
        set_mode(conn, "accountability")
        await update.message.reply_text(
            "💪 Accountability mode is back on.\n\nNo more free passes. Let's get to work."
        )
    finally:
        conn.close()


async def cmd_tasks(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """List recurring tasks, or cancel one: /tasks  |  /tasks cancel <id>."""
    if not _is_authorized(update):
        return
    conn = _get_conn()
    try:
        args = context.args or []
        if len(args) >= 2 and args[0].lower() == "cancel" and args[1].isdigit():
            ok = deactivate_task(conn, int(args[1]))
            await update.message.reply_text(
                f"🗑️ Task #{args[1]} cancelled." if ok else f"No active task #{args[1]} found."
            )
            return

        tasks = active_tasks(conn)
        if not tasks:
            await update.message.reply_text(
                "No recurring tasks yet. Just tell me something like:\n"
                '"give me 5 vocab words in sentences every day at 8am".'
            )
            return
        lines = ["🔁 Your recurring tasks:\n"]
        for t in tasks:
            lines.append(f"  • #{t['id']} — {t['description']} (daily at {t['schedule_time']})")
        lines.append("\nCancel one with: /tasks cancel <id>")
        await update.message.reply_text("\n".join(lines))
    finally:
        conn.close()


async def cmd_checkin(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Debug: trigger a daily check-in immediately."""
    if not _is_authorized(update):
        return
    conn = _get_conn()
    try:
        profile = get_profile(conn)
        if not profile or not profile.get("onboarding_complete"):
            await update.message.reply_text("Complete onboarding first with /start.")
            return

        from .memory.store import recent_episodic
        from .persona import ACCOUNTABILITY_SYSTEM

        recent = recent_episodic(conn, days=3, types=["commitment", "action_report", "excuse"], limit=10)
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
Be direct, not chatty."""

        reply = _llm.complete(system=ACCOUNTABILITY_SYSTEM, messages=[{"role": "user", "content": checkin_prompt}])
        await update.message.reply_text(f"⏰ Daily check-in\n\n{reply}")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Message handlers
# ---------------------------------------------------------------------------

async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    conn = _get_conn()
    try:
        reply = await handle_user_message(
            conn=conn,
            llm=_llm,
            text=update.message.text,
            user_id=update.effective_user.id,
            schedule_task=_make_schedule_cb(context.application, conn),
        )
        await update.message.reply_text(reply)
    except Exception as e:
        logger.error("Error handling text: %s", e, exc_info=True)
        await update.message.reply_text("Something went wrong on my end. Try again.")
    finally:
        conn.close()


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    conn = _get_conn()
    try:
        photo = update.message.photo[-1]
        file = await context.bot.get_file(photo.file_id)
        file_bytes = await file.download_as_bytearray()
        reply = await handle_media(conn, _llm, bytes(file_bytes), "image/jpeg", update.message.caption)
        await update.message.reply_text(reply)
    except Exception as e:
        logger.error("Error handling photo: %s", e, exc_info=True)
        await update.message.reply_text("I had trouble with that photo. Could you describe what it shows instead?")
    finally:
        conn.close()


async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    conn = _get_conn()
    try:
        doc = update.message.document
        if doc.file_size and doc.file_size > 15 * 1024 * 1024:
            await update.message.reply_text(
                "That file is too large (max ~15 MB). Could you describe its contents instead?"
            )
            return
        file = await context.bot.get_file(doc.file_id)
        file_bytes = await file.download_as_bytearray()
        mime_type = doc.mime_type or "application/octet-stream"
        reply = await handle_media(conn, _llm, bytes(file_bytes), mime_type, update.message.caption)
        await update.message.reply_text(reply)
    except Exception as e:
        logger.error("Error handling document: %s", e, exc_info=True)
        await update.message.reply_text("I had trouble reading that file. Could you describe its contents instead?")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    global _settings, _llm

    _settings = load_settings()
    logger.info("Settings loaded. Provider: %s, Model: %s", _settings.llm_provider, _settings.llm_model)

    init_embeddings(_settings.gemini_api_key, _settings.embed_model)
    init_db(_settings.database_url)
    logger.info("Postgres ready.")

    _llm = get_client(_settings)
    logger.info("LLM client ready (%s)", _settings.llm_provider)

    app = Application.builder().token(_settings.telegram_token).build()

    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("goal", cmd_goal))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("journal", cmd_journal))
    app.add_handler(CommandHandler("coach", cmd_coach))
    app.add_handler(CommandHandler("tasks", cmd_tasks))
    app.add_handler(CommandHandler("checkin", cmd_checkin))

    # Order matters: specific before general.
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.Document.ALL, on_document))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))

    register_jobs(app, _settings)

    logger.info("🚀 Bot starting — polling for messages...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
