"""
config.py — Load settings from .env into a frozen dataclass.
Fail fast with a clear message if a required var is missing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    telegram_token: str
    telegram_user_id: int
    gemini_api_key: str
    llm_provider: str
    llm_model: str
    embed_model: str
    database_url: str
    checkin_time: str
    timezone: str
    weekly_day: int
    weekly_time: str


def load_settings() -> Settings:
    """Load settings from .env and validate."""
    load_dotenv()

    def _require(key: str) -> str:
        val = os.getenv(key)
        if not val:
            raise SystemExit(f"❌ Missing required env var: {key}  — check your .env file.")
        return val

    return Settings(
        telegram_token=_require("TELEGRAM_BOT_TOKEN"),
        telegram_user_id=int(_require("TELEGRAM_USER_ID")),
        gemini_api_key=_require("GEMINI_API_KEY"),
        llm_provider=os.getenv("LLM_PROVIDER", "gemini"),
        llm_model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        embed_model=os.getenv("EMBED_MODEL", "gemini-embedding-001"),
        database_url=_require("DATABASE_URL"),
        checkin_time=os.getenv("CHECKIN_TIME", "09:00"),
        timezone=os.getenv("TIMEZONE", "Asia/Kolkata"),
        weekly_day=int(os.getenv("WEEKLY_DAY", "6")),
        weekly_time=os.getenv("WEEKLY_TIME", "18:00"),
    )
