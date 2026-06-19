"""
memory/store.py — CRUD for profile, episodic, derived, and tasks (Postgres).

JSON columns are JSONB (psycopg adapts dict/list/str ↔ Python objects). Timestamps
are TIMESTAMPTZ but are returned to callers as ISO strings, so downstream code that
slices `timestamp[:10]` or calls `datetime.fromisoformat(...)` keeps working
unchanged from the v1 SQLite version.

add_episodic now also computes + stores the pgvector embedding (semantic memory and
structured memory live in the same row), so callers no longer manage a separate
vector store.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import psycopg
from psycopg.types.json import Jsonb
from pgvector import Vector

from . import embeddings

logger = logging.getLogger(__name__)

_JSON_PROFILE_COLS = ("goals", "target_metrics", "current_stats", "pending_action")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now() -> datetime:
    return datetime.now(timezone.utc)


def _clean(row: dict | None) -> dict | None:
    """Convert datetime values to ISO strings so callers see strings (v1 parity)."""
    if row is None:
        return None
    out = dict(row)
    for k, v in out.items():
        if isinstance(v, datetime):
            out[k] = v.isoformat()
    return out


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------

def get_profile(conn: psycopg.Connection) -> dict | None:
    row = conn.execute("SELECT * FROM profile LIMIT 1").fetchone()
    return _clean(row)


def upsert_profile(conn: psycopg.Connection, user_id: int | None = None, **fields: Any) -> None:
    """Insert or update profile fields. Only touches columns present in *fields*."""
    # Wrap JSON columns for JSONB.
    for col in _JSON_PROFILE_COLS:
        if col in fields and fields[col] is not None:
            fields[col] = Jsonb(fields[col])

    fields["updated_at"] = _now()

    existing = conn.execute("SELECT user_id FROM profile LIMIT 1").fetchone()
    if existing is None:
        if user_id is None:
            raise ValueError("user_id required for first profile insert")
        fields["user_id"] = user_id
        cols = ", ".join(fields.keys())
        placeholders = ", ".join(["%s"] * len(fields))
        conn.execute(f"INSERT INTO profile ({cols}) VALUES ({placeholders})", list(fields.values()))
    else:
        set_clause = ", ".join(f"{k} = %s" for k in fields.keys())
        conn.execute(f"UPDATE profile SET {set_clause}", list(fields.values()))
    conn.commit()


def set_mode(conn: psycopg.Connection, mode: str) -> None:
    conn.execute("UPDATE profile SET mode = %s, updated_at = %s", (mode, _now()))
    conn.commit()


def set_onboarding_complete(conn: psycopg.Connection, complete: bool) -> None:
    conn.execute(
        "UPDATE profile SET onboarding_complete = %s, updated_at = %s",
        (bool(complete), _now()),
    )
    conn.commit()


def set_pending_action(conn: psycopg.Connection, action: dict | None) -> None:
    val = Jsonb(action) if action is not None else None
    conn.execute("UPDATE profile SET pending_action = %s, updated_at = %s", (val, _now()))
    conn.commit()


def get_pending_action(conn: psycopg.Connection) -> dict | None:
    row = conn.execute("SELECT pending_action FROM profile LIMIT 1").fetchone()
    if row is None:
        return None
    return row["pending_action"]  # JSONB → Python dict or None


# ---------------------------------------------------------------------------
# Episodic
# ---------------------------------------------------------------------------

def add_episodic(
    conn: psycopg.Connection,
    type_: str,
    content: str,
    tags: list[str] | None = None,
    importance: float = 0.5,
    embed: bool = True,
) -> tuple[int, str]:
    """Insert an episodic row (with its embedding) and return (id, timestamp_iso).

    Set embed=False for high-volume, low-recall-value rows (e.g. the bot's own
    daily task output) so they don't pollute semantic recall or burn embed quota.
    """
    ts = _now()
    vec = embeddings.embed(content) if embed else None  # None → stored as NULL (still saved)
    row = conn.execute(
        "INSERT INTO episodic (timestamp, type, content, tags, importance, embedding) "
        "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id, timestamp",
        (ts, type_, content, Jsonb(tags or []), importance, Vector(vec) if vec is not None else None),
    ).fetchone()
    conn.commit()
    return row["id"], row["timestamp"].isoformat()


def recent_episodic(
    conn: psycopg.Connection,
    days: int | None = None,
    types: list[str] | None = None,
    limit: int = 50,
) -> list[dict]:
    """Fetch recent episodic rows, optionally filtered by age and type."""
    clauses: list[str] = []
    params: list[Any] = []

    if days is not None:
        clauses.append("timestamp >= %s")
        params.append(_now() - timedelta(days=days))
    if types:
        placeholders = ", ".join(["%s"] * len(types))
        clauses.append(f"type IN ({placeholders})")
        params.extend(types)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    rows = conn.execute(
        f"SELECT id, timestamp, type, content, tags, importance FROM episodic "
        f"{where} ORDER BY timestamp DESC LIMIT %s",
        params,
    ).fetchall()
    return [_clean(r) for r in rows]


# Episodic types that originate from the user (not the bot's own output).
_USER_TYPES = ("action_report", "excuse", "commitment", "journal")


def recent_task_outputs(conn: psycopg.Connection, task_id: int, limit: int = 30) -> list[str]:
    """Return the *content* of this task's most recent deliveries (newest first).

    Used to tell the LLM what it already sent so it stops repeating itself.
    Task outputs are tagged with f"task:{task_id}" when stored.
    """
    rows = conn.execute(
        "SELECT content FROM episodic WHERE type = 'task_output' AND tags @> %s "
        "ORDER BY timestamp DESC LIMIT %s",
        (Jsonb([f"task:{task_id}"]), limit),
    ).fetchall()
    return [r["content"] for r in rows]


def days_since_last_user_message(conn: psycopg.Connection) -> int | None:
    """Whole days since the user last said anything (any user-origin episodic).

    Returns None if the user has never sent a classifiable message. This is what
    drives the silence-aware check-in ("it's been N days — are you even doing this?").
    """
    placeholders = ", ".join(["%s"] * len(_USER_TYPES))
    row = conn.execute(
        f"SELECT MAX(timestamp) AS last_ts FROM episodic WHERE type IN ({placeholders})",
        _USER_TYPES,
    ).fetchone()
    last = row and row.get("last_ts")
    if last is None:
        return None
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    return max(0, (_now() - last).days)


def semantic_candidates(
    conn: psycopg.Connection,
    query_embedding: list[float] | None,
    k: int = 30,
) -> list[dict]:
    """Return the k nearest episodic rows by cosine similarity (pgvector).

    Each row includes a `similarity` in [0,1] (1 - cosine distance). Rows without
    an embedding are excluded.
    """
    if query_embedding is None:
        return []
    qv = Vector(query_embedding)
    rows = conn.execute(
        "SELECT id, timestamp, type, content, tags, importance, "
        "1 - (embedding <=> %s) AS similarity "
        "FROM episodic WHERE embedding IS NOT NULL "
        "ORDER BY embedding <=> %s LIMIT %s",
        (qv, qv, k),
    ).fetchall()
    return [_clean(r) for r in rows]


# ---------------------------------------------------------------------------
# Derived
# ---------------------------------------------------------------------------

def add_derived(conn: psycopg.Connection, pattern: str, evidence: list | dict | None = None) -> int:
    row = conn.execute(
        "INSERT INTO derived (created_at, pattern, evidence) VALUES (%s, %s, %s) RETURNING id",
        (_now(), pattern, Jsonb(evidence) if evidence is not None else None),
    ).fetchone()
    conn.commit()
    return row["id"]


def recent_derived(conn: psycopg.Connection, limit: int = 20) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM derived ORDER BY created_at DESC LIMIT %s", (limit,)
    ).fetchall()
    return [_clean(r) for r in rows]


# ---------------------------------------------------------------------------
# Tasks (recurring)
# ---------------------------------------------------------------------------

def add_task(
    conn: psycopg.Connection,
    description: str,
    prompt: str,
    schedule_time: str,
    days: str = "daily",
    timezone_name: str | None = None,
) -> int:
    row = conn.execute(
        "INSERT INTO tasks (description, prompt, schedule_time, days, timezone, active, "
        "run_count, adjustments, created_at) "
        "VALUES (%s, %s, %s, %s, %s, TRUE, 0, '', %s) RETURNING id",
        (description, prompt, schedule_time, days, timezone_name, _now()),
    ).fetchone()
    conn.commit()
    return row["id"]


def active_tasks(conn: psycopg.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM tasks WHERE active = TRUE ORDER BY id"
    ).fetchall()
    return [_clean(r) for r in rows]


def latest_active_task(conn: psycopg.Connection) -> dict | None:
    """The most recently created active task — the default target for chat-driven
    tuning feedback when the user doesn't name a specific task."""
    row = conn.execute(
        "SELECT * FROM tasks WHERE active = TRUE ORDER BY id DESC LIMIT 1"
    ).fetchone()
    return _clean(row)


def get_task(conn: psycopg.Connection, task_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM tasks WHERE id = %s", (task_id,)).fetchone()
    return _clean(row)


def append_task_adjustment(conn: psycopg.Connection, task_id: int, note: str) -> None:
    """Append a standing tuning note to a task (e.g. 'use simpler sentences').

    Notes accumulate newline-separated so the user can layer instructions over
    time; every future run of the task receives the full set.
    """
    note = (note or "").strip()
    if not note:
        return
    conn.execute(
        "UPDATE tasks SET adjustments = "
        "CASE WHEN adjustments IS NULL OR adjustments = '' THEN %s "
        "ELSE adjustments || E'\\n' || %s END "
        "WHERE id = %s",
        (note, note, task_id),
    )
    conn.commit()


def deactivate_task(conn: psycopg.Connection, task_id: int) -> bool:
    cur = conn.execute("UPDATE tasks SET active = FALSE WHERE id = %s AND active = TRUE", (task_id,))
    conn.commit()
    return cur.rowcount > 0


def mark_task_run(conn: psycopg.Connection, task_id: int) -> None:
    conn.execute(
        "UPDATE tasks SET last_run = %s, run_count = COALESCE(run_count, 0) + 1 WHERE id = %s",
        (_now(), task_id),
    )
    conn.commit()
