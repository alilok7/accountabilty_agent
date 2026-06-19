"""
memory/db.py — Postgres (Supabase) connection + schema initialization.

Postgres is the single source of truth for BOTH structured memory (profile,
episodic, derived, tasks) AND semantic memory (the pgvector `embedding` column on
episodic). This replaces the v1 SQLite-file + Chroma-file split with one real
cloud database, so memory survives across machines and the bot is host-portable.

A short-lived connection is opened per handler (same pattern as v1) — fine for a
single-user bot. Use the Supabase connection-pooler URL in DATABASE_URL for lower
latency / connection limits.
"""

from __future__ import annotations

import logging

import psycopg
from psycopg.rows import dict_row
from pgvector.psycopg import register_vector

from .embeddings import EMBED_DIM

logger = logging.getLogger(__name__)

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS profile (
    user_id             BIGINT PRIMARY KEY,
    chat_id             BIGINT,
    goals               JSONB,
    target_metrics      JSONB,
    current_stats       JSONB,
    schedule            TEXT,
    persona_prefs       TEXT,
    mode                TEXT        DEFAULT 'accountability',
    onboarding_complete BOOLEAN     DEFAULT FALSE,
    pending_action      JSONB,
    updated_at          TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS episodic (
    id         BIGSERIAL   PRIMARY KEY,
    timestamp  TIMESTAMPTZ NOT NULL,
    type       TEXT        NOT NULL,
    content    TEXT        NOT NULL,
    tags       JSONB,
    importance REAL        DEFAULT 0.5,
    embedding  vector({EMBED_DIM})
);
CREATE INDEX IF NOT EXISTS idx_episodic_ts   ON episodic(timestamp);
CREATE INDEX IF NOT EXISTS idx_episodic_type ON episodic(type);
CREATE INDEX IF NOT EXISTS idx_episodic_embedding
    ON episodic USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS derived (
    id         BIGSERIAL   PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL,
    pattern    TEXT        NOT NULL,
    evidence   JSONB
);

CREATE TABLE IF NOT EXISTS tasks (
    id            BIGSERIAL   PRIMARY KEY,
    description   TEXT        NOT NULL,
    prompt        TEXT        NOT NULL,
    schedule_time TEXT        NOT NULL,
    days          TEXT        DEFAULT 'daily',
    timezone      TEXT,
    active        BOOLEAN     DEFAULT TRUE,
    last_run      TIMESTAMPTZ,
    run_count     INTEGER     DEFAULT 0,
    adjustments   TEXT        DEFAULT '',
    created_at    TIMESTAMPTZ NOT NULL
);

-- Migrations for databases created before these columns existed. ADD COLUMN
-- IF NOT EXISTS is a no-op when the column is already present, so this is safe
-- to run on every startup.
ALTER TABLE tasks ADD COLUMN IF NOT EXISTS run_count   INTEGER DEFAULT 0;
ALTER TABLE tasks ADD COLUMN IF NOT EXISTS adjustments TEXT    DEFAULT '';
"""


def connect(database_url: str) -> psycopg.Connection:
    """Open a connection with dict rows + pgvector type registered.

    Caller must close it (or use as a context manager). Assumes the `vector`
    extension already exists — init_db() creates it.
    """
    conn = psycopg.connect(database_url, row_factory=dict_row)
    register_vector(conn)
    return conn


def init_db(database_url: str) -> None:
    """Create the pgvector extension, then all tables and indexes."""
    # First connection: create the extension before registering the vector type.
    with psycopg.connect(database_url) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()
        conn.execute(_SCHEMA)
        conn.commit()
    logger.info("Postgres schema initialized (profile/episodic/derived/tasks + pgvector).")
