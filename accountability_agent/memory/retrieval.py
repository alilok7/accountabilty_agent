"""
memory/retrieval.py — Memory-stream recall: semantic + recency + importance.

Given a query, returns the top-k most relevant episodic entries scored by:
  score = w_sim * similarity + w_rec * recency + w_imp * importance

This is what surfaces "past skips + past consistency commitments" when the user
reports a new skip — the core of the confrontation engine. Candidates now come
from pgvector (cosine similarity) instead of Chroma; the scoring is unchanged.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import psycopg

from . import embeddings
from .store import semantic_candidates

# Weights — tuned by hand, can be adjusted later
W_SIM = 1.0
W_REC = 0.5
W_IMP = 0.5
HALFLIFE_HOURS = 72.0  # recency half-life


def recall(
    conn: psycopg.Connection,
    query_text: str,
    k: int = 5,
    candidate_k: int = 30,
    now: datetime | None = None,
) -> list[dict]:
    """Retrieve the top-k most relevant episodic memories.

    1. Embed the query and pull candidate_k nearest neighbours from pgvector.
    2. Score each: similarity + recency + importance.
    3. Return top-k.
    """
    if now is None:
        now = datetime.now(timezone.utc)

    query_vec = embeddings.embed(query_text, is_query=True)
    candidates = semantic_candidates(conn, query_vec, k=candidate_k)
    if not candidates:
        return []

    scored = []
    for cand in candidates:
        similarity = max(0.0, float(cand.get("similarity", 0.0)))

        recency = 0.0
        ts_str = cand.get("timestamp", "")
        if ts_str:
            try:
                ts = datetime.fromisoformat(ts_str)
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                age_hours = max(0.0, (now - ts).total_seconds() / 3600)
                recency = math.exp(-age_hours / HALFLIFE_HOURS)
            except (ValueError, TypeError):
                recency = 0.0

        importance = float(cand.get("importance", 0.5) or 0.5)
        score = W_SIM * similarity + W_REC * recency + W_IMP * importance

        scored.append({**cand, "similarity": similarity, "recency": recency,
                       "importance": importance, "score": score})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]
