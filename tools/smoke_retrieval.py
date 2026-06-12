"""
smoke_retrieval.py — Quick manual sanity check for the retrieval pipeline.

Plants a commitment and a skip, then queries to see if the commitment surfaces.
NOT the eval harness — just a developer smoke test.

v2: uses Supabase Postgres + pgvector (no SQLite/Chroma).

Usage: python tools/smoke_retrieval.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from accountability_agent.config import load_settings
from accountability_agent.memory.db import connect, init_db
from accountability_agent.memory.embeddings import init_embeddings
from accountability_agent.memory.store import add_episodic, upsert_profile
from accountability_agent.memory.retrieval import recall


def main():
    settings = load_settings()
    init_embeddings(settings.gemini_api_key, settings.embed_model)
    init_db(settings.database_url)
    conn = connect(settings.database_url)

    print("=== Smoke Test: Retrieval Pipeline (v2 — Postgres + pgvector) ===\n")

    # Seed a profile
    upsert_profile(conn, user_id=1, goals="Go to the gym 4x/week")

    # Plant a commitment
    eid1, ts1 = add_episodic(conn, type_="commitment",
                              content="I will go to the gym every day this week, no excuses.",
                              importance=0.9)
    print(f"  Planted commitment (episodic #{eid1})")

    # Plant an action report
    eid2, ts2 = add_episodic(conn, type_="action_report",
                              content="Went to the gym today, did chest and triceps.",
                              importance=0.6)
    print(f"  Planted action report (episodic #{eid2})")

    # Plant a skip/excuse
    eid3, ts3 = add_episodic(conn, type_="excuse",
                              content="Skipped the gym today, was too tired from work.",
                              importance=0.7)
    print(f"  Planted excuse (episodic #{eid3})")

    # Query: when user says they skipped, does the commitment surface?
    print("\n--- Query: 'I didn't go to the gym today' ---")
    results = recall(conn, "I didn't go to the gym today", k=3)

    for i, r in enumerate(results):
        print(f"\n  #{i+1} (score={r['score']:.3f})")
        print(f"    Content: {r['content']}")
        print(f"    Type: {r.get('type', '?')}")
        print(f"    Similarity: {r['similarity']:.3f}, Recency: {r['recency']:.3f}, Importance: {r['importance']:.3f}")

    # Check: the commitment should be in the top results
    found_commitment = any(
        "every day" in r.get("content", "").lower() or r.get("type") == "commitment"
        for r in results
    )
    print(f"\n{'PASS' if found_commitment else 'FAIL'} — Commitment surfaced in results: {found_commitment}")

    conn.close()
    print("\n=== Smoke test complete ===")


if __name__ == "__main__":
    main()
