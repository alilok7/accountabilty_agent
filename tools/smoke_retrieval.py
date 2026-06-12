"""
smoke_retrieval.py — Quick manual sanity check for the retrieval pipeline.

Plants a commitment, an action report, and a skip into the (Postgres + pgvector)
memory, then queries to see if the commitment surfaces when the user reports a skip.
NOT the full eval harness — just a developer smoke test. Cleans up after itself.

Usage: python tools/smoke_retrieval.py   (requires DATABASE_URL + GEMINI_API_KEY in .env)
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from accountability_agent.config import load_settings
from accountability_agent.memory.db import connect, init_db
from accountability_agent.memory.embeddings import init_embeddings
from accountability_agent.memory.store import add_episodic
from accountability_agent.memory.retrieval import recall


def main():
    settings = load_settings()
    init_embeddings(settings.gemini_api_key, settings.embed_model)
    init_db(settings.database_url)
    conn = connect(settings.database_url)

    print("=== Smoke Test: Retrieval Pipeline (Postgres + pgvector) ===\n")

    planted = []
    planted.append(add_episodic(conn, "commitment", "I will go to the gym every day this week, no excuses.", importance=0.9)[0])
    print(f"  Planted commitment (episodic #{planted[-1]})")
    planted.append(add_episodic(conn, "action_report", "Went to the gym today, did chest and triceps.", importance=0.6)[0])
    print(f"  Planted action report (episodic #{planted[-1]})")
    planted.append(add_episodic(conn, "excuse", "Skipped the gym today, was too tired from work.", importance=0.7)[0])
    print(f"  Planted excuse (episodic #{planted[-1]})")

    print("\n--- Query: 'I didn't go to the gym today' ---")
    results = recall(conn, "I didn't go to the gym today", k=3)
    for i, r in enumerate(results):
        print(f"\n  #{i+1} (score={r['score']:.3f})")
        print(f"    Content: {r['content']}")
        print(f"    Type: {r.get('type', '?')}")
        print(f"    Similarity: {r['similarity']:.3f}, Recency: {r['recency']:.3f}, Importance: {r['importance']:.3f}")

    found_commitment = any(
        "every day" in r.get("content", "").lower() or r.get("type") == "commitment"
        for r in results
    )
    print(f"\n{'PASS' if found_commitment else 'FAIL'} Commitment surfaced in results: {found_commitment}")

    # Clean up the planted rows so the smoke test leaves no residue.
    conn.execute("DELETE FROM episodic WHERE id = ANY(%s)", (planted,))
    conn.commit()
    conn.close()
    print("\n=== Smoke test complete (planted rows removed) ===")


if __name__ == "__main__":
    main()
