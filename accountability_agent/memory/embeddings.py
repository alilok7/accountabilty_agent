"""
memory/embeddings.py — Text embeddings via Gemini's embedding API.

We use `gemini-embedding-001` at 768 dimensions (output_dimensionality=768):
  - 768 keeps vectors under pgvector's 2000-dim index limit (3072 default would
    not be HNSW-indexable).
  - The API is free-tier and removes the heavy local `sentence-transformers` +
    `torch` dependency, so the app is light enough to host.

A module-level client is initialised once at startup (init_embeddings) and reused
for the life of the process — including inside scheduled job callbacks, which run
in the same process.

Embedding is best-effort: on failure `embed()` returns None so the caller can
still persist the row (just without semantic searchability) rather than crash.
"""

from __future__ import annotations

import logging
import time

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

EMBED_DIM = 768
_DEFAULT_MODEL = "gemini-embedding-001"

_client: genai.Client | None = None
_model: str = _DEFAULT_MODEL


def init_embeddings(api_key: str, model: str = _DEFAULT_MODEL) -> None:
    """Initialise the shared embedding client. Call once at startup."""
    global _client, _model
    _client = genai.Client(api_key=api_key)
    _model = model
    logger.info("Embeddings ready (%s @ %dd)", _model, EMBED_DIM)


def embed(text: str, *, is_query: bool = False, max_attempts: int = 3) -> list[float] | None:
    """Return a 768-dim embedding for *text*, or None on failure.

    is_query=True tags the text as a search query (RETRIEVAL_QUERY) rather than a
    stored document (RETRIEVAL_DOCUMENT), which improves retrieval relevance.
    """
    if _client is None:
        raise RuntimeError("Embeddings not initialised — call init_embeddings() first.")
    if not text or not text.strip():
        return None

    task_type = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
    delay = 2.0
    for attempt in range(max_attempts):
        try:
            resp = _client.models.embed_content(
                model=_model,
                contents=text,
                config=types.EmbedContentConfig(
                    output_dimensionality=EMBED_DIM,
                    task_type=task_type,
                ),
            )
            return list(resp.embeddings[0].values)
        except Exception as e:
            msg = str(e).lower()
            transient = any(t in msg for t in ("503", "429", "500", "unavailable", "resource_exhausted", "overloaded", "rate limit", "internal"))
            if not transient or attempt == max_attempts - 1:
                logger.error("Embedding failed (%s); storing without vector.", e)
                return None
            logger.warning("Embedding transient error attempt %d/%d (%s); retry in %.1fs", attempt + 1, max_attempts, e, delay)
            time.sleep(delay)
            delay *= 2
    return None
