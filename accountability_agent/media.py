"""
media.py — Multimodal input: photos + documents → interpret → confirm → log.

Flow (per Learned Rules #2 and #3):
  1. User sends a photo or document.
  2. Gemini interprets it as an accountability event.
  3. Bot states interpretation and asks for confirmation.
  4. A pending_action is staged in the profile (NOT written to memory yet).
  5. User confirms/denies via the normal text path (handled in coach.py).

Never log before confirm (§0b FAILURE clause).
"""

from __future__ import annotations

import logging

import psycopg

from .llm import LLMClient
from .memory.store import set_pending_action
from .persona import get_media_prompt

logger = logging.getLogger(__name__)

# Max file size: Telegram bot API caps at ~20MB, but we'll be conservative
MAX_FILE_BYTES = 15 * 1024 * 1024  # 15 MB


async def handle_media(
    conn: psycopg.Connection,
    llm: LLMClient,
    file_bytes: bytes,
    mime_type: str,
    caption: str | None = None,
) -> str:
    """Interpret media and stage a pending action for confirmation.

    Returns the bot's reply (interpretation + confirmation request).
    """
    # Size guard
    if len(file_bytes) > MAX_FILE_BYTES:
        return (
            "That file is too large for me to process (max ~15 MB). "
            "Could you describe what it shows in text instead?"
        )

    # Interpret via Gemini (decode text-based files directly, use multimodal for images/PDFs)
    is_text = mime_type.startswith("text/") or mime_type in (
        "application/json",
        "application/javascript",
        "application/xml",
    )

    if is_text:
        try:
            doc_text = file_bytes.decode("utf-8", errors="ignore")
            # Truncate if extremely long
            if len(doc_text) > 20000:
                doc_text = doc_text[:20000] + "\n... [truncated] ..."

            prompt = (
                f"The user uploaded a text document.\n"
                f"Caption: {caption or 'none'}\n\n"
                f"Document Contents:\n{doc_text}\n\n"
                f"Analyze this document as an accountability update or context. "
                f"Summarize its contents and explain how it relates to their goals."
            )
            from .persona import ACCOUNTABILITY_SYSTEM
            interpretation = llm.complete(
                system=ACCOUNTABILITY_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as e:
            logger.error("Failed to process text document: %s", e, exc_info=True)
            interpretation = "I had trouble reading the text in that document."
    else:
        prompt = get_media_prompt(caption)
        interpretation = llm.describe_media(
            prompt=prompt,
            media=[{"mime_type": mime_type, "data": file_bytes}],
        )

    if not interpretation or "trouble" in interpretation.lower() or "trouble reading" in interpretation.lower():
        return (
            "I had trouble reading that. Could you describe what it shows? "
            "I'll log it once I understand."
        )

    # Determine type based on content
    is_document = mime_type in ("application/pdf", "text/plain", "application/msword",
                                "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    media_tag = "document" if is_document else "image"

    # Stage the pending action — DO NOT write to memory yet (Rule #3)
    pending = {
        "kind": "media",
        "type": "action_report",
        "content": interpretation,
        "tags": ["media", media_tag],
        "importance": 0.6,
    }
    set_pending_action(conn, pending)

    logger.info("Staged pending media action: %s", interpretation[:80])

    return f"{interpretation}\n\n📝 Should I log this as today's update? (yes/no)"
