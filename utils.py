"""
Utilities — Input Validation & Sanitization
Keeps the API layer clean by centralizing all text pre-processing logic.
"""

import re
import logging

logger = logging.getLogger("sentiment_api.utils")

MAX_CHARS = 1000          # Soft limit — warn + truncate beyond this
MIN_MEANINGFUL_LENGTH = 2  # Single characters rarely carry sentiment


def validate_text(text) -> dict:
    """
    Validate that the input is a usable string.

    Returns:
        {"valid": True} or {"valid": False, "error": "<reason>"}
    """
    if not isinstance(text, str):
        return {"valid": False, "error": f"Expected a string, got {type(text).__name__}."}

    stripped = text.strip()

    if len(stripped) == 0:
        return {"valid": False, "error": "Input text is empty."}

    if len(stripped) < MIN_MEANINGFUL_LENGTH:
        return {
            "valid": False,
            "error": f"Input too short (minimum {MIN_MEANINGFUL_LENGTH} characters).",
        }

    return {"valid": True}


def sanitize_text(text: str, max_chars: int = MAX_CHARS) -> tuple[str, bool]:
    """
    Clean and optionally truncate input text.

    Steps:
      1. Strip leading/trailing whitespace
      2. Collapse multiple spaces / newlines
      3. Truncate at max_chars boundary (word-safe truncation)

    Returns:
        (cleaned_text, was_truncated)
    """
    cleaned = text.strip()
    cleaned = re.sub(r"\s+", " ", cleaned)  # normalise whitespace

    was_truncated = False
    if len(cleaned) > max_chars:
        # Word-safe truncation: don't cut in the middle of a word
        truncated = cleaned[:max_chars].rsplit(" ", 1)[0]
        logger.warning(
            "Input truncated from %d → %d chars.", len(cleaned), len(truncated)
        )
        cleaned = truncated
        was_truncated = True

    return cleaned, was_truncated
