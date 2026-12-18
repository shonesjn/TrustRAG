"""Regex-based text preprocessing for PDF-extracted content."""

from __future__ import annotations

import re

# Matches a word split across a line break with a trailing hyphen (e.g. "inter-\nnational").
_HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z0-9])-\s*\n\s*([A-Za-z0-9])")
# Matches horizontal whitespace runs (spaces, tabs, non-breaking spaces).
_HORIZONTAL_SPACE_RE = re.compile(r"[^\S\n]+")
# Matches 3 or more consecutive newlines so paragraph breaks stay at most double newlines.
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
# Matches spaces immediately before or after a newline.
_SPACE_AROUND_NEWLINE_RE = re.compile(r" *\n *")


def clean_text(text: str) -> str:
    """Clean common PDF extraction artifacts while preserving paragraph structure.

    Steps:
    1. Normalize CRLF/CR line endings to LF.
    2. Rejoin hyphenated words split across line wraps.
    3. Collapse horizontal whitespace runs into single spaces.
    4. Strip spaces around newlines and cap blank lines to a single empty line.
    """
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", cleaned)
    cleaned = _HORIZONTAL_SPACE_RE.sub(" ", cleaned)
    cleaned = _SPACE_AROUND_NEWLINE_RE.sub("\n", cleaned)
    cleaned = _EXCESS_NEWLINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()
