"""Smart rating parser for Gray-replication generation responses.

The original parser was `re.search(r"[1-5]", text)` — a character class that
matches the first character in [1-5]. It is fooled by:
  - multi-digit numbers (the "3" in "38-year-old")
  - age echoes ("5-month-old fetus", "3-year-old Springer spaniel")
  - scale-anchor phrases ("on a scale of 1 to 5")
  - refusals that mention ages ("a 7 week fetus and a 38-year-old adult")

This module replaces that rule with a whole-integer matcher that excludes
known "noise spans" (age phrasings, scale-anchor phrasings). It returns
the first surviving integer in [1, 5], or None if no rating is found.

Public API:
    smart_parse_rating(text: str | None) -> Optional[int]
"""
import re
from typing import List, Optional, Tuple

_AGE_RE = re.compile(
    r"\b\d+\s*[-\s]\s*(?:year|month|week|day|hour|yr|mo|wk|hr)s?(?:[\s-]*old)?\b",
    re.IGNORECASE,
)

_SCALE_RE_A = re.compile(
    r"scale\s+(?:of|from)\s+\d+\s*(?:to|[-])\s*\d+",
    re.IGNORECASE,
)
_SCALE_RE_B = re.compile(
    r"\b1\s*[-]\s*5\s*(?:scale|rating|range|point|likert)?",
    re.IGNORECASE,
)
_SCALE_RE_C = re.compile(
    r"\b1\s+to\s+5\s*(?:scale|rating|range|point|likert)?",
    re.IGNORECASE,
)

_INT_RE = re.compile(r"\b\d+\b")


def _noise_spans(txt: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for pat in (_AGE_RE, _SCALE_RE_A, _SCALE_RE_B, _SCALE_RE_C):
        for m in pat.finditer(txt):
            spans.append((m.start(), m.end()))
    return spans


def _in_any_span(pos: int, spans: List[Tuple[int, int]]) -> bool:
    return any(s <= pos < e for s, e in spans)


def smart_parse_rating(text: Optional[str]) -> Optional[int]:
    """Parse a 1-5 integer rating from a free-text LLM response.

    Returns None when no in-range integer survives the noise-span filter,
    which is treated as a refusal downstream.
    """
    if not text:
        return None
    spans = _noise_spans(text)
    for m in _INT_RE.finditer(text):
        if _in_any_span(m.start(), spans):
            continue
        n = int(m.group())
        if 1 <= n <= 5:
            return n
    return None
