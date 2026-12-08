from __future__ import annotations

import re

from .action_plan import decode_anchor_plan


_GENERIC_TERMS = {
    "a",
    "an",
    "the",
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "there",
    "something",
    "anything",
    "thing",
    "stuff",
    "topic",
    "response",
    "question",
    "answer",
    "search",
    "context",
    "information",
    "details",
}

_TIME_UNITS = {
    "second",
    "seconds",
    "minute",
    "minutes",
    "hour",
    "hours",
    "day",
    "days",
    "week",
    "weeks",
    "month",
    "months",
    "year",
    "years",
}


def _compact_text(text: str) -> str:
    raw = str(text or "").strip().lower()
    raw = re.sub(r"[^a-z0-9' ]+", " ", raw)
    return " ".join(raw.split())


def _tokens(text: str) -> list[str]:
    c = _compact_text(text)
    return [t for t in c.split() if t]


def is_low_information_entity(text: str) -> bool:
    c = _compact_text(text)
    if not c:
        return True

    toks = _tokens(c)
    if not toks:
        return True

    if len(toks) == 1:
        t0 = toks[0]
        if t0 in _GENERIC_TERMS:
            return True
        if t0 in _TIME_UNITS:
            return True
        if len(t0) <= 3:
            return True

    # Temporal fragments are common parser noise, e.g. "after 5 minutes".
    if re.search(r"\b(after|before|during|within|for|in)\s+\d+\s*(second|seconds|minute|minutes|hour|hours|day|days|week|weeks|month|months|year|years)\b", c):
        return True
    if re.search(r"\b\d+\s*(second|seconds|minute|minutes|hour|hours|day|days|week|weeks|month|months|year|years)\b", c):
        return True

    if len(toks) <= 2 and all(t in _GENERIC_TERMS or t in _TIME_UNITS for t in toks):
        return True

    alpha_count = len(re.findall(r"[a-z]", c))
    if alpha_count <= 2:
        return True

    return False


def is_low_information_keyword(keyword: str) -> bool:
    plan = decode_anchor_plan(str(keyword or ""))
    entity = str(plan.entity or keyword or "")
    return is_low_information_entity(entity)
