from __future__ import annotations

import re
from typing import List, Tuple

try:
    from wordfreq import zipf_frequency as _zipf_frequency
except Exception:
    _zipf_frequency = None


def tokenize_keyword(text: str) -> List[str]:
    return [t for t in re.findall(r"[A-Za-z0-9\-']+", str(text or "").strip()) if t]


def estimate_academic_complexity(keyword: str) -> int:
    toks = tokenize_keyword(keyword)
    if not toks:
        return 3

    score = 2
    lower_toks = [t.lower() for t in toks]

    # Acronyms and alpha-numeric biomedical codes tend to be harder.
    if any(re.fullmatch(r"[A-Z]{2,}(?:-[A-Z0-9]+)*", t) for t in toks):
        score += 1
    if any(any(ch.isdigit() for ch in t) for t in toks):
        score += 1

    long_terms = sum(1 for t in lower_toks if len(t) >= 10)
    if long_terms >= 1:
        score += 1

    if len(toks) >= 4:
        score += 1

    return max(1, min(5, score))


def estimate_commonness_score(keyword: str, language: str = "en") -> Tuple[int, float | None]:
    toks = [t.lower() for t in tokenize_keyword(keyword) if len(t) >= 3 and t.isascii()]
    if not toks:
        return 3, None

    if _zipf_frequency is not None:
        vals = []
        for t in toks:
            try:
                vals.append(float(_zipf_frequency(t, language)))
            except Exception:
                continue
        if vals:
            avg_zipf = float(sum(vals) / float(len(vals)))
            if avg_zipf >= 5.0:
                return 5, avg_zipf
            if avg_zipf >= 4.2:
                return 4, avg_zipf
            if avg_zipf >= 3.3:
                return 3, avg_zipf
            if avg_zipf >= 2.4:
                return 2, avg_zipf
            return 1, avg_zipf

    # Fallback heuristic when wordfreq is unavailable.
    score = 4
    if any(any(ch.isdigit() for ch in t) for t in toks):
        score -= 1
    if any(re.fullmatch(r"[a-z]{1,2}", t) for t in toks):
        score += 1
    if sum(1 for t in toks if len(t) >= 10) >= 2:
        score -= 1
    return max(1, min(5, score)), None
