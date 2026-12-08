from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
_REL_TAG = "|||REL|||"

@dataclass
class AnchorPlan:
    entity: str
    relation: Optional[str] = None
    direction: str = "unknown"
    source: str = ""
    provenance: str = ""

def _clean(text: str) -> str:
    return " ".join(str(text or "").strip().split())

def decode_anchor_plan(keyword: str) -> AnchorPlan:
    raw = _clean(keyword)
    if _REL_TAG not in raw:
        return AnchorPlan(entity=raw, relation=None)
    left, right = raw.split(_REL_TAG, 1)
    entity = _clean(left)
    relation = _clean(right)
    return AnchorPlan(entity=entity, relation=(relation or None))
