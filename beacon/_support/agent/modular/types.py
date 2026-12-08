from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List
from ..models import EdgeModel

@dataclass
class ParseArtifacts:
    raw_triplets_count: int
    normalized_edges: List[EdgeModel]
    diagnostics: Dict[str, Any] = field(default_factory=dict)

@dataclass
class KGArtifacts:
    added_edges: int
    graph_stats: Dict[str, int]
