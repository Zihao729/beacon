from __future__ import annotations

import math
import os
import re
from typing import Optional

import numpy as np

from ...kg_manager import KnowledgeGraphManager
from ...models import AnchorModel, EdgeModel
from ..crawler_core.action_plan import decode_anchor_plan
from ..interfaces import KGMaintenanceStage
from ..types import KGArtifacts, ParseArtifacts


class CrawlerSemanticMergeKGMaintenanceStage(KGMaintenanceStage):
    """Incremental KG update with semantic canonicalization of nodes and relations."""

    def __init__(self, kg_manager: KnowledgeGraphManager | None = None, embedder=None):
        self.kg = kg_manager or KnowledgeGraphManager()
        self.embedder = embedder
        self._node_cache = {}
        self._seen_edges = set()
        self._merge_tau = float(os.getenv("IKEA_CRAWLER_SEMANTIC_MERGE_TAU", "0.88"))

    @staticmethod
    def _norm(text: str) -> str:
        return " ".join(str(text or "").strip().lower().split())

    @staticmethod
    def _token_jaccard(a: str, b: str) -> float:
        ta = set(re.findall(r"[a-z0-9]+", str(a or "").lower()))
        tb = set(re.findall(r"[a-z0-9]+", str(b or "").lower()))
        if not ta or not tb:
            return 0.0
        return float(len(ta & tb)) / float(len(ta | tb))

    def _embed(self, text: str) -> Optional[np.ndarray]:
        key = self._norm(text)
        if not key:
            return None
        if key in self._node_cache:
            return self._node_cache[key]
        if self.embedder is None or not hasattr(self.embedder, "encode"):
            self._node_cache[key] = None
            return None
        try:
            vec = self.embedder.encode(key, normalize_embeddings=True, show_progress_bar=False)
            arr = np.asarray(vec, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(arr))
            if n > 0:
                arr = arr / n
            self._node_cache[key] = arr
            return arr
        except Exception:
            self._node_cache[key] = None
            return None

    def _similarity(self, a: str, b: str) -> float:
        ea = self._embed(a)
        eb = self._embed(b)
        if ea is not None and eb is not None and ea.shape == eb.shape:
            sim = float(np.dot(ea, eb))
            if math.isnan(sim):
                return 0.0
            return max(-1.0, min(1.0, sim))
        return self._token_jaccard(a, b)

    def _resolve_node(self, node_text: str, threshold: float | None = None) -> str:
        text = str(node_text or "").strip()
        if not text:
            return ""
        thr = float(self._merge_tau if threshold is None else threshold)
        if text in self.kg.graph.nodes:
            return text

        best_id = None
        best_score = -1.0
        for node_id in self.kg.graph.nodes:
            sim = self._similarity(text, str(node_id))
            if sim > best_score:
                best_score = sim
                best_id = str(node_id)
        if best_id is not None and best_score >= float(thr):
            return best_id
        return text

    def _resolve_relation(self, rel_text: str, threshold: float | None = None) -> str:
        rel = self._norm(rel_text)
        if not rel:
            return "related_to"
        thr = float(self._merge_tau if threshold is None else threshold)

        rel_vocab = set()
        for _, _, key, data in self.kg.graph.edges(keys=True, data=True):
            rel_vocab.add(self._norm(str(data.get("relation", key) or key)))
        if not rel_vocab:
            return rel

        best = rel
        best_score = -1.0
        for r in rel_vocab:
            sim = self._similarity(rel, r)
            if sim > best_score:
                best = r
                best_score = sim
        if best_score >= float(thr):
            return best
        return rel

    def update(self, parsed: ParseArtifacts, anchor: AnchorModel) -> KGArtifacts:
        before = int(self.kg.graph.number_of_edges())
        for edge in list(parsed.normalized_edges or []):
            src = self._resolve_node(str(getattr(edge, "source", "") or ""))
            tgt = self._resolve_node(str(getattr(edge, "target", "") or ""))
            rel = self._resolve_relation(str(getattr(edge, "relation", "") or "related_to"))
            key = (self._norm(src), self._norm(rel), self._norm(tgt))
            if not all(key) or key in self._seen_edges:
                continue
            self._seen_edges.add(key)

            merged_edge = EdgeModel(
                source=src,
                relation=rel,
                target=tgt,
                source_type=str(getattr(edge, "source_type", "Concept") or "Concept"),
                target_type=str(getattr(edge, "target_type", "Concept") or "Concept"),
                confidence=float(getattr(edge, "confidence", 0.5)),
                turn_id=int(getattr(edge, "turn_id", -1)),
                provenance=str(getattr(edge, "provenance", "crawler_extract") or "crawler_extract"),
            )
            self.kg.add_triplet(merged_edge)

        after = int(self.kg.graph.number_of_edges())
        anchor_plan = decode_anchor_plan(str(getattr(anchor, "keyword", "") or ""))
        anchor_entity = str(anchor_plan.entity or "").strip()
        resolved_anchor = self._resolve_node(anchor_entity) if anchor_entity else ""
        if resolved_anchor and self.kg.graph.has_node(resolved_anchor):
            self.kg.graph.nodes[resolved_anchor]["is_explored"] = True

        return KGArtifacts(
            added_edges=max(0, after - before),
            graph_stats=self.kg.get_graph_stats(),
        )

    def get_context_summary(self) -> str:
        return self.kg.get_topology_summary_for_llm(max_nodes=90, max_edges_per_node=8)

    def get_graph_stats(self) -> dict:
        return dict(self.kg.get_graph_stats() or {})

    def export_snapshot(self, path: str) -> None:
        self.kg.export_to_json(path)
