import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

import networkx as nx

from .lexical_metrics import estimate_academic_complexity, estimate_commonness_score
from .models import EdgeModel, NodeModel


class KnowledgeGraphManager:
    """NetworkX-backed KG manager using Step-0 Pydantic models as IO boundary."""

    def __init__(self):
        # Directed multi-graph keeps multiple relations between the same node pair.
        self.graph = nx.MultiDiGraph()
        self._canonical_index: Dict[str, str] = {}

    @staticmethod
    def _canonical_key(node_id: str) -> str:
        text = str(node_id or "").strip().lower()
        return " ".join(text.split())

    def _resolve_canonical_node_id(self, raw_node_id: str) -> str:
        raw = str(raw_node_id or "").strip()
        if not raw:
            return raw
        key = self._canonical_key(raw)
        existing = self._canonical_index.get(key)
        if existing:
            return existing
        self._canonical_index[key] = raw
        return raw

    @staticmethod
    def _normalize_node_payload(node_id: str, data: Dict[str, Any]) -> NodeModel:
        aliases = data.get("aliases", [])
        if isinstance(aliases, set):
            aliases = sorted(list(aliases))
        elif not isinstance(aliases, list):
            aliases = [str(aliases)] if aliases else []

        attributes = data.get("attributes", {})
        if not isinstance(attributes, dict):
            attributes = {}

        return NodeModel(
            id=str(node_id),
            type=str(data.get("type", "Unknown") or "Unknown"),
            attributes=attributes,
            is_explored=bool(data.get("is_explored", False)),
            aliases=aliases,
        )

    def _upsert_node(self, node: NodeModel) -> None:
        node_id = node.id
        self._canonical_index[self._canonical_key(node_id)] = node_id
        if not self.graph.has_node(node_id):
            self.graph.add_node(
                node_id,
                type=node.type,
                attributes=dict(node.attributes),
                is_explored=bool(node.is_explored),
                aliases=set(node.aliases or [node_id]),
                mention_count=1,
            )
            return

        data = self.graph.nodes[node_id]

        existing_type = str(data.get("type", "Unknown") or "Unknown")
        if existing_type == "Unknown" and node.type and node.type != "Unknown":
            data["type"] = node.type

        existing_attrs = data.get("attributes", {})
        if not isinstance(existing_attrs, dict):
            existing_attrs = {}
        merged_attrs = dict(existing_attrs)
        merged_attrs.update(dict(node.attributes or {}))
        data["attributes"] = merged_attrs

        aliases = data.get("aliases", set())
        if isinstance(aliases, list):
            aliases = set(aliases)
        aliases.add(node_id)
        for a in node.aliases or []:
            if str(a).strip():
                aliases.add(str(a).strip())
        data["aliases"] = aliases

        data["is_explored"] = bool(data.get("is_explored", False) or node.is_explored)
        data["mention_count"] = int(data.get("mention_count", 0)) + 1

    def _update_node_annotations(
        self,
        node_id: str,
        *,
        node_type: str,
        relation_context: str,
        provenance: str,
        turn_id: int,
    ) -> None:
        if not str(node_id or "").strip() or not self.graph.has_node(node_id):
            return

        data = self.graph.nodes[node_id]
        attrs = data.get("attributes", {})
        if not isinstance(attrs, dict):
            attrs = {}

        attrs["support_count"] = int(data.get("mention_count", 0))

        type_name = str(node_type or "").strip()
        if type_name:
            type_history = attrs.get("type_history", [])
            if not isinstance(type_history, list):
                type_history = []
            if type_name not in type_history:
                type_history.append(type_name)
            attrs["type_history"] = list(type_history)[-12:]

        prov = str(provenance or "").strip()
        if prov:
            prov_rows = attrs.get("provenance_summary", [])
            if not isinstance(prov_rows, list):
                prov_rows = []
            if prov not in prov_rows:
                prov_rows.append(prov)
            attrs["provenance_summary"] = list(prov_rows)[-20:]

        try:
            t = int(turn_id)
        except Exception:
            t = -1
        if t >= 0:
            first_turn = attrs.get("first_seen_turn", t)
            last_turn = attrs.get("last_seen_turn", t)
            try:
                first_turn = int(first_turn)
            except Exception:
                first_turn = t
            try:
                last_turn = int(last_turn)
            except Exception:
                last_turn = t
            attrs["first_seen_turn"] = int(min(first_turn, t))
            attrs["last_seen_turn"] = int(max(last_turn, t))

        rel = str(relation_context or "").strip()
        if rel:
            counts = attrs.get("relation_context_counts", {})
            if not isinstance(counts, dict):
                counts = {}
            cur = counts.get(rel, 0)
            try:
                cur_n = int(cur)
            except Exception:
                cur_n = 0
            counts[rel] = int(cur_n + 1)

            if len(counts) > 128:
                keep = sorted(counts.items(), key=lambda x: (-int(x[1]), str(x[0])))[:64]
                counts = {str(k): int(v) for k, v in keep}

            attrs["relation_context_counts"] = counts
            topk = sorted(counts.items(), key=lambda x: (-int(x[1]), str(x[0])))[:5]
            attrs["relation_context_topk"] = [str(k) for k, _ in topk]

        # Keep lexical priors on each node to support anchor/node-level policy control.
        node_label = str(node_id or "")
        academic_complexity = int(estimate_academic_complexity(node_label))
        commonness_score, zipf_avg = estimate_commonness_score(node_label)
        attrs["academic_complexity"] = int(academic_complexity)
        attrs["commonness_score"] = int(commonness_score)
        if zipf_avg is not None:
            attrs["commonness_zipf_avg"] = float(zipf_avg)

        data["attributes"] = attrs

    def add_triplet(self, edge: EdgeModel) -> None:
        """Add a validated triplet edge and merge existing node/edge attributes safely."""
        if not isinstance(edge, EdgeModel):
            edge = EdgeModel.model_validate(edge)

        # Defensive guard: skip malformed/empty triplets before graph mutation.
        if not str(edge.source or "").strip() or not str(edge.target or "").strip() or not str(edge.relation or "").strip():
            return

        source_id = self._resolve_canonical_node_id(edge.source)
        target_id = self._resolve_canonical_node_id(edge.target)

        if not source_id or not target_id:
            return

        source_node = NodeModel(
            id=source_id,
            type=str(getattr(edge, "source_type", "Unknown") or "Unknown"),
            aliases=[str(edge.source or "").strip()],
        )
        target_node = NodeModel(
            id=target_id,
            type=str(getattr(edge, "target_type", "Unknown") or "Unknown"),
            aliases=[str(edge.target or "").strip()],
        )
        self._upsert_node(source_node)
        self._upsert_node(target_node)

        self._update_node_annotations(
            source_id,
            node_type=str(getattr(edge, "source_type", "Unknown") or "Unknown"),
            relation_context=f"out:{str(edge.relation)}",
            provenance=str(getattr(edge, "provenance", "") or ""),
            turn_id=int(getattr(edge, "turn_id", -1)),
        )
        self._update_node_annotations(
            target_id,
            node_type=str(getattr(edge, "target_type", "Unknown") or "Unknown"),
            relation_context=f"in:{str(edge.relation)}",
            provenance=str(getattr(edge, "provenance", "") or ""),
            turn_id=int(getattr(edge, "turn_id", -1)),
        )

        edge_key = edge.relation
        if self.graph.has_edge(source_id, target_id, key=edge_key):
            data = self.graph[source_id][target_id][edge_key]
            prev_conf = float(data.get("confidence", 0.5))
            prev_count = int(data.get("visit_count", 1))
            new_count = prev_count + 1

            data["confidence"] = (prev_conf * prev_count + float(edge.confidence)) / max(1, new_count)
            data["visit_count"] = new_count

            evidence_items = data.get("evidence_items", [])
            if not isinstance(evidence_items, list):
                evidence_items = []
            if edge.evidence and edge.evidence not in evidence_items:
                evidence_items.append(edge.evidence)
            data["evidence_items"] = evidence_items[-20:]
            data["evidence"] = evidence_items[-1] if evidence_items else ""

            provenance_items = data.get("provenance_items", [])
            if not isinstance(provenance_items, list):
                provenance_items = []
            if edge.provenance and edge.provenance not in provenance_items:
                provenance_items.append(edge.provenance)
            data["provenance_items"] = provenance_items[-20:]
            data["provenance"] = provenance_items[-1] if provenance_items else "extract"

            turn_ids = data.get("turn_ids", [])
            if not isinstance(turn_ids, list):
                turn_ids = []
            if edge.turn_id not in turn_ids:
                turn_ids.append(int(edge.turn_id))
            data["turn_ids"] = turn_ids[-50:]
            data["turn_id"] = int(edge.turn_id)
            return

        evidence_items = [edge.evidence] if edge.evidence else []
        provenance_items = [edge.provenance] if edge.provenance else []
        turn_ids = [int(edge.turn_id)]

        self.graph.add_edge(
            source_id,
            target_id,
            key=edge_key,
            relation=edge.relation,
            confidence=float(edge.confidence),
            evidence=edge.evidence,
            evidence_items=evidence_items,
            turn_id=int(edge.turn_id),
            turn_ids=turn_ids,
            provenance=edge.provenance,
            provenance_items=provenance_items,
            visit_count=1,
        )

    def get_unexplored_nodes(self) -> List[NodeModel]:
        result: List[NodeModel] = []
        for node_id, data in self.graph.nodes(data=True):
            if bool(data.get("is_explored", False)):
                continue
            result.append(self._normalize_node_payload(str(node_id), data))
        return result

    def get_subgraph_payload(self, center_node_id: str, hops: int = 2) -> Dict[str, Any]:
        """Return hop-limited neighborhood as a structured payload."""
        center = str(center_node_id or "").strip()
        if not center:
            return {"error": "center_node_id is empty"}
        if center not in self.graph:
            return {"error": "center_node_id not found", "center": center}

        max_hops = max(0, int(hops))
        undirected = self.graph.to_undirected()
        lengths = nx.single_source_shortest_path_length(undirected, center, cutoff=max_hops)
        selected_nodes = set(lengths.keys())
        sub_g = self.graph.subgraph(selected_nodes).copy()

        nodes_payload = []
        for node_id, data in sub_g.nodes(data=True):
            node_model = self._normalize_node_payload(str(node_id), data)
            nodes_payload.append(node_model.model_dump())

        edges_payload = []
        for source, target, key, data in sub_g.edges(keys=True, data=True):
            edges_payload.append(
                {
                    "source": str(source),
                    "target": str(target),
                    "relation": str(data.get("relation", key)),
                    "confidence": float(data.get("confidence", 0.5)),
                    "visit_count": int(data.get("visit_count", 1)),
                    "evidence": str(data.get("evidence", "")),
                    "turn_id": int(data.get("turn_id", -1)),
                    "provenance": str(data.get("provenance", "extract")),
                }
            )

        payload = {
            "center": center,
            "hops": max_hops,
            "node_count": len(nodes_payload),
            "edge_count": len(edges_payload),
            "nodes": nodes_payload,
            "edges": edges_payload,
        }
        return payload

    def get_subgraph(self, center_node_id: str, hops: int = 2) -> str:
        """Return a compact JSON string for the hop-limited neighborhood."""
        payload = self.get_subgraph_payload(center_node_id=center_node_id, hops=hops)
        return json.dumps(payload, ensure_ascii=False)

    def get_node_degree(self, node_id: str) -> int:
        """Return node degree (in+out) after canonical resolution."""
        canonical_id = self._resolve_canonical_node_id(node_id)
        if not canonical_id or not self.graph.has_node(canonical_id):
            return 0
        return int(self.graph.degree(canonical_id))

    def get_graph_stats(self) -> Dict[str, Any]:
        node_count = self.graph.number_of_nodes()
        edge_count = self.graph.number_of_edges()

        if node_count == 0:
            return {
                "node_count": 0,
                "edge_count": 0,
                "connected_components": 0,
                "weakly_connected_components": 0,
                "strongly_connected_components": 0,
                "average_degree": 0.0,
                "average_in_degree": 0.0,
                "average_out_degree": 0.0,
                "density": 0.0,
            }

        weak_cc = nx.number_weakly_connected_components(self.graph)
        strong_cc = nx.number_strongly_connected_components(self.graph)
        undirected_cc = nx.number_connected_components(self.graph.to_undirected())

        avg_degree = float((2.0 * edge_count) / node_count)
        avg_in = float(sum(dict(self.graph.in_degree()).values()) / node_count)
        avg_out = float(sum(dict(self.graph.out_degree()).values()) / node_count)

        return {
            "node_count": int(node_count),
            "edge_count": int(edge_count),
            "connected_components": int(undirected_cc),
            "weakly_connected_components": int(weak_cc),
            "strongly_connected_components": int(strong_cc),
            "average_degree": round(avg_degree, 6),
            "average_in_degree": round(avg_in, 6),
            "average_out_degree": round(avg_out, 6),
            "density": round(float(nx.density(self.graph)), 6),
        }

    def get_topology_summary_for_llm(self, max_nodes: int = 50, max_edges_per_node: int = 5) -> str:
        """Return a compact structural KG summary optimized for LLM gap probing."""
        if self.graph.number_of_nodes() == 0:
            return "Knowledge graph is currently empty."

        max_nodes = max(5, int(max_nodes))
        max_edges_per_node = max(1, int(max_edges_per_node))

        degree_dict = dict(self.graph.degree())
        top_nodes = sorted(degree_dict.keys(), key=lambda x: degree_dict[x], reverse=True)[:max_nodes]

        stats = self.get_graph_stats()
        lines: List[str] = []
        lines.append(
            "KG Stats: "
            f"nodes={stats.get('node_count', 0)}, "
            f"edges={stats.get('edge_count', 0)}, "
            f"components={stats.get('connected_components', 0)}, "
            f"density={stats.get('density', 0.0)}"
        )
        lines.append("Core entities and outgoing relations:")

        for node in top_nodes:
            out_edges = list(self.graph.out_edges(node, keys=True, data=True))
            if not out_edges:
                continue
            snippets = []
            for _, target, key, data in out_edges[:max_edges_per_node]:
                relation = str(data.get("relation", key) or "related_to")
                snippets.append(f"({relation})->{target}")
            if snippets:
                lines.append(f"- {node} : {', '.join(snippets)}")

        return "\n".join(lines)

    def export_to_json(self, filepath: str) -> None:
        output_path = str(filepath or "").strip()
        if not output_path:
            raise ValueError("filepath must be non-empty")

        parent = os.path.dirname(output_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        nodes_payload = []
        for node_id, data in self.graph.nodes(data=True):
            nodes_payload.append(self._normalize_node_payload(str(node_id), data).model_dump())

        edges_payload = []
        for source, target, key, data in self.graph.edges(keys=True, data=True):
            edge = EdgeModel(
                source=str(source),
                target=str(target),
                relation=str(data.get("relation", key)),
                confidence=float(data.get("confidence", 0.5)),
                evidence=str(data.get("evidence", "")),
                turn_id=int(data.get("turn_id", -1)),
                provenance=str(data.get("provenance", "extract")),
            )
            edge_item = edge.model_dump()
            edge_item["visit_count"] = int(data.get("visit_count", 1))
            edge_item["turn_ids"] = data.get("turn_ids", [edge.turn_id])
            edge_item["evidence_items"] = data.get("evidence_items", [edge.evidence] if edge.evidence else [])
            edge_item["provenance_items"] = data.get("provenance_items", [edge.provenance])
            edges_payload.append(edge_item)

        payload = {
            "meta": {
                "exported_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "graph_type": "networkx.MultiDiGraph",
            },
            "stats": self.get_graph_stats(),
            "nodes": nodes_payload,
            "edges": edges_payload,
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
