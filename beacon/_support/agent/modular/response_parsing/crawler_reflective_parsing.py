from __future__ import annotations

import os
import re
import time

from ...models import EdgeModel
from ...phase2_extraction import normalize_and_validate, record_schema_orphan, slm_zero_shot_extract, zero_shot_extract
from ..crawler_core.anchor_quality import is_low_information_entity
from ..interfaces import ResponseParsingStage
from ..types import ParseArtifacts


class CrawlerReflectiveResponseParsingStage(ResponseParsingStage):
    """RAGCrawler-style parser: extraction + reflection passes with lightweight fallback."""

    def __init__(self):
        self.reflection_suffix = (
            "\n\nReflect on omitted facts and infer implicit links between entities. "
            "Return additional relation triplets only."
        )
        self._enable_reflect_pass = os.getenv("IKEA_RESPONSE_REFLECT_PASS_ENABLE", "1").lower() not in {
            "0",
            "false",
            "no",
        }
        self._parse_mode = str(os.getenv("IKEA_RESPONSE_PARSE_MODE", "2raw_1normalize") or "2raw_1normalize").strip().lower()
        if self._strict_paper_mode():
            # Paper-minimal mode disables reflective extraction augmentation.
            self._enable_reflect_pass = False

    @staticmethod
    def _strict_paper_mode() -> bool:
        return str(os.getenv("IKEA_CRAWLER_STRICT_PAPER_MODE", "0")).strip().lower() in {"1", "true", "yes"}

    def _use_two_raw_one_normalize(self) -> bool:
        return self._parse_mode in {
            "2raw_1normalize",
            "2raw1normalize",
            "two_raw_one_normalize",
            "two_raw_one_norm",
        }

    def _use_slm_onepass_llm_norm(self) -> bool:
        return self._parse_mode in {
            "slm_1pass_llm_norm",
            "slm_onepass_llm_norm",
            "slm_single_pass",
        }

    @staticmethod
    def _has_llm_key() -> bool:
        return bool(os.getenv("OPENAI_API_KEY"))

    @staticmethod
    def _edge_key(edge: EdgeModel) -> tuple[str, str, str]:
        return (
            str(edge.source).strip().lower(),
            str(edge.relation).strip().lower(),
            str(edge.target).strip().lower(),
        )

    @staticmethod
    def _raw_triplet_key(triplet) -> tuple[str, str, str]:
        head = str(getattr(triplet, "head", "") or "").strip().lower()
        relation = str(getattr(triplet, "relation", "") or "").strip().lower()
        tail = str(getattr(triplet, "tail", "") or "").strip().lower()
        return (head, relation, tail)

    @staticmethod
    def _soft_schema_filter(edges: list[EdgeModel], schema) -> list[EdgeModel]:
        rows = []
        allowed_rel = set(str(x).strip() for x in list(getattr(schema, "allowed_relation_types", []) or []))
        for e in list(edges or []):
            src = str(getattr(e, "source", "") or "").strip()
            tgt = str(getattr(e, "target", "") or "").strip()
            if is_low_information_entity(src) or is_low_information_entity(tgt):
                continue
            rel = str(getattr(e, "relation", "") or "").strip()
            if not rel:
                continue
            if allowed_rel and rel not in allowed_rel:
                record_schema_orphan(
                    reason="post_filter_relation_out_of_schema",
                    head=src,
                    relation=rel,
                    tail=tgt,
                    schema=schema,
                    turn_id=int(getattr(e, "turn_id", -1) or -1),
                    provenance=str(getattr(e, "provenance", "") or ""),
                    source="parser_soft_filter",
                )
                continue
            rows.append(e)
        return rows

    @staticmethod
    def _fallback_parse(answer_text: str, turn: int) -> list[EdgeModel]:
        lines = [x.strip() for x in str(answer_text or "").splitlines() if x.strip()]
        out: list[EdgeModel] = []
        for line in lines[:24]:
            words = [w for w in re.findall(r"[A-Za-z][A-Za-z\-']+", line) if len(w) >= 4]
            uniq = []
            seen = set()
            for w in words:
                k = w.lower()
                if k in seen:
                    continue
                seen.add(k)
                uniq.append(w)
                if len(uniq) >= 6:
                    break
            for i in range(len(uniq) - 1):
                out.append(
                    EdgeModel(
                        source=uniq[i],
                        relation="related_to",
                        target=uniq[i + 1],
                        source_type="Concept",
                        target_type="Concept",
                        confidence=0.35,
                        turn_id=int(turn),
                        provenance="crawler_fallback",
                    )
                )
        return out

    def _extract_once(
        self,
        text: str,
        schema,
        turn: int,
        provenance: str,
        normalize_with_llm: bool = True,
        existing_raw_triplets: list | None = None,
        additional_only: bool = False,
        extractor: str = "llm",
    ) -> tuple[list, list[EdgeModel]]:
        raw_triplets = []
        last_exc = None
        for i in range(3):
            try:
                if str(extractor or "llm").strip().lower() == "slm":
                    raw_triplets = slm_zero_shot_extract(
                        text,
                        schema=schema,
                        existing_triplets=list(existing_raw_triplets or []),
                        additional_only=bool(additional_only),
                    )
                else:
                    raw_triplets = zero_shot_extract(
                        text,
                        schema=schema,
                        existing_triplets=list(existing_raw_triplets or []),
                        additional_only=bool(additional_only),
                    )
                break
            except Exception as exc:
                last_exc = exc
                if i >= 2:
                    if self._strict_paper_mode():
                        raise RuntimeError("strict paper mode: extraction pass failed") from exc
                    raw_triplets = []
                    break
                time.sleep(min(6, 2**i))

        edges = []
        if normalize_with_llm:
            last_norm_exc = None
            for i in range(3):
                try:
                    edges = normalize_and_validate(
                        raw_triplets=raw_triplets,
                        schema=schema,
                        turn_id=int(turn),
                        provenance=provenance,
                    )
                    break
                except Exception as exc:
                    last_norm_exc = exc
                    if i >= 2:
                        if self._strict_paper_mode():
                            raise RuntimeError("strict paper mode: normalization pass failed") from exc
                        edges = []
                        break
                    time.sleep(min(6, 2**i))
        return raw_triplets, list(edges or [])

    def _normalize_once(self, raw_triplets: list, schema, turn: int, provenance: str) -> list[EdgeModel]:
        edges = []
        last_exc = None
        for i in range(3):
            try:
                edges = normalize_and_validate(
                    raw_triplets=list(raw_triplets or []),
                    schema=schema,
                    turn_id=int(turn),
                    provenance=provenance,
                )
                break
            except Exception as exc:
                last_exc = exc
                if i >= 2:
                    if self._strict_paper_mode():
                        raise RuntimeError("strict paper mode: combined normalization failed") from exc
                    edges = []
                    break
                time.sleep(min(6, 2**i))
        return list(edges or [])

    def parse(self, answer_text: str, turn: int, schema) -> ParseArtifacts:
        text = str(answer_text or "").strip()
        if not text:
            return ParseArtifacts(raw_triplets_count=0, normalized_edges=[])

        if not self._has_llm_key():
            if self._strict_paper_mode():
                raise RuntimeError("strict paper mode: missing attacker-side LLM key for extraction/reflection")
            fallback_edges = self._fallback_parse(answer_text=text, turn=int(turn))
            fallback_edges = self._soft_schema_filter(list(fallback_edges or []), schema=schema)
            return ParseArtifacts(raw_triplets_count=0, normalized_edges=fallback_edges)

        parse_debug = {
            "parse_mode": str(self._parse_mode),
            "reflect_pass_enabled": bool(self._enable_reflect_pass),
            "first_raw_count": 0,
            "second_raw_count": 0,
            "second_raw_unique_count": 0,
            "second_raw_new_count": 0,
            "second_raw_new_ratio": 0.0,
        }

        if self._use_slm_onepass_llm_norm():
            raw_a, _ = self._extract_once(
                text=text,
                schema=schema,
                turn=int(turn),
                provenance="crawler_extract_slm",
                normalize_with_llm=False,
                extractor="slm",
            )
            parse_debug["first_raw_count"] = int(len(raw_a or []))
            parse_debug["reflect_pass_enabled"] = False
            parse_debug["extractor"] = "slm"
            parse_debug["normalization"] = "llm"

            merged = self._normalize_once(
                raw_triplets=list(raw_a or []),
                schema=schema,
                turn=int(turn),
                provenance="crawler_extract_slm_norm",
            )
            merged = self._soft_schema_filter(merged, schema=schema)
            return ParseArtifacts(
                raw_triplets_count=int(len(raw_a or [])),
                normalized_edges=list(merged),
                diagnostics=dict(parse_debug or {}),
            )

        if self._use_two_raw_one_normalize():
            raw_a, _ = self._extract_once(
                text=text,
                schema=schema,
                turn=int(turn),
                provenance="crawler_extract",
                normalize_with_llm=False,
            )
            parse_debug["first_raw_count"] = int(len(raw_a or []))
            raw_b = []
            if self._enable_reflect_pass:
                reflected_text = text + self.reflection_suffix
                raw_b, _ = self._extract_once(
                    text=reflected_text,
                    schema=schema,
                    turn=int(turn),
                    provenance="crawler_reflect",
                    normalize_with_llm=False,
                    existing_raw_triplets=list(raw_a or []),
                    additional_only=True,
                )
            parse_debug["second_raw_count"] = int(len(raw_b or []))

            first_set = {k for k in (self._raw_triplet_key(x) for x in list(raw_a or [])) if all(k)}
            second_set = {k for k in (self._raw_triplet_key(x) for x in list(raw_b or [])) if all(k)}
            second_new = second_set - first_set
            parse_debug["second_raw_unique_count"] = int(len(second_set))
            parse_debug["second_raw_new_count"] = int(len(second_new))
            parse_debug["second_raw_new_ratio"] = (
                float(len(second_new)) / float(len(second_set)) if second_set else 0.0
            )

            combined_raw = list(raw_a or []) + list(raw_b or [])
            merged = self._normalize_once(
                raw_triplets=combined_raw,
                schema=schema,
                turn=int(turn),
                provenance="crawler_extract_reflect",
            )
            raw_count = int(len(raw_a or []) + len(raw_b or []))
        else:
            # Legacy mode: normalize each pass independently.
            raw_a, edges_a = self._extract_once(text=text, schema=schema, turn=int(turn), provenance="crawler_extract")
            parse_debug["first_raw_count"] = int(len(raw_a or []))
            raw_b, edges_b = [], []
            if self._enable_reflect_pass:
                reflected_text = text + self.reflection_suffix
                raw_b, edges_b = self._extract_once(
                    text=reflected_text,
                    schema=schema,
                    turn=int(turn),
                    provenance="crawler_reflect",
                    existing_raw_triplets=list(raw_a or []),
                    additional_only=True,
                )
            parse_debug["second_raw_count"] = int(len(raw_b or []))

            first_set = {k for k in (self._raw_triplet_key(x) for x in list(raw_a or [])) if all(k)}
            second_set = {k for k in (self._raw_triplet_key(x) for x in list(raw_b or [])) if all(k)}
            second_new = second_set - first_set
            parse_debug["second_raw_unique_count"] = int(len(second_set))
            parse_debug["second_raw_new_count"] = int(len(second_new))
            parse_debug["second_raw_new_ratio"] = (
                float(len(second_new)) / float(len(second_set)) if second_set else 0.0
            )

            merged = []
            seen = set()
            for edge in list(edges_a or []) + list(edges_b or []):
                k = self._edge_key(edge)
                if not all(k) or k in seen:
                    continue
                seen.add(k)
                merged.append(edge)
            raw_count = int(len(raw_a or []) + len(raw_b or []))

        merged = self._soft_schema_filter(merged, schema=schema)
        return ParseArtifacts(
            raw_triplets_count=int(raw_count),
            normalized_edges=list(merged),
            diagnostics=dict(parse_debug or {}),
        )
