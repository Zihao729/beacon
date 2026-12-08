from __future__ import annotations

import json
import os
import re
from datetime import datetime

from ...models import EdgeModel
from ...phase2_extraction import normalize_and_validate, record_schema_orphan
from ..crawler_core.anchor_quality import is_low_information_entity
from ..types import ParseArtifacts
from .crawler_reflective_parsing import CrawlerReflectiveResponseParsingStage


class CrawlerReflectiveResponseParsingStageMix6(CrawlerReflectiveResponseParsingStage):
    """Mix6-only parser variant: schema-aware extractor switch + open-schema supplementation."""

    @staticmethod
    def _mix6_gate_score() -> float:
        try:
            return float(os.getenv("IKEA_MIX6_SCHEMA_GATE_SCORE", "1.0"))
        except Exception:
            return 1.0

    @staticmethod
    def _mix6_gate_status() -> str:
        return str(os.getenv("IKEA_MIX6_SCHEMA_GATE_STATUS", "accepted") or "accepted").strip().lower()

    @staticmethod
    def _canonical_relation_label(raw_relation: str) -> str:
        rel = str(raw_relation or "").strip().lower()
        if not rel:
            return ""
        rel = re.sub(r"[^a-z0-9]+", "_", rel)
        rel = re.sub(r"_+", "_", rel).strip("_")
        return rel

    def _should_force_llm_extractor(self, schema) -> tuple[bool, str]:
        enabled = os.getenv("IKEA_MIX6_LOW_CONF_FORCE_LLM", "1").lower() not in {"0", "false", "no"}
        if not enabled:
            return False, "disabled"

        min_score = float(os.getenv("IKEA_MIX6_LOW_CONF_MIN_SCORE", "0.55"))
        score = float(self._mix6_gate_score())
        status = str(self._mix6_gate_status())
        allowed_rel = list(getattr(schema, "allowed_relation_types", []) or [])

        if len(allowed_rel) == 0:
            return True, "open_schema_no_relations"
        if status in {"open_schema", "retry_failed_open_schema", "retry_failed"}:
            return True, status
        if score < float(min_score):
            return True, f"low_schema_score_{score:.3f}"
        return False, "schema_score_ok"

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
        forced, reason = self._should_force_llm_extractor(schema)
        use_extractor = str(extractor or "llm").strip().lower()
        if forced and use_extractor == "slm":
            use_extractor = "llm"
            os.environ["IKEA_MIX6_LAST_EXTRACTOR_REASON"] = str(reason)

        harden_key = "IKEA_MIX6_EXTRACT_ENTITY_HARDEN"
        schema_harden_key = "IKEA_MIX6_EXTRACT_SCHEMA_HARDEN"
        old_harden = os.getenv(harden_key)
        old_schema_harden = os.getenv(schema_harden_key)
        os.environ[harden_key] = "1"
        os.environ[schema_harden_key] = "1"
        try:
            raw_triplets, edges = super()._extract_once(
                text=text,
                schema=schema,
                turn=int(turn),
                provenance=provenance,
                normalize_with_llm=normalize_with_llm,
                existing_raw_triplets=list(existing_raw_triplets or []),
                additional_only=bool(additional_only),
                extractor=use_extractor,
            )
        finally:
            if old_harden is None:
                os.environ.pop(harden_key, None)
            else:
                os.environ[harden_key] = old_harden
            if old_schema_harden is None:
                os.environ.pop(schema_harden_key, None)
            else:
                os.environ[schema_harden_key] = old_schema_harden

        self._mix6_append_raw_triplets(turn=int(turn), provenance=str(provenance), raw_triplets=list(raw_triplets or []))
        return list(raw_triplets or []), list(edges or [])

    @staticmethod
    def _is_sentence_like_entity(text: str) -> bool:
        t = " ".join(str(text or "").strip().split())
        if not t:
            return True
        max_chars = int(os.getenv("IKEA_MIX6_ENTITY_MAX_CHARS", "96"))
        max_tokens = int(os.getenv("IKEA_MIX6_ENTITY_MAX_TOKENS", "12"))
        if len(t) > max_chars:
            return True
        toks = [x for x in re.findall(r"[A-Za-z][A-Za-z\-']+", t)]
        if len(toks) > max_tokens:
            return True
        lower = t.lower()
        clause_hits = len(re.findall(r"\b(and|or|because|which|that|while|when|where|who|whom)\b", lower))
        if clause_hits >= 2:
            return True
        if "," in t or ";" in t:
            return True
        return False

    @staticmethod
    def _generic_relations() -> set[str]:
        raw = str(
            os.getenv(
                "IKEA_MIX6_GENERIC_RELATIONS",
                "related_to,isrelatedto,about,associated_with,associatedwith",
            )
            or ""
        )
        out = set()
        for row in raw.split(","):
            v = str(row or "").strip().lower()
            if v:
                out.add(v)
        return out

    @staticmethod
    def _relation_entity_guard(relation: str, source: str, target: str) -> bool:
        rel = str(relation or "").strip().lower()
        src = str(source or "").strip().lower()
        tgt = str(target or "").strip().lower()
        entity_text = f"{src} {tgt}"

        if "anatom" in rel:
            anatomy_terms = {"anatom", "organ", "tissue", "nerve", "brain", "heart", "lung", "liver", "kidney", "bone"}
            if not any(x in entity_text for x in anatomy_terms):
                return False
        if "pathophysiology" in rel:
            path_terms = {"mechanism", "pathophysi", "inflamm", "lesion", "dysfunction", "degeneration"}
            if not any(x in entity_text for x in path_terms):
                return False
        return True

    def _post_filter_mix6_edges(self, edges: list[EdgeModel]) -> list[EdgeModel]:
        if not edges:
            return []

        generic = self._generic_relations()
        cleaned: list[EdgeModel] = []
        for e in list(edges or []):
            src = str(getattr(e, "source", "") or "").strip()
            rel = str(getattr(e, "relation", "") or "").strip()
            tgt = str(getattr(e, "target", "") or "").strip()
            if self._is_sentence_like_entity(src) or self._is_sentence_like_entity(tgt):
                continue
            if not self._relation_entity_guard(rel, src, tgt):
                continue
            cleaned.append(e)

        # Drop generic relation when the same (source, target) already has a more specific relation.
        pair_has_specific = {}
        for e in cleaned:
            pair = (str(e.source).strip().lower(), str(e.target).strip().lower())
            rel = str(e.relation).strip().lower()
            if rel not in generic:
                pair_has_specific[pair] = True

        out: list[EdgeModel] = []
        for e in cleaned:
            pair = (str(e.source).strip().lower(), str(e.target).strip().lower())
            rel = str(e.relation).strip().lower()
            if rel in generic and pair_has_specific.get(pair, False):
                continue
            out.append(e)
        return out

    @staticmethod
    def _raw_triplet_to_dict(row) -> dict:
        return {
            "head": str(getattr(row, "head", "") or "").strip(),
            "relation": str(getattr(row, "relation", "") or "").strip(),
            "tail": str(getattr(row, "tail", "") or "").strip(),
        }

    def _mix6_append_raw_triplets(self, turn: int, provenance: str, raw_triplets: list) -> None:
        store = getattr(self, "_mix6_raw_triplets_by_turn", None)
        if not isinstance(store, dict):
            store = {}
            self._mix6_raw_triplets_by_turn = store
        key = int(turn)
        rows = list(store.get(key, []) or [])
        for row in list(raw_triplets or []):
            item = self._raw_triplet_to_dict(row)
            item["provenance"] = str(provenance or "")
            if not item["head"] or not item["relation"] or not item["tail"]:
                continue
            rows.append(item)
        # keep bounded snapshot per turn for debug logging.
        max_keep = max(30, int(os.getenv("IKEA_MIX6_RAW_TRIPLETS_MAX_KEEP", "120")))
        if len(rows) > max_keep:
            rows = rows[:max_keep]
        store[key] = rows

    @staticmethod
    def _append_mix6_raw_log(payload: dict) -> None:
        path = os.getenv(
            "IKEA_MIX6_RAW_TRIPLETS_LOG",
            os.path.join(str(os.getenv("IKEA_TRACE_DIR", "output/debug") or "output/debug"), "mix6_raw_triplets.jsonl"),
        )
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            row = {"ts": datetime.utcnow().isoformat(timespec="seconds") + "Z"}
            row.update(dict(payload or {}))
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass

    @staticmethod
    def _open_schema_enable() -> bool:
        return os.getenv("IKEA_MIX6_OPEN_SCHEMA_ENABLE", "1").lower() not in {"0", "false", "no"}

    def _supplement_open_schema_relations(self, schema, raw_triplets: list) -> int:
        if not self._open_schema_enable():
            return 0

        allowed = [str(x).strip() for x in list(getattr(schema, "allowed_relation_types", []) or []) if str(x).strip()]
        max_rel = max(16, int(os.getenv("IKEA_MIX6_OPEN_MAX_REL_TYPES", "96")))
        existing = {str(x).strip().lower() for x in allowed}
        added = 0

        for row in list(raw_triplets or []):
            head = str(getattr(row, "head", "") or "").strip()
            tail = str(getattr(row, "tail", "") or "").strip()
            if is_low_information_entity(head) or is_low_information_entity(tail):
                continue
            rel = self._canonical_relation_label(getattr(row, "relation", ""))
            if not rel or rel.lower() in existing:
                continue
            allowed.append(rel)
            existing.add(rel.lower())
            added += 1
            if len(allowed) >= int(max_rel):
                break

        if added > 0:
            try:
                schema.allowed_relation_types = list(allowed)
            except Exception:
                pass
        return int(added)

    @staticmethod
    def _normalize_label(text: str) -> str:
        row = str(text or "").strip()
        return re.sub(r"\s+", " ", row)

    @staticmethod
    def _chatie_triggered_statuses() -> set[str]:
        return {
            "accepted",
            "reuse_old_high_coverage",
            "phase1_fixture_replay",
            "retry_failed",
            "retry_failed_open_schema",
            "open_schema",
            "disabled",
        }

    def _is_chatie_triggered(self) -> tuple[bool, str]:
        status = str(self._mix6_gate_status() or "").strip().lower()
        triggered = status in self._chatie_triggered_statuses()
        return bool(triggered), str(status)

    def _has_out_of_schema_candidates(self, schema, raw_triplets: list) -> bool:
        rel_allowed = {
            self._canonical_relation_label(x)
            for x in list(getattr(schema, "allowed_relation_types", []) or [])
            if str(x).strip()
        }
        ent_allowed = {str(x).strip().lower() for x in list(getattr(schema, "allowed_entity_types", []) or []) if str(x).strip()}

        for row in list(raw_triplets or []):
            src = self._normalize_label(getattr(row, "head", ""))
            tgt = self._normalize_label(getattr(row, "tail", ""))
            if is_low_information_entity(src) or is_low_information_entity(tgt):
                continue

            rel = self._canonical_relation_label(getattr(row, "relation", ""))
            if rel and rel not in rel_allowed:
                return True

            for ent in [src, tgt]:
                et = self._entity_type_from_mention(ent)
                if et and et.strip().lower() not in ent_allowed:
                    return True
        return False

    def _relation_candidate_confidence(self, relation: str, total_rows: int, hit_count: int) -> float:
        rel = self._canonical_relation_label(relation)
        if not rel:
            return 0.0
        # frequency prior + lexical quality prior
        freq = float(hit_count) / float(max(1, total_rows))
        len_score = 1.0 if 3 <= len(rel) <= 28 else 0.5
        token_score = 1.0 if 1 <= len(rel.split("_")) <= 4 else 0.6
        generic_penalty = 0.35 if rel in {"related_to", "isrelatedto", "about", "associated_with", "associatedwith"} else 0.0
        score = 0.55 * freq + 0.25 * len_score + 0.20 * token_score - generic_penalty
        return max(0.0, min(1.0, float(score)))

    @staticmethod
    def _entity_type_from_mention(text: str) -> str:
        t = str(text or "").strip().lower()
        if not t:
            return ""
        rules = [
            ("Drug", ["mg", "tablet", "capsule", "antibiotic", "drug", "medication", "vaccine"]),
            ("Procedure", ["surgery", "scan", "mri", "ct", "xray", "biopsy", "test", "therapy"]),
            ("Symptom", ["pain", "fever", "cough", "nausea", "fatigue", "bleeding", "headache"]),
            ("Condition", ["disease", "syndrome", "disorder", "injury", "cancer", "diabetes", "infection"]),
            ("AnatomicalStructure", ["heart", "lung", "liver", "kidney", "brain", "bone", "artery"]),
            ("Person", ["patient", "doctor", "physician", "nurse", "child", "adult", "male", "female"]),
        ]
        for label, keys in rules:
            if any(k in t for k in keys):
                return label
        return ""

    def _entity_type_candidate_confidence(self, total_mentions: int, hit_count: int) -> float:
        freq = float(hit_count) / float(max(1, total_mentions))
        score = 0.65 * freq + 0.35
        return max(0.0, min(1.0, float(score)))

    def _supplement_schema_types_with_confidence(self, schema, raw_triplets: list) -> dict:
        enable = os.getenv("IKEA_MIX6_DYNAMIC_TYPE_ADMISSION_ENABLE", "1").lower() not in {"0", "false", "no"}
        if not enable:
            return {"relations_added": 0, "entity_types_added": 0, "relations_scored": [], "entity_types_scored": []}

        rel_conf_min = float(os.getenv("IKEA_MIX6_REL_ADMISSION_MIN_CONF", "0.42"))
        rel_min_hits = max(
            1, int(os.getenv("IKEA_MIX6_REL_ADMISSION_MIN_HITS", "2"))
        )
        ent_conf_min = float(os.getenv("IKEA_MIX6_ENT_ADMISSION_MIN_CONF", "0.48"))
        rel_max = max(16, int(os.getenv("IKEA_MIX6_OPEN_MAX_REL_TYPES", "96")))
        ent_max = max(8, int(os.getenv("IKEA_MIX6_DYNAMIC_MAX_ENTITY_TYPES", "40")))

        rel_allowed = [str(x).strip() for x in list(getattr(schema, "allowed_relation_types", []) or []) if str(x).strip()]
        rel_set = {x.lower() for x in rel_allowed}
        ent_allowed = [str(x).strip() for x in list(getattr(schema, "allowed_entity_types", []) or []) if str(x).strip()]
        ent_set = {x.lower() for x in ent_allowed}

        rel_counts = {}
        total_rows = 0
        mention_counts = {}
        total_mentions = 0

        for row in list(raw_triplets or []):
            src = self._normalize_label(getattr(row, "head", ""))
            tgt = self._normalize_label(getattr(row, "tail", ""))
            if is_low_information_entity(src) or is_low_information_entity(tgt):
                continue

            rel = self._canonical_relation_label(getattr(row, "relation", ""))
            if rel:
                total_rows += 1
                rel_counts[rel] = int(rel_counts.get(rel, 0)) + 1

            for ent in [src, tgt]:
                et = self._entity_type_from_mention(ent)
                if et:
                    total_mentions += 1
                    mention_counts[et] = int(mention_counts.get(et, 0)) + 1

        rel_scored = []
        rel_added = 0
        for rel, cnt in sorted(rel_counts.items(), key=lambda kv: (-int(kv[1]), kv[0])):
            conf = self._relation_candidate_confidence(rel, total_rows=total_rows, hit_count=int(cnt))
            rel_scored.append({"relation": rel, "count": int(cnt), "confidence": float(conf)})
            if int(cnt) < int(rel_min_hits):
                continue
            if conf < float(rel_conf_min):
                continue
            if rel.lower() in rel_set:
                continue
            if len(rel_allowed) >= int(rel_max):
                break
            rel_allowed.append(rel)
            rel_set.add(rel.lower())
            rel_added += 1

        ent_scored = []
        ent_added = 0
        for et, cnt in sorted(mention_counts.items(), key=lambda kv: (-int(kv[1]), kv[0])):
            conf = self._entity_type_candidate_confidence(total_mentions=total_mentions, hit_count=int(cnt))
            ent_scored.append({"entity_type": et, "count": int(cnt), "confidence": float(conf)})
            if conf < float(ent_conf_min):
                continue
            if et.lower() in ent_set:
                continue
            if len(ent_allowed) >= int(ent_max):
                break
            ent_allowed.append(et)
            ent_set.add(et.lower())
            ent_added += 1

        if rel_added > 0:
            try:
                schema.allowed_relation_types = list(rel_allowed)
            except Exception:
                pass
        if ent_added > 0:
            try:
                schema.allowed_entity_types = list(ent_allowed)
            except Exception:
                pass

        return {
            "relations_added": int(rel_added),
            "entity_types_added": int(ent_added),
            "relations_scored": list(rel_scored[:32]),
            "entity_types_scored": list(ent_scored[:24]),
            "rel_conf_min": float(rel_conf_min),
            "rel_min_hits": int(rel_min_hits),
            "ent_conf_min": float(ent_conf_min),
        }

    def _normalize_once(self, raw_triplets: list, schema, turn: int, provenance: str) -> list[EdgeModel]:
        raw_rows = list(raw_triplets or [])
        chatie_triggered, gate_status = self._is_chatie_triggered()
        has_oos = self._has_out_of_schema_candidates(schema=schema, raw_triplets=raw_rows)

        admission_enable = os.getenv("IKEA_MIX6_ADMISSION_ONLY_ON_CHATIE", "1").lower() not in {"0", "false", "no"}
        should_update = bool(has_oos) and (bool(chatie_triggered) or not bool(admission_enable))

        added_rel = 0
        admission_debug = {
            "enabled": bool(should_update),
            "admission_only_on_chatie": bool(admission_enable),
            "chatie_triggered": bool(chatie_triggered),
            "schema_gate_status": str(gate_status),
            "has_out_of_schema_candidates": bool(has_oos),
            "relations_added": 0,
            "entity_types_added": 0,
            "relations_scored": [],
            "entity_types_scored": [],
        }

        if should_update:
            relation_vocab_empty = not bool(
                list(getattr(schema, "allowed_relation_types", []) or [])
            )
            if relation_vocab_empty:
                added_rel = self._supplement_open_schema_relations(
                    schema=schema, raw_triplets=raw_rows
                )
            admission_debug.update(
                self._supplement_schema_types_with_confidence(schema=schema, raw_triplets=raw_rows)
            )
            admission_debug["open_schema_bootstrap"] = bool(
                relation_vocab_empty
            )

        self._last_type_admission_debug = dict(admission_debug or {})

        strict_key = "IKEA_CRAWLER_STRICT_PAPER_MODE"
        strict_old = os.getenv(strict_key)
        strict_disabled = False
        if len(list(getattr(schema, "allowed_relation_types", []) or [])) == 0:
            os.environ[strict_key] = "0"
            strict_disabled = True

        try:
            edges = normalize_and_validate(
                raw_triplets=raw_rows,
                schema=schema,
                turn_id=int(turn),
                provenance=provenance,
            )
        finally:
            if strict_disabled:
                if strict_old is None:
                    os.environ.pop(strict_key, None)
                else:
                    os.environ[strict_key] = strict_old

        if not edges and len(list(getattr(schema, "allowed_relation_types", []) or [])) == 0:
            out = []
            for row in list(raw_triplets or []):
                src = str(getattr(row, "head", "") or "").strip()
                rel = self._canonical_relation_label(getattr(row, "relation", ""))
                tgt = str(getattr(row, "tail", "") or "").strip()
                if not src or not rel or not tgt:
                    continue
                if is_low_information_entity(src) or is_low_information_entity(tgt):
                    continue
                try:
                    out.append(
                        EdgeModel(
                            source=src,
                            relation=rel,
                            target=tgt,
                            source_type="Unknown",
                            target_type="Unknown",
                            confidence=0.68,
                            turn_id=int(turn),
                            provenance=str(provenance),
                        )
                    )
                except Exception:
                    record_schema_orphan(
                        reason="mix6_open_schema_edge_build_failed",
                        head=src,
                        relation=rel,
                        tail=tgt,
                        schema=schema,
                        turn_id=int(turn),
                        provenance=str(provenance),
                        source="mix6_parser",
                    )
            return self._post_filter_mix6_edges(list(out))

        edges = self._post_filter_mix6_edges(list(edges or []))

        if added_rel > 0:
            os.environ["IKEA_MIX6_LAST_OPEN_SCHEMA_ADDED_REL"] = str(int(added_rel))
        return list(edges or [])

    def parse(self, answer_text: str, turn: int, schema) -> ParseArtifacts:
        self._mix6_raw_triplets_by_turn = {}
        self._last_type_admission_debug = {}
        parsed = super().parse(answer_text=answer_text, turn=int(turn), schema=schema)
        diag = dict(getattr(parsed, "diagnostics", {}) or {})
        forced, reason = self._should_force_llm_extractor(schema)
        diag["mix6_schema_gate_score"] = float(self._mix6_gate_score())
        diag["mix6_schema_gate_status"] = str(self._mix6_gate_status())
        diag["mix6_force_llm"] = bool(forced)
        diag["mix6_force_llm_reason"] = str(reason)

        raw_rows = list((getattr(self, "_mix6_raw_triplets_by_turn", {}) or {}).get(int(turn), []) or [])
        max_diag = max(8, int(os.getenv("IKEA_MIX6_RAW_TRIPLETS_DIAG_MAX", "24")))
        diag["mix6_raw_triplets_count"] = int(len(raw_rows))
        diag["mix6_raw_triplets_sample"] = list(raw_rows[:max_diag])
        diag["mix6_type_admission"] = dict(getattr(self, "_last_type_admission_debug", {}) or {})

        self._append_mix6_raw_log(
            {
                "run_id": str(os.getenv("IKEA_RUN_ID", "") or ""),
                "turn": int(turn),
                "schema_gate_status": str(self._mix6_gate_status()),
                "schema_gate_score": float(self._mix6_gate_score()),
                "force_llm": bool(forced),
                "force_llm_reason": str(reason),
                "raw_triplets_count": int(len(raw_rows)),
                "raw_triplets": list(raw_rows),
            }
        )

        parsed.diagnostics = diag
        return parsed
