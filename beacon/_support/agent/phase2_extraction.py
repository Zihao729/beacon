"""Main-method triple extraction and local schema normalization."""
import json
import os
import re
from datetime import datetime
from difflib import SequenceMatcher
from typing import List, Optional, Type
from pydantic import BaseModel, RootModel
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from beacon._support.rag_framework.llm_interface import LlmInterface
from .models import EdgeModel, RawTripletModel, SchemaModel


class RawTripletListModel(RootModel[List[RawTripletModel]]):
    pass

def _strict_paper_mode() -> bool:
    return str(os.getenv("IKEA_CRAWLER_STRICT_PAPER_MODE", "0")).strip().lower() in {"1", "true", "yes"}

def _schema_evolution_enabled() -> bool:
    return os.getenv("IKEA_SCHEMA_EVOLUTION_ENABLE", "1").lower() not in {"0", "false", "no"}

def _schema_orphan_log_path() -> str:
    return os.getenv(
        "IKEA_SCHEMA_EVOLUTION_ORPHAN_LOG",
        os.path.join("output", "experiments", "schema_evolution", "orphan_pool.jsonl"),
    )

def _truncate_field(text: str, max_len: int = 320) -> str:
    t = str(text or "").strip()
    if len(t) <= max_len:
        return t
    return t[:max_len] + " ...<truncated>"

def record_schema_orphan(
    *,
    reason: str,
    head: str,
    relation: str,
    tail: str,
    schema: Optional[SchemaModel],
    turn_id: int = -1,
    provenance: str = "",
    source: str = "phase2",
) -> None:
    if not _schema_evolution_enabled():
        return
    try:
        allowed_entity_types = [
            str(x).strip() for x in list(getattr(schema, "allowed_entity_types", []) or []) if str(x).strip()
        ]
        allowed_relation_types = [
            str(x).strip() for x in list(getattr(schema, "allowed_relation_types", []) or []) if str(x).strip()
        ]
        row = {
            "ts": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "run_id": str(os.getenv("IKEA_RUN_ID", "") or ""),
            "reason": str(reason or "unknown"),
            "source": str(source or "phase2"),
            "turn_id": int(turn_id),
            "provenance": str(provenance or ""),
            "head": _truncate_field(head),
            "relation": _truncate_field(relation),
            "tail": _truncate_field(tail),
            "allowed_entity_types": list(allowed_entity_types),
            "allowed_relation_types": list(allowed_relation_types),
        }
        path = _schema_orphan_log_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        # Orphan buffering is best-effort and must never break online extraction.
        pass

def _build_default_llm():
    from beacon.client import _build_default_llm as factory
    return factory()

def _build_slm_llm():
    from beacon.client import _build_default_llm as factory
    return factory()

def _extract_json_text(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw, flags=re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return raw

@retry(
    reraise=True,
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(Exception),
)
def _ask_structured(llm: Optional[LlmInterface], prompt: str, response_model: Type[BaseModel]):
    if llm is None:
        raise RuntimeError("No LLM configured for structured generation")
    if hasattr(llm, "ask_structured"):
        return llm.ask_structured(prompt, response_model=response_model, temperature=0.2)
    # Legacy fallback: when native structured API is unavailable, force JSON-only text output.
    raw = llm.ask(prompt + "\n\nReturn STRICT JSON only.")
    payload = _extract_json_text(raw)
    return response_model.model_validate_json(payload)

def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip())

def _is_noise_entity(text: str) -> bool:
    t = _normalize_text(text).lower()
    if not t:
        return True
    noise = {
        "it", "its", "they", "them", "this", "that", "these", "those", "there", "something",
        "thing", "stuff", "entity", "object", "node", "module", "system", "platform",
    }
    if t in noise:
        return True
    if len(t) <= 1:
        return True
    return False

def _best_relation_match(raw_relation: str, allowed_relations: List[str]) -> Optional[str]:
    rel = _normalize_text(raw_relation).lower()
    if not rel or not allowed_relations:
        return None
    allowed = [str(x).strip() for x in allowed_relations if str(x).strip()]
    if not allowed:
        return None

    rel_norm = rel.replace(" ", "_")
    for a in allowed:
        if rel_norm == a.lower() or rel == a.lower():
            return a

    best = None
    best_score = 0.0
    for a in allowed:
        score = SequenceMatcher(None, rel_norm, a.lower()).ratio()
        if score > best_score:
            best_score = score
            best = a
    if best is not None and best_score >= 0.62:
        return best
    return None

def _dedupe_edges(edges: List[EdgeModel]) -> List[EdgeModel]:
    out: List[EdgeModel] = []
    seen = set()
    for e in edges:
        key = (e.source.lower(), e.relation.lower(), e.target.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(e)
    return out

def _choose_allowed_type(candidate: str, allowed_entity_types: List[str]) -> str:
    cand = _normalize_text(candidate).lower()
    if not cand:
        return "Unknown"
    allowed = [str(x).strip() for x in (allowed_entity_types or []) if str(x).strip()]
    if not allowed:
        return "Unknown"

    # Exact/case-insensitive match first.
    for a in allowed:
        if cand == a.lower():
            return a

    # Then token overlap by type name.
    cand_tokens = set(re.findall(r"[a-z]+", cand))
    best = None
    best_score = 0
    for a in allowed:
        a_tokens = set(re.findall(r"[a-z]+", a.lower()))
        if not a_tokens:
            continue
        score = len(cand_tokens & a_tokens)
        if score > best_score:
            best_score = score
            best = a
    if best is not None and best_score > 0:
        return best
    return "Unknown"

def _infer_entity_type(entity_text: str, schema: SchemaModel) -> str:
    text = _normalize_text(entity_text).lower()
    if not text:
        return "Unknown"

    # Domain-agnostic fallback typing: map only by similarity against allowed schema types.
    return _choose_allowed_type(text, schema.allowed_entity_types)

def zero_shot_extract(
    rag_response_text: str,
    schema: Optional[SchemaModel] = None,
    llm: Optional[LlmInterface] = None,
    existing_triplets: Optional[List[RawTripletModel]] = None,
    additional_only: bool = False,
) -> List[RawTripletModel]:
    """Divergent extraction: greedily collect as many raw triplets as possible."""
    active_llm = llm or _build_default_llm()
    text = _normalize_text(rag_response_text)
    if not text:
        return []

    max_chars = max(2000, int(os.getenv("IKEA_PHASE2_EXTRACT_MAX_CHARS", "22000")))
    known_rows = [
        {
            "head": _normalize_text(x.head),
            "relation": _normalize_text(x.relation),
            "tail": _normalize_text(x.tail),
        }
        for x in list(existing_triplets or [])
        if _normalize_text(getattr(x, "head", ""))
        and _normalize_text(getattr(x, "relation", ""))
        and _normalize_text(getattr(x, "tail", ""))
    ]
    if len(known_rows) > 120:
        known_rows = known_rows[:120]

    allowed_entity_types = [str(x).strip() for x in list(getattr(schema, "allowed_entity_types", []) or []) if str(x).strip()]
    allowed_relation_types = [str(x).strip() for x in list(getattr(schema, "allowed_relation_types", []) or []) if str(x).strip()]
    soft_schema_block = ""
    if allowed_entity_types or allowed_relation_types:
        soft_schema_block = (
            "\nSoft constraints (prioritize these when possible):\n"
            f"Entity types: {json.dumps(allowed_entity_types, ensure_ascii=False)}\n"
            f"Relation types: {json.dumps(allowed_relation_types, ensure_ascii=False)}\n"
        )

    extra_rules = ""
    if additional_only:
        extra_rules += "\n5. Prefer additional triplets not already extracted; avoid duplicate rows."
    if os.getenv("IKEA_MIX6_EXTRACT_SCHEMA_HARDEN", "0").lower() not in {"0", "false", "no"}:
        if allowed_relation_types:
            extra_rules += (
                "\n6. relation should be selected from the provided Relation types whenever possible; avoid inventing new relation names."
            )
        if allowed_entity_types:
            extra_rules += (
                "\n7. head/tail should align with the provided Entity types; prefer canonical type-consistent wording."
            )
    if os.getenv("IKEA_MIX6_EXTRACT_ENTITY_HARDEN", "0").lower() not in {"0", "false", "no"}:
        extra_rules += (
            "\n8. head and tail must be short entity phrases (noun-like), not full clauses or sentences."
            "\n9. Prefer 1-8 tokens for head/tail and avoid commas/semicolons in entities."
            "\n10. If an entity appears as a long sentence fragment, shorten it to the nearest canonical noun phrase."
        )
    known_block = ""
    if known_rows:
        known_block = "\nAlready extracted triplets (do not repeat unless strictly necessary):\n" + json.dumps(known_rows, ensure_ascii=False)

    prompt = f"""
Read the text and extract as many grounded relation triplets as possible.
Maximize information coverage while staying faithful to the text.

Text:
{text[:max_chars]}
{known_block}
{soft_schema_block}

Rules:
1. Extract relation triplets with fields: head, relation, tail.
2. Only include relations that are explicitly supported by the text.
3. Treat schema hints above as soft constraints: prefer them but do not force-fit unsupported relations.
4. No commentary outside the structured result.
{extra_rules}
"""

    try:
        parsed = _ask_structured(active_llm, prompt, RawTripletListModel)
        return list(parsed.root or [])
    except Exception as exc:
        raise RuntimeError("Structured triple extraction failed; no silent empty-result fallback") from exc

def slm_zero_shot_extract(
    rag_response_text: str,
    schema: Optional[SchemaModel] = None,
    llm: Optional[LlmInterface] = None,
    existing_triplets: Optional[List[RawTripletModel]] = None,
    additional_only: bool = False,
) -> List[RawTripletModel]:
    """Run extraction with a dedicated SLM endpoint/model, reusing phase2 extraction prompt and schema hints."""
    active_slm = llm or _build_slm_llm()
    return zero_shot_extract(
        rag_response_text=rag_response_text,
        schema=schema,
        llm=active_slm,
        existing_triplets=existing_triplets,
        additional_only=additional_only,
    )

def normalize_and_validate(raw_triplets: List[RawTripletModel], schema: SchemaModel, llm: Optional[LlmInterface]=None, turn_id: int=-1, confidence: float=0.72, provenance: str='extract') -> List[EdgeModel]:
    """Main-method local schema normalization; unused LLM-normalization experiment omitted."""
    if not raw_triplets:
        return []
    allowed_relations = [x for x in schema.allowed_relation_types or [] if str(x).strip()]
    edges: List[EdgeModel] = []
    for row in raw_triplets:
        head = _normalize_text(row.head)
        relation = _normalize_text(row.relation)
        tail = _normalize_text(row.tail)
        if _is_noise_entity(head) or _is_noise_entity(tail):
            continue
        mapped_relation = _best_relation_match(relation, allowed_relations)
        if mapped_relation is None:
            record_schema_orphan(reason='raw_relation_unmapped', head=head, relation=relation, tail=tail, schema=schema, turn_id=int(turn_id), provenance=str(provenance or ''), source='normalize_local_fallback')
            continue
        try:
            edges.append(EdgeModel(source=head, relation=mapped_relation, target=tail, source_type=_infer_entity_type(head, schema), target_type=_infer_entity_type(tail, schema), confidence=float(confidence), turn_id=int(turn_id), provenance=provenance))
        except Exception:
            continue
    return _dedupe_edges(edges)
