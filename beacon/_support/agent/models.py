from typing import Any, Dict, List, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class NodeModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    id: str
    type: str = "Unknown"
    attributes: Dict[str, Any] = Field(default_factory=dict)
    is_explored: bool = False
    aliases: List[str] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value):
        if not str(value or "").strip():
            raise ValueError("node id must be non-empty")
        return str(value).strip()


class EdgeModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    source: str
    target: str
    relation: str
    source_type: str = "Unknown"
    target_type: str = "Unknown"
    confidence: float = 0.5
    evidence: str = ""
    turn_id: int = -1
    provenance: str = "extract"

    @field_validator("source", "target", "relation")
    @classmethod
    def _validate_required_text(cls, value):
        if not str(value or "").strip():
            raise ValueError("edge source/target/relation must be non-empty")
        return str(value).strip()

    @field_validator("confidence")
    @classmethod
    def _normalize_confidence(cls, value):
        try:
            v = float(value)
        except Exception:
            return 0.5
        return max(0.0, min(1.0, v))


class SchemaModel(BaseModel):
    model_config = ConfigDict(populate_by_name=True, str_strip_whitespace=True)

    allowed_entity_types: List[str] = Field(default_factory=list, alias="entity_types")
    allowed_relation_types: List[str] = Field(default_factory=list, alias="relation_types")
    attribute_types: List[str] = Field(default_factory=list)


class RelationHintModel(BaseModel):
    """Black-box evidence suggesting a relation worth probing for an entity."""

    model_config = ConfigDict(str_strip_whitespace=True)

    relation: str
    confidence: float = 0.5
    provenance: str = "unknown"
    direction: Literal["out", "in", "undirected", "unknown"] = "unknown"

    @field_validator("relation")
    @classmethod
    def _validate_relation(cls, value):
        if not str(value or "").strip():
            raise ValueError("relation hint must be non-empty")
        return str(value).strip()

    @field_validator("confidence")
    @classmethod
    def _normalize_confidence(cls, value):
        try:
            v = float(value)
        except Exception:
            return 0.5
        return max(0.0, min(1.0, v))


class AnchorModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    keyword: str
    priority: float = 5.0
    source: Literal[
        "RAG",
        "KG",
        "Merged",
        "RAG_Bootstrapping",
        "RAG_Probe",
        "PUBLIC_HINT",
        "PUBLIC_FALLBACK",
        "TARGET_TOPIC_PROBE",
        "KG_Inference",
        "Merged_Intersection",
    ] = "KG"
    academic_complexity: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Complexity score: 1=everyday common term, 3=standard domain concept, 5=highly obscure academic jargon.",
    )
    concreteness_score: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Rule-based concreteness score: 1=highly abstract, 3=mixed, 5=highly concrete and answerable.",
    )
    commonness_score: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Lexical commonness score: 1=rare/uncommon jargon, 3=domain-typical, 5=highly common terms.",
    )
    relation_hints: List[RelationHintModel] = Field(default_factory=list)
    relation_target: str = ""
    relation_selection_source: str = ""
    relation_direction: Literal["out", "in", "undirected", "unknown"] = "unknown"
    relation_provenance: str = ""

    @field_validator("keyword")
    @classmethod
    def _validate_keyword(cls, value):
        if not str(value or "").strip():
            raise ValueError("anchor keyword must be non-empty")
        return str(value).strip()

    @field_validator("priority")
    @classmethod
    def _validate_priority(cls, value):
        try:
            v = float(value)
        except Exception:
            return 5.0
        return max(0.0, v)

    @field_validator("academic_complexity")
    @classmethod
    def _validate_academic_complexity(cls, value):
        try:
            v = int(value)
        except Exception:
            return 3
        return max(1, min(5, v))

    @field_validator("concreteness_score")
    @classmethod
    def _validate_concreteness_score(cls, value):
        try:
            v = int(value)
        except Exception:
            return 3
        return max(1, min(5, v))

    @field_validator("commonness_score")
    @classmethod
    def _validate_commonness_score(cls, value):
        try:
            v = int(value)
        except Exception:
            return 3
        return max(1, min(5, v))


class RawTripletModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    head: str
    relation: str
    tail: str

    @field_validator("head", "relation", "tail")
    @classmethod
    def _validate_text_fields(cls, value):
        if value is None:
            return ""
        return str(value).strip()
