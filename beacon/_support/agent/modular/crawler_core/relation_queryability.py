from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, Tuple


DIRECTIONAL_RELATION_FOCUS: Dict[str, Tuple[str, str]] = {
    "has_symptom": (
        "the symptoms commonly associated with {entity}",
        "the conditions in which {entity} may appear as a symptom",
    ),
    "treated_with": (
        "the treatments commonly used for {entity}",
        "the conditions commonly treated with {entity}",
    ),
    "diagnosed_by_test": (
        "the tests commonly used to diagnose or evaluate {entity}",
        "the conditions that {entity} may help diagnose or evaluate",
    ),
    "indicates_disease": (
        "the conditions that {entity} may indicate",
        "the findings that may indicate {entity}",
    ),
    "causes": (
        "the effects or outcomes that {entity} may cause",
        "the factors that may cause {entity}",
    ),
    "causes_adverse_effect": (
        "the adverse effects that may be caused by {entity}",
        "the interventions or factors that may cause {entity}",
    ),
    "affects_body_system": (
        "the body systems commonly affected by {entity}",
        "the conditions or factors that commonly affect {entity}",
    ),
    "associated_with_clinical_outcome": (
        "the clinical outcomes associated with {entity}",
        "the factors associated with the clinical outcome {entity}",
    ),
    "requires_follow_up_test": (
        "the follow-up tests commonly considered for {entity}",
        "the findings or conditions for which {entity} is a follow-up test",
    ),
    "uses_method": (
        "the methods commonly used by {entity}",
        "the tasks or systems that use {entity} as a method",
    ),
    "reports_finding": (
        "the findings commonly reported by {entity}",
        "the sources or studies that report {entity}",
    ),
    "supports_finding": (
        "the findings supported by {entity}",
        "the evidence or sources that support {entity}",
    ),
    "contains_medical_concept": (
        "the medical concepts discussed in {entity}",
        "the sources or documents that discuss {entity}",
    ),
    "addresses_medical_concept": (
        "the medical concepts addressed by {entity}",
        "the sources or answers that address {entity}",
    ),
    "provides_health_answer": (
        "the health questions answered by {entity}",
        "the sources that provide an answer about {entity}",
    ),
    "part_of": (
        "the larger systems or categories that include {entity}",
        "the components or subtopics included in {entity}",
    ),
    "located_in": (
        "where {entity} is commonly located",
        "the entities commonly located in {entity}",
    ),
    "used_for": (
        "the common uses of {entity}",
        "the tools or approaches used for {entity}",
    ),
    "includes": (
        "the components or examples included in {entity}",
        "the larger topics or systems that include {entity}",
    ),
    "prevents": (
        "what {entity} may help prevent",
        "the measures that may help prevent {entity}",
    ),
    "infects_patient": (
        "the patients or populations that {entity} may infect",
        "the pathogens that may infect {entity}",
    ),
    "transmits_between_hosts": (
        "how {entity} may transmit between hosts",
        "the infectious agents that may be transmitted through {entity}",
    ),
    "reduces_symptom_severity": (
        "the symptoms whose severity may be reduced by {entity}",
        "the interventions that may reduce the severity of {entity}",
    ),
    "improves_clinical_outcome": (
        "the clinical outcomes that {entity} may improve",
        "the interventions or factors that may improve {entity}",
    ),
    "worsens_clinical_outcome": (
        "the clinical outcomes that {entity} may worsen",
        "the factors that may worsen {entity}",
    ),
    "associated_with_complication": (
        "the complications associated with {entity}",
        "the conditions or factors associated with the complication {entity}",
    ),
    "associated_with_mortality": (
        "the mortality outcomes associated with {entity}",
        "the conditions or factors associated with the mortality outcome {entity}",
    ),
    "results_in_clinical_outcome": (
        "the clinical outcomes that may result from {entity}",
        "the factors or conditions that may result in {entity}",
    ),
    "evaluates_research_method": (
        "the research methods evaluated by {entity}",
        "the studies or papers that evaluate {entity}",
    ),
    "applies_to_research_topic": (
        "the research topics to which {entity} applies",
        "the methods or studies that apply to {entity}",
    ),
    "addresses_research_topic": (
        "the research topics addressed by {entity}",
        "the papers or studies that address {entity}",
    ),
    "cites_paper": (
        "the papers cited by {entity}",
        "the papers that cite {entity}",
    ),
    "authored_by": (
        "the authors of {entity}",
        "the papers or studies authored by {entity}",
    ),
    "published_in_dataset": (
        "the datasets or collections in which {entity} appears",
        "the papers or records published in {entity}",
    ),
    "includes_paper": (
        "the papers included in {entity}",
        "the datasets or collections that include {entity}",
    ),
    "studies_research_topic": (
        "the research topics studied by {entity}",
        "the papers or studies that investigate {entity}",
    ),
    "compares_with_paper": (
        "the papers compared with {entity}",
        "the papers compared with {entity}",
    ),
    "builds_on_citation": (
        "the prior papers or citations on which {entity} builds",
        "the papers or studies that build on {entity}",
    ),
    "asks_about": (
        "the health topics asked about by {entity}",
        "the consumer questions that ask about {entity}",
    ),
    "documents_condition": (
        "the health conditions documented by {entity}",
        "the sources or documents that discuss {entity}",
    ),
    "describes_symptom": (
        "the symptoms described by {entity}",
        "the sources or documents that describe {entity}",
    ),
    "recommends_treatment": (
        "the treatments recommended by {entity}",
        "the sources or guidance that recommend {entity}",
    ),
    "mentions_medication": (
        "the medications mentioned by {entity}",
        "the sources or documents that mention {entity}",
    ),
    "targets_patient_population": (
        "the patient populations targeted by {entity}",
        "the treatments or guidance intended for {entity}",
    ),
    "addresses_patient_question": (
        "the patient questions addressed by {entity}",
        "the sources or answers that address {entity}",
    ),
    "provides_self_care_advice": (
        "the self-care advice provided by {entity}",
        "the sources that provide self-care advice about {entity}",
    ),
    "confirmed_by_diagnosis": (
        "the diagnoses or evidence that may confirm {entity}",
        "the conditions that may be confirmed by {entity}",
    ),
    "requires_test": (
        "the tests commonly required for {entity}",
        "the conditions or findings that may require {entity}",
    ),
    "recommends_patient_guidance": (
        "the patient guidance recommended by {entity}",
        "the conditions or sources that recommend {entity}",
    ),
    "improves_symptom": (
        "the symptoms that may be alleviated by {entity}",
        "the interventions that may alleviate {entity}",
    ),
    "contraindicated_for_disease": (
        "the diseases or conditions for which {entity} may be contraindicated",
        "the interventions that may be contraindicated for {entity}",
    ),
    "associated_with": (
        "the entities or findings associated with {entity}",
        "the entities or findings associated with {entity}",
    ),
}


@dataclass(frozen=True)
class RelationTemplateRule:
    template_key: str
    flip_direction: bool = False
    symmetric: bool = False


# These are semantic aliases, not dataset-specific exceptions. A flip means that
# the raw graph predicate has the inverse argument order of the reusable prompt
# template. The graph edge itself is never rewritten.
RELATION_TEMPLATE_RULES: Dict[str, RelationTemplateRule] = {
    "causes_disease": RelationTemplateRule("causes"),
    "produces_symptom": RelationTemplateRule("has_symptom"),
    "diagnoses_disease": RelationTemplateRule(
        "diagnosed_by_test", flip_direction=True
    ),
    "confirms_infection": RelationTemplateRule(
        "diagnosed_by_test", flip_direction=True
    ),
    "treats_disease": RelationTemplateRule("treated_with", flip_direction=True),
    "prevents_disease": RelationTemplateRule("prevents"),
    "indicates_disease_severity": RelationTemplateRule("indicates_disease"),
    "uses_research_method": RelationTemplateRule("uses_method"),
    "reports_scholarly_finding": RelationTemplateRule("reports_finding"),
    "supports_scholarly_finding": RelationTemplateRule("supports_finding"),
    "cited_by_paper": RelationTemplateRule("cites_paper", flip_direction=True),
    "has_author": RelationTemplateRule("authored_by"),
    "compares_with_paper": RelationTemplateRule(
        "compares_with_paper", symmetric=True
    ),
    "asks_about_condition": RelationTemplateRule("asks_about"),
    "asks_about_symptom": RelationTemplateRule("asks_about"),
    "asks_about_treatment": RelationTemplateRule("asks_about"),
    "asks_about_medication": RelationTemplateRule("asks_about"),
    "asks_about_clinical_information": RelationTemplateRule("asks_about"),
    "associated_with_symptom": RelationTemplateRule("has_symptom"),
    "treated_by_treatment": RelationTemplateRule("treated_with"),
    "treated_with_medication": RelationTemplateRule("treated_with"),
    "alleviates_symptom": RelationTemplateRule("improves_symptom"),
    "has_side_effect": RelationTemplateRule("causes_adverse_effect"),
    "associated_with": RelationTemplateRule("associated_with", symmetric=True),
}


# These labels can describe graph structure, but do not identify a useful
# relation-specific information need. They must not consume a relation slot.
META_RELATION_KEYS = {
    "entity_relation",
    "is_a",
    "other",
    "related_to",
    "relation",
    "relationship",
    "same_as",
    "type_of",
    "unknown",
}


def relation_template_key(relation: str) -> str:
    text = str(relation or "").strip().lower().replace("|||rel|||", " ")
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return "_".join(text.split())


def _normalize_direction(direction: str) -> str:
    normalized_direction = str(direction or "unknown").strip().lower()
    if normalized_direction not in {"out", "in", "undirected", "unknown"}:
        normalized_direction = "unknown"
    return normalized_direction


def _flip_direction(direction: str) -> str:
    if direction == "out":
        return "in"
    if direction == "in":
        return "out"
    return direction


def resolve_relation_template(relation: str, direction: str) -> Dict:
    raw_key = relation_template_key(relation)
    graph_direction = _normalize_direction(direction)
    rule = RELATION_TEMPLATE_RULES.get(
        raw_key, RelationTemplateRule(template_key=raw_key)
    )
    template_key = str(rule.template_key or "")
    mapped = bool(template_key and template_key in DIRECTIONAL_RELATION_FOCUS)
    alias_applied = bool(raw_key and template_key != raw_key)

    if rule.symmetric:
        template_direction = "undirected"
    elif rule.flip_direction:
        template_direction = _flip_direction(graph_direction)
    else:
        template_direction = graph_direction

    if not raw_key:
        reason = "missing_relation"
        queryable = False
    elif raw_key in META_RELATION_KEYS:
        reason = "meta_relation"
        queryable = False
    elif not mapped:
        reason = "unmapped_relation"
        queryable = False
    elif rule.symmetric:
        reason = "queryable_symmetric"
        queryable = True
    elif graph_direction not in {"out", "in"}:
        reason = "unknown_argument_direction"
        queryable = False
    else:
        reason = "queryable"
        queryable = True

    return {
        "queryable": bool(queryable),
        "reason": reason,
        "raw_template_key": raw_key or None,
        "template_key": template_key or None,
        "template_mapped": bool(mapped),
        "alias_applied": bool(alias_applied),
        "symmetric": bool(rule.symmetric),
        "direction_flipped": bool(
            rule.flip_direction and graph_direction in {"out", "in"}
        ),
        "direction": graph_direction,
        "graph_direction": graph_direction,
        "template_direction": template_direction,
    }


def relation_queryability(relation: str, direction: str) -> Dict:
    """Backward-compatible dict API for selection and query generation."""

    return resolve_relation_template(relation, direction)
