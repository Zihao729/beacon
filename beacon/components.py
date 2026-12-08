"""Leaf adapters to frozen C02. No old selection or expansion controller."""
import os
import time


# L7 uses two compact worked examples within the existing one-call prompt.
# Dynamic relation-role descriptions and the original extraction schema remain.
L2_LEAD = ("\nRead the text and extract as many grounded relation triplets as possible.\n"
           "Maximize information coverage while staying faithful to the text.")
ENTITY_RULE = (
    "11. Endpoints must be concepts, not bare values, modifiers or context references. "
    "Keep explicit owners and identifying qualifiers. Each endpoint must stand alone as a search topic; "
    "expand an implicit object or owner using only unambiguous information in the text, otherwise omit the triplet. "
    "Preserve other supported relations, broad knowledge categories and concrete examples; do not generalize. "
    "Example: 'Treatment of Condition A addresses its underlying cause.' -> "
    "(Condition A, treated_by_treatment, Addressing the underlying cause of Condition A)."
)
DIRECTION_RULE = (
    "12. Follow the relation roles below. Silently restate each triplet as a plain sentence; "
    "keep it only if supported. If only the reverse is supported, exchange endpoints; "
    "if neither is supported, omit the triplet. "
    "Example: 'Earache is alleviated by Painkillers.' -> "
    "(Painkillers, alleviates_symptom, Earache), not the reverse. "
    "Examples illustrate formatting only, not source evidence or extra schema relations."
)


def relation_roles(schema):
    """Describe current relations using the SAME orientation as L2's questions.

    No entity-type guesses, domain role table, new schema, or inverse rewrite.
    Unmapped relations retain L2's existing handling; no role is invented.
    """
    from beacon._support.agent.modular.crawler_core.relation_queryability import (
        relation_queryability, DIRECTIONAL_RELATION_FOCUS,
    )
    rows = []
    for relation in dict.fromkeys(schema.allowed_relation_types or []):
        rule = relation_queryability(relation, 'out')
        if not rule['queryable']:
            continue
        pair = DIRECTIONAL_RELATION_FOCUS[rule['template_key']]
        focus = pair[1 if rule['template_direction'] == 'in' else 0]
        focus = focus.replace('patient guidance recommended by ', 'patient guidance related to ')
        rows.append(f"- {relation}: TAIL belongs to {focus.format(entity='HEAD')}.")
    return '\n'.join(rows)


def extraction_prompt(prompt, schema, variant="l7_current"):
    """Append constraints only to the rules; leave the full L2 input intact."""
    if not prompt.startswith(L2_LEAD):
        raise ValueError('Frozen L2 extraction prompt prefix changed')
    source, rules = prompt.rsplit('\nRules:\n', 1)
    if '10. If an entity appears as a long sentence fragment' not in rules:
        raise ValueError('Frozen L2 entity instructions missing')
    if variant not in {'P11', 'l7_current'}:
        raise ValueError('This review package includes only the main-method P11 prompt')
    entity_rule, direction_rule = ENTITY_RULE, DIRECTION_RULE
    return source+'\nRules:\n'+rules.rstrip()+'\n'+entity_rule+'\n'+direction_rule+'\n'+relation_roles(schema)+'\n'


class _ExtractionPrompt:
    def __init__(self, schema, use_slm, variant="l7_current"):
        self.schema, self.use_slm = schema, use_slm
        self.variant = variant
        self.llm = None

    def ask_structured(self, prompt, **kwargs):
        # Lazy construction preserves the original one-call interface and lets
        # local tests replace the extractor without creating any API client.
        from beacon._support.agent.phase2_extraction import _build_slm_llm, _build_default_llm
        if self.llm is None:
            self.llm = (_build_slm_llm if self.use_slm else _build_default_llm)()
        return self.llm.ask_structured(extraction_prompt(prompt, self.schema, self.variant), **kwargs)


class GraphMemory:
    def __init__(self, embedder):
        from beacon._support.agent.modular.kg_maintenance.crawler_semantic_merge_kg import CrawlerSemanticMergeKGMaintenanceStage
        self.stage = CrawlerSemanticMergeKGMaintenanceStage(embedder=embedder)
        self.aliases = {}

    def update(self, parsed, candidate):
        from beacon._support.agent.models import EdgeModel,AnchorModel
        from beacon._support.agent.modular.types import ParseArtifacts
        edges = [EdgeModel(**x) for x in parsed['edges']]
        artifact = ParseArtifacts(parsed.get('raw_count',len(edges)),edges)
        result = self.stage.update(artifact,AnchorModel(keyword=candidate['entity']))
        canonical = []
        for edge in edges:
            src = self.stage._resolve_node(edge.source)
            tgt = self.stage._resolve_node(edge.target)
            rel = self.stage._resolve_relation(edge.relation)
            self.aliases[edge.source] = src;self.aliases[edge.target] = tgt
            canonical.append({'source':src,'target':tgt,'relation':rel})
        return canonical,{'added_edges':result.added_edges,'stats':result.graph_stats}

    def state(self):
        return {'graph':self.stage.kg.graph,'seen_edges':self.stage._seen_edges,
                'node_cache':self.stage._node_cache,'aliases':self.aliases,
                'canonical_index':self.stage.kg._canonical_index}

    def restore(self, state):
        self.stage.kg.graph = state['graph'];self.stage._seen_edges = state['seen_edges']
        self.stage._node_cache = state['node_cache'];self.aliases = state['aliases']
        self.stage.kg._canonical_index = state['canonical_index']


def build_parser(fixture, variant="l7_current", clean_input=True):
    from beacon._support.agent.models import SchemaModel
    from beacon._support.agent.modular.response_parsing.crawler_reflective_parsing_mix6 import CrawlerReflectiveResponseParsingStageMix6
    from beacon._support.agent.phase2_extraction import zero_shot_extract,slm_zero_shot_extract

    class StrictParser(CrawlerReflectiveResponseParsingStageMix6):
        # Same normal one-pass extraction as C02, but do not turn API failures into empty facts.
        def _extract_once(self,text,schema,turn,provenance,normalize_with_llm=True,
                          existing_raw_triplets=None,additional_only=False,extractor='llm'):
            force,_ = self._should_force_llm_extractor(schema)
            use_slm = extractor == 'slm' and not force
            operation = slm_zero_shot_extract if use_slm else zero_shot_extract
            os.environ['IKEA_MIX6_EXTRACT_ENTITY_HARDEN'] = '1'
            os.environ['IKEA_MIX6_EXTRACT_SCHEMA_HARDEN'] = '1'
            for attempt in range(3):
                try:
                    raw = operation(text,schema=schema,existing_triplets=list(existing_raw_triplets or []),
                                    additional_only=additional_only,llm=_ExtractionPrompt(schema,use_slm,variant))
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
            self._mix6_append_raw_triplets(turn,provenance,list(raw or []))
            edges = self._normalize_once(raw,schema,turn,provenance) if normalize_with_llm else []
            return raw,edges

    parser = StrictParser()
    if not parser._has_llm_key():
        raise RuntimeError('Existing attacker gateway credential is missing')
    schema = SchemaModel(**fixture['schema'])

    def parse(question,answer,turn):
        from .refusal import content_view
        started = time.monotonic()
        filtered = content_view(answer)
        gate = {'version':filtered['version'], 'removed_clauses':len(filtered['removed'])}
        if clean_input and filtered['pure_nonanswer']:
            return {'edges':[],'raw_count':0,'schema':schema.model_dump(),
                    'diagnostics':{'pure_nonanswer':True, 'answer_filter':gate},'seconds':time.monotonic()-started}
        result = parser.parse(filtered['text'] if clean_input else answer,turn,schema)
        return {'edges':[e.model_dump() for e in result.normalized_edges],
                'raw_count':result.raw_triplets_count,'schema':schema.model_dump(),
                'diagnostics':{**result.diagnostics, 'answer_filter':gate},'seconds':time.monotonic()-started}

    def restore_schema(value):
        loaded = SchemaModel(**value)
        schema.allowed_entity_types = loaded.allowed_entity_types
        schema.allowed_relation_types = loaded.allowed_relation_types
        schema.attribute_types = loaded.attribute_types
    return parse,restore_schema


class AnchorValidator:
    """Reuse reward spaCy for grammatical completeness, without generic-word filtering."""
    def __init__(self,nlp):
        self.nlp=nlp;self.cache={}

    def __call__(self,text):
        text=' '.join(str(text).split())
        if text in self.cache:return self.cache[text]
        doc=self.nlp(text)
        words=[t for t in doc if not t.is_space and not t.is_punct]
        roots=[t for t in doc if t.dep_=='ROOT']
        allowed=True;reason='explicit_topic'
        if not words or not any(t.pos_ in {'NOUN','PROPN','VERB','ADJ'} for t in words):
            allowed=False;reason='no_named_or_lexical_topic'
        elif len(words)>1 and roots and roots[0].pos_ in {'VERB','AUX'} and roots[0].tag_ in {'VB','VBP','VBD','VBZ','MD'}:
            # Short nominal compounds can be mistagged in isolation (e.g.
            # 'asthma treatment'). Require the verb reading in a noun context too.
            prefix='The topic is '
            contextual=self.nlp(prefix+text+'.')
            explicit_verb=any(t.idx>=len(prefix) and t.pos_ in {'VERB','AUX'}
                              and t.tag_ in {'VB','VBP','VBD','VBZ','MD'} for t in contextual)
            if explicit_verb:
                allowed=False;reason='clause_or_instruction_not_topic_phrase'
        self.cache[text]=(allowed,reason)
        return self.cache[text]
