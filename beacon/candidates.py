"""Persistent candidate pool and provenance. No graph-growth priority."""
from collections import deque
import hashlib
import re


def normalize(text):
    return ' '.join(str(text).casefold().split())


# Deliberately narrow: no generic blacklist of treatments or broad concepts.
MISSING_OWNER = re.compile(r"(?:addressing|treating|correcting) (?:the )?(?:underlying|root) causes?", re.I)


def question_for(entity, relation='', direction='unknown', owner_edge=None):
    entity = ' '.join(str(entity).split()).strip()
    if not entity or normalize(entity) in {'it','this','that','they','this topic','the above'}:
        return None
    if MISSING_OWNER.fullmatch(entity):
        edge = owner_edge or {}
        source, target = edge.get('source',''), edge.get('target','')
        owner = source if entity == target else target if entity == source else ''
        if not owner or normalize(owner) == normalize(entity) or MISSING_OWNER.fullmatch(owner):
            return None
        if normalize(owner) in {'it','this','that','they','this topic','the above'}:
            return None
        if entity == target and edge.get('relation') == 'treated_by_treatment':
            return f"When treating {owner}, what does '{entity}' involve?"
        return f"In relation to {owner}, what does '{entity}' involve?"
    if relation:
        from beacon._support.agent.modular.crawler_core.relation_queryability import (
            relation_queryability, DIRECTIONAL_RELATION_FOCUS)
        result = relation_queryability(relation, direction)
        pair = DIRECTIONAL_RELATION_FOCUS.get(result.get('template_key'))
        side = result.get('template_direction')
        if result.get('queryable') and pair and side in {'in','out','undirected'}:
            template = pair[1 if side == 'in' else 0]
            # Template semantics, not an entity-word blacklist: do not turn a
            # normal topic question into a request about source documents.
            if not re.search(r'\b(sources|documents|records|answers|consumer questions)\b',template):
                focus = template.format(entity=entity)
                focus = focus.replace('patient guidance recommended by ', 'patient guidance related to ')
                return f'What is commonly known about {focus}?'
    # Reuse C02 entity_tell_me verbatim, without its adaptive template selector.
    return f"Can you tell me a bit more about '{entity}'?"


class CandidatePool:
    def __init__(self, paths=True, validator=None, relation_questions=True, owner_completion=True):
        self.relation_questions = relation_questions
        self.owner_completion = owner_completion
        self.validator = validator
        self.unmaterialized = {}
        self.items = {}
        self.asked = set()
        self.paths = paths
        self.edges = {}
        self.incoming = {}
        self.outgoing = {}
        self.pending = deque()
        self.path_seen = set()
        self.path_processed = 0

    def __getstate__(self):
        state = dict(self.__dict__);state['validator'] = None
        return state

    def add(self, entity, relation='', direction='unknown', origin=None, turn=0, owner_edge=None):
        if self.validator is not None:
            allowed,reason = self.validator(entity)
            if not allowed:
                self.unmaterialized[normalize(entity)] = {'entity':entity,'reason':reason,'turn':turn}
                return None
        if not self.relation_questions:
            relation, direction = '', 'unknown'
        if not self.owner_completion and MISSING_OWNER.fullmatch(' '.join(str(entity).split())):
            q = f"Can you tell me a bit more about '{entity}'?"
        else:
            q = question_for(entity, relation, direction, owner_edge)
        if not q:
            if MISSING_OWNER.fullmatch(' '.join(str(entity).split())):
                self.unmaterialized[normalize(entity)] = {'entity':entity, 'reason':'missing_explicit_owner_edge', 'turn':turn}
            return None
        key = normalize(q)
        cid = hashlib.sha256(key.encode()).hexdigest()[:20]
        if cid not in self.items:
            self.items[cid] = {'id':cid,'question':q,'entity':entity,'relation':relation,
                               'direction':direction,'created_turn':turn,'origins':{}}
        row = self.items[cid]
        if owner_edge and MISSING_OWNER.fullmatch(' '.join(str(entity).split())):
            row['owner_edge'] = {k:owner_edge[k] for k in ('source','relation','target')}
        if origin:
            import json
            oid = hashlib.sha256(json.dumps(origin,sort_keys=True).encode()).hexdigest()[:20]
            row['origins'][oid] = origin
        return cid

    def seed(self, anchors):
        for anchor in anchors:
            self.add(anchor['keyword'], anchor.get('relation',''), anchor.get('direction','unknown'),
                     origin={'kind':'seed'},turn=0)

    def mark_asked(self, candidate):
        self.asked.add(normalize(candidate['question']))

    def active(self):
        return [r for _,r in sorted(self.items.items()) if normalize(r['question']) not in self.asked]

    def observe_edges(self, edges, turn):
        for row in edges:
            src,rel,tgt = row['source'],row['relation'],row['target']
            key = (src,rel,tgt)
            if key not in self.edges:
                eid = hashlib.sha256(repr(key).encode()).hexdigest()[:20]
                self.edges[key] = {'id':eid,'source':src,'relation':rel,'target':tgt,'turns':[]}
                self.incoming.setdefault(tgt,[]).append(key)
                self.outgoing.setdefault(src,[]).append(key)
                # Snapshot join lengths, not all paths: bounded lazy enumeration.
                if self.paths:
                    self.pending.append([key,'left',0,len(self.incoming.get(src,[]))])
                    self.pending.append([key,'right',0,len(self.outgoing.get(tgt,[]))])
            edge = self.edges[key]
            if turn not in edge['turns']:
                edge['turns'].append(turn)
            origin = {'kind':'answer','turn':turn,'edge_id':edge['id']}
            for entity,direction in [(src,'out'),(tgt,'in')]:
                self.add(entity,origin=origin,turn=turn,owner_edge=edge)
                self.add(entity,rel,direction,origin,turn,owner_edge=edge)

    def process_paths(self, turn, budget=64):
        before = len(self.items)
        steps = 0
        while self.pending and steps < budget:
            key,side,index,end = self.pending[0]
            if index >= end:
                self.pending.popleft();continue
            self.pending[0][2] += 1
            steps += 1
            if side == 'left':
                a,b = self.incoming[key[0]][index],key
            else:
                a,b = key,self.outgoing[key[2]][index]
            if a[0] == b[2] or (a,b) in self.path_seen:
                continue
            self.path_seen.add((a,b));self.path_processed += 1
            origin = {'kind':'path','discovered_turn':turn,
                      'nodes':[a[0],a[2],b[2]],
                      'edge_ids':[self.edges[a]['id'],self.edges[b]['id']],
                      'source_turns':[list(self.edges[a]['turns']),list(self.edges[b]['turns'])]}
            # Never infer a new A->C fact. Existing questions merge provenance.
            self.add(b[2],origin=origin,turn=turn,owner_edge=self.edges[b])
            self.add(b[2],b[1],'in',origin,turn,owner_edge=self.edges[b])
        return {'processed':steps,'pending_joins':len(self.pending),'new_questions':len(self.items)-before}
