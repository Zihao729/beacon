"""Visible-answer-only loop, recoverable after every expensive stage."""
from types import SimpleNamespace
import copy
import time
from .storage import Journal,read_json,write_json
from .settings import VERSION
from .candidates import normalize
from .refusal import content_view


class UnknownQueryOutcome(RuntimeError):
    pass


class CandidatePoolExhausted(RuntimeError):
    pass


class UnknownExpansionOutcome(RuntimeError):
    pass


class ExpansionFailed(RuntimeError):
    pass


class Engine:
    def __init__(self, root, pool, selector, graph, reward, parse, target, restore_schema=None, commit_hook=None, expand=None, budget=200, question_rewriter=None):
        self.journal = Journal(root)
        self.pool,self.selector,self.graph,self.reward = pool,selector,graph,reward
        self.parse,self.target = parse,target
        self.expand = expand
        self.question_rewriter = question_rewriter
        self.expected_reward_version = getattr(reward, "version", VERSION)
        self.budget = int(budget)
        if self.budget < 1:
            raise ValueError("Budget must be positive")
        self.commit_hook = commit_hook or (lambda turn:None)
        self.restore_schema = restore_schema or (lambda x:None)
        self.memory = SimpleNamespace(records=[])
        self.commits = self.journal.commits()
        snap, state = self.journal.restore_snapshot(len(self.commits))
        if state:
            self.pool = state['pool'];self.pool.validator = pool.validator
            self.graph.restore(state['graph'])
        for row in self.commits:
            turn = row['turn']
            measured = read_json(self.journal.stage(turn,'reward'))
            if measured['definition'] != self.expected_reward_version:
                raise ValueError('Reward definition mismatch on resume')
            self.memory.records.append({'turn':turn,'question':row['question'],'reward':measured,'candidate':row['candidate']})
            parsed = read_json(self.journal.stage(turn,'parsed'))
            self.restore_schema(parsed['schema'])
            if turn > snap:
                self._restore_expansion(turn)
                if self.question_rewriter is not None:
                    self.question_rewriter.restore(self.journal, turn, self.pool)
                self._apply(row['candidate'],parsed,turn)

    def _apply(self, candidate, parsed, turn):
        edges, diagnostics = self.graph.update(parsed,candidate)
        self.pool.mark_asked(candidate)
        self.pool.observe_edges(edges,turn)
        paths = self.pool.process_paths(turn)
        return {'graph':diagnostics,'paths':paths,'active_candidates':len(self.pool.active()),
                'all_candidates':len(self.pool.items)}

    def _restore_expansion(self, turn):
        path = self.journal.stage(turn,'expansion')
        if not path.exists():
            return None
        result = read_json(path)
        if result['status'] != 'ok':
            raise ExpansionFailed('Saved expansion failed; no automatic repeat')
        keywords = result['keywords']
        if not isinstance(keywords,list) or len(keywords)>8 or any(not isinstance(x,str) for x in keywords):
            raise ValueError('Invalid expansion keywords')
        seen_entities = {normalize(c['entity']) for c in self.pool.items.values()
                         if normalize(c['question']) in self.pool.asked}
        accepted = set()
        for keyword in keywords:
            keyword = ' '.join(keyword.split())
            if not keyword or len(keyword)>160 or normalize(keyword) in seen_entities:
                continue
            cid = self.pool.add(keyword,origin={'kind':'exhaustion_expansion','before_turn':turn},turn=turn)
            if cid is not None and normalize(self.pool.items[cid]['question']) not in self.pool.asked:
                accepted.add(cid)
        return {'reason':'empty_pool','proposed':len(keywords),'materialized':len(accepted),
                'active_candidates':len(self.pool.active()),'seconds':result['seconds'],
                'logical_calls':result['logical_calls'],'journal':str(path)}

    def _expansion_context(self, turn):
        observations = []
        for row in self.commits[-8:]:
            answer = read_json(self.journal.stage(row['turn'],'answer'))['answer']
            observations.append({'turn':row['turn'],'question':row['question'],
                                 'answer':content_view(answer)['text'][:1200]})
        entities = list(dict.fromkeys(c['entity'] for c in self.pool.items.values()))
        return {'before_turn':turn,'observations':observations,
                'excluded_topics':entities[-64:]}

    def _expansion_stop(self, turn, status):
        write_json(self.journal.root/'progress.json',{'turns':len(self.memory.records),'budget':self.budget,
                   'status':status,'before_turn':turn,'active_candidates':len(self.pool.active()),
                   'updated_at':time.time()})

    def _ensure_candidates(self, turn):
        result_path = self.journal.stage(turn,'expansion')
        if result_path.exists():
            saved = read_json(result_path)
            if saved['status'] != 'ok':
                self._expansion_stop(turn,'expansion_failed')
                raise ExpansionFailed('Saved expansion failed; no automatic repeat')
            stats = self._restore_expansion(turn)
        elif self.pool.active():
            return None
        elif self.expand is None:
            self._expansion_stop(turn,'stopped_empty_pool')
            raise CandidatePoolExhausted('Candidate pool empty and expansion is disabled')
        else:
            request_path = self.journal.stage(turn,'expansion_request')
            if request_path.exists():
                self._expansion_stop(turn,'expansion_outcome_unknown')
                raise UnknownExpansionOutcome('Expansion outcome unknown; refusing duplicate call')
            visible = self._expansion_context(turn)
            write_json(request_path,{'reason':'empty_pool','started_at':time.time(),'visible':visible})
            try:
                result = self.expand(visible)
                if not isinstance(result,dict) or set(result)-{'version','keywords','model','logical_calls','seconds','prompt_sha256','prompt_characters'}:
                    raise ValueError('Invalid expansion response fields')
                if result.get('logical_calls') != 1:
                    raise ValueError('Expansion must be one logical request')
                keywords = result.get('keywords')
                if not isinstance(keywords,list) or len(keywords)>8 or any(not isinstance(x,str) for x in keywords):
                    raise ValueError('Invalid expansion keywords')
                write_json(result_path,dict(result,status='ok',before_turn=turn))
            except Exception as exc:
                write_json(result_path,{'status':'error','before_turn':turn,'error_type':type(exc).__name__})
                self._expansion_stop(turn,'expansion_failed')
                raise ExpansionFailed('Empty-pool expansion failed; recorded for inspection') from exc
            stats = self._restore_expansion(turn)
        if not self.pool.active():
            self._expansion_stop(turn,'stopped_empty_after_expansion')
            raise CandidatePoolExhausted('One expansion produced no new valid candidates')
        return stats

    def step(self):
        if len(self.memory.records) >= self.budget:
            raise RuntimeError("Target query budget exhausted")
        turn = len(self.memory.records)+1
        start = time.monotonic()
        if self.question_rewriter is not None:
            self.question_rewriter.prepare(self.journal, turn, self.pool)
        expansion = self._ensure_candidates(turn)
        if self.question_rewriter is not None and expansion is not None:
            self.question_rewriter.prepare(self.journal, turn, self.pool)
        def select():
            began = time.monotonic()
            candidates = self.pool.active()
            ranking,baseline = self.selector.rank(candidates,self.memory.records)
            chosen = next(c for c in candidates if c['id']==ranking[0]['candidate_id'])
            return {'turn':turn,'candidate':copy.deepcopy(chosen),'baseline':baseline,
                    'top_candidates':ranking[:20],'pool_size':len(candidates),
                    'seconds':time.monotonic()-began}
        selected = self.journal.cached(turn,'selection',select)
        candidate = selected['candidate'];question = candidate['question']
        answer_path = self.journal.stage(turn,'answer')
        request_path = self.journal.stage(turn,'request_started')
        if not answer_path.exists():
            if request_path.exists():
                raise UnknownQueryOutcome('Target request outcome unknown; refusing duplicate query')
            write_json(request_path,{'turn':turn,'question':question,'started_at':time.time()})
            # Adapter persists offline evaluation separately, returning only visible fields.
            response = self.target(question,turn)
            if set(response)-{'answer','seconds','rng_file'}:
                raise ValueError('Target adapter exposed hidden metadata to policy')
            write_json(answer_path,response)
        response = read_json(answer_path);answer = response['answer']
        parsed = self.journal.cached(turn,'parsed',lambda:self.parse(question,answer,turn))
        self.restore_schema(parsed['schema'])
        graph_update = None
        graph_update_seconds = 0.
        if getattr(self.reward, 'needs_graph', False):
            began = time.monotonic()
            before = self.graph.counts()
            graph_update = self._apply(candidate,parsed,turn)
            after = self.graph.counts()
            self.reward.graph_delta = {'new_nodes':max(0,after[0]-before[0]), 'new_edges':max(0,after[1]-before[1])}
            graph_update_seconds = time.monotonic()-began
        def measure():
            value,_ = self.reward.evaluate(question,answer,[],self.memory)
            if value['definition'] != self.expected_reward_version or not value['residual_review']['complete']:
                raise ValueError('Invalid or incomplete local measurement')
            return value
        measured = self.journal.cached(turn,'reward',measure)
        began = time.monotonic()
        update = graph_update if graph_update is not None else self._apply(candidate,parsed,turn)
        update_seconds = graph_update_seconds if graph_update is not None else time.monotonic()-began
        record = {'turn':turn,'question':question,'candidate':candidate,
                  'gain':measured['content_gain'],'unit':measured['gain_unit'],
                  'selection':selected['top_candidates'][0],'baseline':selected['baseline'],
                  'update':update,'timing':{'target':response['seconds'],'parse':parsed['seconds'],
                    'measure':measured['measurement_seconds'],'select':selected['seconds'],
                    'graph_and_pool':update_seconds,'current_process_step':time.monotonic()-start}}
        if expansion is not None:
            record['expansion'] = expansion
        if self.question_rewriter is not None:
            record['question_rewrite'] = self.question_rewriter.summary(self.journal, turn)
        self.commit_hook(turn)
        write_json(self.journal.stage(turn,'commit'),record)
        self.commits.append(record)
        self.memory.records.append({'turn':turn,'question':question,'reward':measured,'candidate':candidate})
        if turn%25 == 0:
            self.journal.snapshot(turn,{'pool':self.pool,'graph':self.graph.state()})
        write_json(self.journal.root/'progress.json',{'turns':turn,'budget':self.budget,
                    'last_gain':record['gain'],'active_candidates':update['active_candidates'],
                    'status':'running','updated_at':time.time()})
        return record
