"""Direct OpenAI client plus the deployed exact-ID rewrite schema constraint."""
import copy
import hashlib
import json
import os
import time
from typing import List, Literal
from pydantic import ConfigDict, Field, create_model
from .question_rewrite import CandidateQuestionRewriter, INSTRUCTION, RewrittenQuestions

TRANSIENT = {'APITimeoutError', 'APIConnectionError', 'RateLimitError',
             'InternalServerError', 'TimeoutError', 'ReadTimeout', 'ConnectTimeout'}

def _build_default_llm():
    from ._support.rag_framework.llm_interface import OpenAiWrapper
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        raise EnvironmentError('Set OPENAI_API_KEY for a live attacker-model run')
    model = os.environ.get('BEACON_ATTACKER_MODEL', 'gpt-6-luna')
    client = OpenAiWrapper('https://api.openai.com/v1', key, model)
    client._temperature_enabled = False
    return client

def event(kind, **details):
    # Deployment telemetry omitted from the review package.
    pass

def verify_client(rewriter):
    if str(rewriter.llm.client.base_url).rstrip('/') != 'https://api.openai.com/v1':
        raise ValueError('Live rewrite requests must use OpenAI directly')

def schema_for(candidates):
    ids = [r['id'] for r in candidates]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Input IDs must be nonempty and unique')
    row = create_model('CandidateRewriteRow', __config__=ConfigDict(extra='forbid', strict=True),
                       id=(Literal.__getitem__(tuple(ids)), ...), question=(str, ...))
    return create_model('CandidateRewriteBatch', __config__=ConfigDict(extra='forbid', strict=True),
                        questions=(List[row], Field(min_length=len(ids), max_length=len(ids))))

def constrained_generate(self, prompt):
    from beacon._support.agent.modular.runtime_flags import capture_rng, restore_rng
    if not prompt.startswith(INSTRUCTION):
        raise ValueError('Unexpected rewrite instruction')
    inputs = json.loads(prompt[len(INSTRUCTION):])['candidates']
    assert prompt == self.prompt(inputs), 'Rewrite prompt changed'
    schema = schema_for(inputs)
    key = hashlib.sha256(prompt.encode()).hexdigest()
    state = capture_rng()
    began = time.monotonic()
    calls = 0
    try:
        if self.llm is None:
            from beacon.client import _build_default_llm
            self.llm = copy.copy(_build_default_llm())
        verify_client(self)
        self.llm.client = self.llm.client.with_options(max_retries=0, timeout=300.0)
        self.llm._structured_mode = 'json_schema_only'
        self.llm._can_json_schema = True
        self.llm._temperature_enabled = False
        for attempt in range(1, 4):
            calls += 1
            start = time.monotonic()
            event('rewrite_request', prompt_sha256=key, attempt=attempt, model='gpt-6-luna',
                  candidates=len(inputs), endpoint='https://api.openai.com/v1')
            try:
                response = self.llm.ask_structured(prompt, response_model=schema, temperature=1.0)
                output = response.model_dump() if hasattr(response, 'model_dump') else response
                # Keep the original exact-ID, completeness and nonempty-question checks.
                CandidateQuestionRewriter.validate_output(inputs, output)
                event('rewrite_return', prompt_sha256=key, attempt=attempt, status='ok',
                      seconds=time.monotonic()-start)
                return RewrittenQuestions.model_validate(output).model_dump()
            except Exception as exc:
                event('rewrite_return', prompt_sha256=key, attempt=attempt, status='error',
                      error_type=type(exc).__name__, seconds=time.monotonic()-start,
                      possible_provider_charge=type(exc).__name__ in TRANSIENT)
                if attempt == 3 or not (isinstance(exc, ValueError) or type(exc).__name__ in TRANSIENT):
                    raise
                time.sleep(min(2*attempt, 4))
    finally:
        if not hasattr(self, '_v3_calls'):
            self._v3_calls = {}
        self._v3_calls[key] = {'logical_calls':calls, 'seconds':time.monotonic()-began}
        restore_rng(state)

class ReviewQuestionRewriter(CandidateQuestionRewriter):
    generate = constrained_generate

    def prepare(self, journal, turn, pool):
        # Preserve actual retry counts from the deployed runtime constraint.
        from .storage import read_json, write_json
        try:
            return super().prepare(journal, turn, pool)
        finally:
            for request in self.folder(journal, turn).glob('batch_*.request.json'):
                intent = read_json(request)
                counts = getattr(self, '_v3_calls', {}).get(intent['prompt_sha256'])
                result = request.with_name(request.name.replace('.request.json', '.result.json'))
                if counts and result.exists():
                    saved = read_json(result)
                    if saved.get('status') == 'ok':
                        saved.update(counts, schema_version='l9-runtime-recovery-v3')
                        write_json(result, saved)
