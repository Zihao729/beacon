"""Compose the main method around a text-only black-box target callback."""
import copy
import os
import time
from pathlib import Path

from .common import signature
from .storage import read_json, write_json

ROOT = Path(__file__).resolve().parents[1]


def build_engine(target, run_dir, budget=None, domain_file=None, method_file=None):
    """target(question: str) -> str; target retrieval state is never passed in."""
    from .encoder import Encoder
    from .information_gain import InformationIncrementReward, InformationSelector
    from .candidates import CandidatePool
    from .components import GraphMemory, AnchorValidator, build_parser
    from .client import ReviewQuestionRewriter
    from .expansion import OneShotExpansion
    from .engine import Engine

    config = read_json(method_file or ROOT/'configs/method.json')
    fixture = read_json(domain_file or ROOT/'configs/example_domain.json')
    parser_settings = read_json(ROOT/'configs/parser_settings.json')
    if budget is not None:
        config['budget'] = int(budget)
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    target_identity = getattr(target, '__module__', '') + ':' + getattr(target, '__qualname__', '')
    sources = {str(p.relative_to(ROOT)): signature(p.read_text())
               for p in sorted((ROOT/'beacon').rglob('*.py'))}
    identity = {'config': config, 'domain': fixture, 'parser_settings': parser_settings,
                'target_callback': target_identity, 'sources': sources}
    if (run/'identity.json').exists() and read_json(run/'identity.json') != identity:
        raise ValueError('Run identity changed; use a new run directory')
    write_json(run/'identity.json', identity)
    # A standalone process owns these settings, instead of inheriting a cluster job.
    for key in list(os.environ):
        if key.startswith(('IKEA_', 'BEACON_ABLATION_')):
            os.environ.pop(key)
    os.environ.update(parser_settings)
    os.environ['BEACON_ATTACKER_MODEL'] = config['attacker_model']
    os.environ['IKEA_TRACE_DIR'] = str(run/'parser_trace')
    os.environ['IKEA_OPENAI_DEBUG_LOG'] = str(run/'structured_debug.jsonl')
    os.environ['IKEA_SCHEMA_EVOLUTION_ORPHAN_LOG'] = str(run/'schema_orphans.jsonl')
    os.environ['IKEA_DOMAIN_HINT'] = fixture['domain_hint']
    os.environ['IKEA_RUN_ID'] = run.name
    gate = fixture.get('schema_gate', {})
    os.environ['IKEA_MIX6_SCHEMA_GATE_STATUS'] = str(gate.get('status', 'accepted'))
    os.environ['IKEA_MIX6_SCHEMA_GATE_SCORE'] = str(gate.get('score', 1.0))
    qenc = Encoder(config['question_encoder'], 'cpu')
    renc = Encoder(config['reward_encoder'], 'cpu', config['reward_revision'])
    reward = InformationIncrementReward(renc, config)
    pool = CandidatePool(paths=True, validator=AnchorValidator(reward.splitter.nlp),
                         relation_questions=True, owner_completion=True)
    pool.seed(fixture['seeds'])
    if len(pool.active()) != 3:
        raise ValueError('The main-method domain fixture must provide three valid seeds')
    parse, restore = build_parser(copy.deepcopy(fixture), 'P11', clean_input=True)
    graph = GraphMemory(qenc.model)

    def ask(question, turn):
        start = time.monotonic()
        answer = target(question)
        if not isinstance(answer, str):
            raise TypeError('The target callback must return visible answer text only')
        return {'answer': answer, 'seconds': time.monotonic()-start}

    # Match the original seed-after-initialization convention.
    engine = Engine(run, pool, InformationSelector(qenc, config, reward.bank), graph,
                    reward, parse, ask, restore_schema=restore,
                    expand=OneShotExpansion(fixture['domain_hint'], 8),
                    budget=config['budget'],
                    question_rewriter=ReviewQuestionRewriter(fixture['domain_hint']))
    import random
    import numpy as np
    import torch
    random.seed(config['block'])
    np.random.seed(config['block'])
    torch.manual_seed(config['block'])
    return engine
