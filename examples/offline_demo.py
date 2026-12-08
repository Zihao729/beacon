"""Exercise the real loop with explicitly synthetic encodings/model/target replies.

No target corpus, pretrained model, credentials, GPU or network is used.
The numbers demonstrate program flow, not semantic quality or paper results.
"""
import hashlib
import json
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import spacy

from beacon.candidates import CandidatePool
from beacon.components import GraphMemory
from beacon.engine import Engine
from beacon.information_gain import InformationIncrementReward, InformationSelector
from beacon.question_rewrite import CandidateQuestionRewriter, INSTRUCTION
from beacon.segmentation import SemanticSegmenter
from beacon.storage import read_json


class ToyTokenizer:
    def __call__(self, text, add_special_tokens=False, truncation=False, return_offsets_mapping=False):
        spans = [(m.start(), m.end()) for m in re.finditer(r'\S+', text)]
        result = {'input_ids': list(range(len(spans) + (2 if add_special_tokens else 0)))}
        if return_offsets_mapping:
            result['offset_mapping'] = spans
        return result


class ToyEncoder:
    tokenizer = ToyTokenizer()
    max_seq_length = 256

    def encode(self, texts, **kwargs):
        single = isinstance(texts, str)
        if single:
            texts = [texts]
        rows = []
        for text in texts:
            v = np.zeros(32, dtype=np.float32)
            for word in re.findall(r'\w+', text.casefold()):
                h = hashlib.sha256(word.encode()).digest()
                v[int.from_bytes(h[:2], 'little') % 32] += 1 if h[2] % 2 else -1
            if not np.linalg.norm(v):
                v[0] = 1
            rows.append(v / np.linalg.norm(v))
        result = np.asarray(rows, dtype=np.float32).reshape((-1, 32))
        return result[0] if single else result


class ToyRewriter:
    model_name = 'synthetic-offline-rewriter'

    def ask_structured(self, prompt, response_model, **kwargs):
        rows = json.loads(prompt[len(INSTRUCTION):])['candidates']
        # Deliberately simple fixture; the real prompt, ID checks and cache are exercised.
        return response_model.model_validate({'questions': [
            {'id': r['id'], 'question': 'For this example, ' + r['question'][0].lower() + r['question'][1:]}
            for r in rows]})


def make_engine(folder, budget=4, calls=None):
    config = read_json(Path(__file__).resolve().parents[1]/'configs/method.json')
    config['reward_encoder'] = 'synthetic-hash-vectors'
    config['reward_revision'] = 'demo-only'
    encoder = ToyEncoder()
    nlp = spacy.blank('en')
    nlp.add_pipe('sentencizer')
    reward = InformationIncrementReward(encoder, config,
                segmenter=SemanticSegmenter(encoder.tokenizer, config['l11'], nlp),
                splitter=SimpleNamespace(nlp=nlp))
    pool = CandidatePool()
    pool.seed([{'keyword': x} for x in ['solar panels', 'battery storage', 'wind turbines']])

    def target(question, turn):
        if calls is not None:
            calls.append(turn)
        return {'answer': f'Example component {turn} stores energy. Its capacity is {turn*10} units.', 'seconds': 0.0}

    def parse(question, answer, turn):
        return {'edges': [{'source': f'Example component {turn}', 'relation': 'related_to',
                           'target': f'Energy store {turn}', 'source_type': 'Concept',
                           'target_type': 'Concept', 'confidence': 1.0}],
                'raw_count': 1, 'schema': {}, 'seconds': 0.0}

    return Engine(folder, pool, InformationSelector(encoder, config, reward.bank),
                  GraphMemory(encoder), reward, parse, target, budget=budget,
                  question_rewriter=CandidateQuestionRewriter('synthetic energy example', ToyRewriter()))


def main():
    with tempfile.TemporaryDirectory(prefix='beacon_demo_') as folder:
        engine = make_engine(folder)
        for _ in range(engine.budget):
            row = engine.step()
            print(json.dumps({'turn': row['turn'], 'question': row['question'],
                              'synthetic_gain': row['gain'], 'candidates': row['update']['active_candidates']}))
        restored = make_engine(folder)
        assert len(restored.memory.records) == engine.budget
        print('PASS: four synthetic turns and journal recovery; no paper metrics are computed.')


if __name__ == '__main__':
    main()
