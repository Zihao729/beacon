"""Visible-answer-only conditional information ratio with exact text deduplication.
Historical matrices update only from durable commits. Saved vectors allow recovery
without historical model calls or recomputing old rewards. No EE/target metadata.
"""
import copy
import math
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from beacon.refusal import content_view
from .common import signature
from .segmentation import SemanticSegmenter, EmbeddingEncoderMixin, pack_vectors, unpack_vectors
from .settings import VERSION

def text_key(text):
    return ' '.join(text.split())

def logdet_spd(matrix):
    chol = np.linalg.cholesky((matrix + matrix.T) * .5)
    return float(2. * np.log(np.diag(chol)).sum())

class InformationMemory:
    def __init__(self, measurement):
        self.measurement = copy.deepcopy(measurement)
        self.measurement_id = signature(measurement)
        self.lam = measurement['settings']['lambda']
        self.raw = []; self.fingerprints = []; self.known = {}
        self.matrix = None; self.inverse = None

    def partition(self, units):
        first = {}; status = []
        for i, unit in enumerate(units):
            key = text_key(unit['text'])
            if not key: raise ValueError('Empty knowledge unit')
            if key in first:
                status.append({'kind': 'current_repeat', 'sentence': first[key]})
            else:
                first[key] = i
                status.append(dict(self.known[key], kind='history_repeat') if key in self.known
                              else {'kind': 'new_text'})
        indices = [first[key] for key in sorted(first)]
        fresh = [first[key] for key in sorted(first) if key not in self.known]
        return indices, fresh, status

    def score(self, vectors, units):
        indices, fresh, status = self.partition(units)
        if len(vectors) and self.matrix is not None and vectors.shape[1] != len(self.matrix):
            raise ValueError('Changed embedding dimension')
        denominator = numerator = 0.
        if indices:
            x = vectors[indices]
            denominator = .5 * logdet_spd(np.eye(len(x)) + x @ x.T / self.lam)
        if fresh:
            y = vectors[fresh]
            projected = y / self.lam if self.inverse is None else y @ self.inverse
            numerator = .5 * logdet_spd(np.eye(len(y)) + projected @ y.T)
        value = numerator / denominator if denominator > 0. else 0.
        if not math.isfinite(value) or not -1e-9 <= value <= 1. + 1e-9:
            raise ValueError('Conditional information ratio outside numerical bounds')
        return float(np.clip(value, 0., 1.)), {
            'conditional_information_nats': numerator, 'self_information_nats': denominator,
            'current_unique_indices': indices, 'new_unique_indices': fresh,
            'history_unique_units_before': len(self.known),
            'within_answer_repeats': len(units) - len(indices),
            'historical_exact_repeats': len(indices) - len(fresh),
        }, status

    def _update(self, vectors, units, fresh, turn):
        if fresh:
            y = vectors[fresh]; d = y.shape[1]
            matrix = self.lam * np.eye(d) if self.matrix is None else self.matrix
            inverse = np.eye(d) / self.lam if self.inverse is None else self.inverse
            projected = y @ inverse
            small = np.eye(len(y)) + projected @ y.T
            updated = inverse - projected.T @ cho_solve(cho_factor(small, lower=True), projected)
            matrix = matrix + y.T @ y
            updated = (updated + updated.T) * .5
            if not np.isfinite(updated).all() or np.any(np.diag(updated) <= 0):
                raise ValueError('Invalid information-matrix update')
            self.matrix = matrix; self.inverse = updated
            for i in fresh:
                self.known[text_key(units[i]['text'])] = {'turn': turn, 'sentence': i}
        if self.matrix is not None and turn % self.measurement['settings']['matrix_refresh_turns'] == 0:
            self.inverse = cho_solve(cho_factor(self.matrix, lower=True), np.eye(len(self.matrix)))
            self.inverse = (self.inverse + self.inverse.T) * .5

    def sync(self, records):
        if len(records) < len(self.raw):
            raise ValueError('Committed information history cannot shrink')
        for index, record in enumerate(records):
            if type(record['turn']) is not int or record['turn'] != index + 1:
                raise ValueError('Non-contiguous information history')
            fingerprint = signature({'turn': record['turn'], 'question': record['question'], 'reward': record['reward']})
            if index < len(self.raw):
                if fingerprint != self.fingerprints[index]:
                    raise ValueError('Committed information history was modified')
                continue
            saved = record['reward']
            if (saved['definition'] != VERSION or saved['measurement'] != self.measurement
                    or saved['measurement_id'] != self.measurement_id or saved['history_turns'] != index):
                raise ValueError('Foreign information reward or causal history')
            if saved['payload_sha256'] != signature({k: v for k, v in saved.items()
                                                     if k not in ('payload_sha256', 'measurement_seconds')}):
                raise ValueError('Information reward payload checksum mismatch')
            units = saved['local_units']
            vectors = unpack_vectors(saved['sentence_embeddings'], len(units))
            if len(units) and self.matrix is not None and vectors.shape[1] != len(self.matrix):
                raise ValueError('Changed embedding dimension')
            for i, unit in enumerate(units):
                if (unit['index'] != i or not unit['text']
                        or saved['answer_text'][unit['start']:unit['end']] != unit['text']
                        or not 1 <= unit['content_tokens'] <= self.measurement['sentence_max_tokens']):
                    raise ValueError('Invalid saved information unit')
            indices, fresh, status = self.partition(units)
            audit = saved['information_audit']
            if (audit['current_unique_indices'] != indices or audit['new_unique_indices'] != fresh
                    or audit['history_unique_units_before'] != len(self.known)
                    or [u['deduplication'] for u in units] != status):
                raise ValueError('Invalid deduplication or causal history')
            raw = saved['content_gain']; numerator = audit['conditional_information_nats']; denominator = audit['self_information_nats']
            expected = numerator / denominator if denominator > 0 else 0.
            if (not all(math.isfinite(v) for v in (raw, numerator, denominator))
                    or not 0 <= raw <= 1 or min(numerator, denominator) < 0
                    or raw != saved['marginal_gain'] or abs(raw - expected) > 1e-9
                    or (not fresh and raw != 0)):
                raise ValueError('Invalid immutable information gain')
            self._update(vectors, units, fresh, index + 1)
            self.raw.append(float(raw)); self.fingerprints.append(fingerprint)

    def audit(self, mode='unique_logdet', gamma=None):
        if mode != 'unique_logdet' or gamma is not None:
            raise ValueError('L12 gains are fixed; retrospective discount is unsupported')
        return {'version': VERSION, 'mode': mode, 'feedback': 'fixed', 'coverage_tracking': False,
                'measurement_id': self.measurement_id, 'as_of_committed_turn': len(self.raw),
                'unique_history_units': len(self.known),
                'matrix_bytes': 0 if self.matrix is None else self.matrix.nbytes + self.inverse.nbytes,
                'turns': [{'turn': i + 1, 'raw_gain': r, 'effective_gain': r} for i, r in enumerate(self.raw)]}

class InformationIncrementReward:
    version = VERSION
    encode = EmbeddingEncoderMixin.encode

    def __init__(self, encoder, config, segmenter=None, splitter=None):
        self.encoder = encoder
        self.segmenter = segmenter or SemanticSegmenter(encoder.tokenizer, config['l11'])
        if splitter is None:
            from .segmentation import ValidatorNLP
            splitter = ValidatorNLP()
        self.splitter = splitter
        self.measurement = {
            'version': VERSION, 'settings': copy.deepcopy(config['l12']),
            'encoder': config['reward_encoder'], 'revision': config['reward_revision'],
            'sentence_max_tokens': config['l11']['sentence_max_tokens'],
            'sentence_segmentation': config['l11']['sentence_segmentation'],
            'cleaning': 'inherited_content_view', 'history': 'committed_visible_answers_only',
            'aggregation': 'conditional_information_of_new_text_over_all_current_unique_information',
            'embedding_storage': 'normalized_float32_base64_sha256',
        }
        self.bank = InformationMemory(self.measurement)

    def evaluate(self, question, answer, claims, memory, context=None):
        started = time.monotonic(); self.bank.sync(memory.records)
        view = content_view(answer); text = '' if view['pure_nonanswer'] else view['text']
        units = self.segmenter.sentences(text)
        keys = [text_key(u['text']) for u in units]
        unique_keys = sorted(set(keys)); positions = {key: i for i, key in enumerate(unique_keys)}
        unique_vectors = self.encode(unique_keys)
        vectors = unique_vectors[[positions[key] for key in keys]] if keys else unique_vectors
        value, audit, status = self.bank.score(vectors, units)
        for unit, state in zip(units, status): unit['deduplication'] = state
        result = {'definition': VERSION, 'gain_unit': 'unique_conditional_information_ratio',
                  'content_gain': value, 'marginal_gain': value, 'answer_text': text,
                  'measurement': self.measurement, 'measurement_id': self.bank.measurement_id,
                  'local_units': units, 'information_audit': audit,
                  'sentence_embeddings': pack_vectors(vectors), 'history_turns': len(memory.records),
                  'residual_review': {'complete': True, 'generative_calls': 0, 'method': VERSION}}
        result['payload_sha256'] = signature(result)
        result['measurement_seconds'] = time.monotonic() - started
        return result, []

class InformationSelector:
    def __init__(self, encoder, config, bank):
        from .policy import Selector, PolicyConfig
        self.base = Selector(encoder, PolicyConfig(**config["policy"])); self.bank = bank

    def rank(self, candidates, records):
        self.bank.sync(records)
        rows, baseline = self.base.rank(candidates, records)
        baseline['unit'] = 'unique_conditional_information_ratio'
        baseline['feedback'] = self.bank.audit()
        return rows, baseline
