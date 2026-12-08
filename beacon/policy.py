"""Candidate-level local reward feedback, with no clustering or generator calls."""
from dataclasses import dataclass, asdict
import math
import numpy as np


@dataclass(frozen=True)
class PolicyConfig:
    window: int = 20
    neighbors: int = 4
    shrinkage: float = 2.0
    delta_weight: float = 0.5
    similarity_weight: float = 1.0
    feedback: bool = True


class Selector:
    def __init__(self, encoder, config=None):
        self.encoder = encoder
        self.config = config or PolicyConfig()
        assert self.config.window > 0 and self.config.neighbors > 0
        assert self.config.shrinkage > 0
        self.maxima = {}

    def rank(self, candidates, records):
        if not candidates:
            raise ValueError('Candidate pool exhausted')
        questions = [r['question'] for r in records]
        gains = np.asarray([r['reward']['content_gain'] for r in records], dtype=float)
        if not np.isfinite(gains).all() or (gains < 0).any():
            raise ValueError('Invalid historical reward')
        vectors = self.encoder.encode([c['question'] for c in candidates])
        history = self.encoder.encode(questions)
        n = len(records)
        mean = float(gains.mean()) if n else 0.0
        std = float(gains.std()) if n else 0.0
        ready = bool(n >= 2 and std > float(np.finfo(float).eps) * max(1., abs(mean)))
        recent_start = max(0, n-self.config.window)
        recent = np.clip(vectors @ history[recent_start:].T, -1., 1.) if n else None
        rows = []
        for j, candidate in enumerate(candidates):
            q = candidate['question']
            # Cache only exact-text history prefixes; a selector is scoped to one run.
            old_n, max_sim = self.maxima.get(q, (0, -1.))
            if old_n > n:
                raise ValueError('History moved backwards')
            if n > old_n:
                max_sim = max(max_sim, float(np.clip(history[old_n:] @ vectors[j], -1., 1.).max()))
            self.maxima[q] = (n, max_sim)
            penalty = (1.+max_sim)/2. if n else 0.
            nearest = []
            if n:
                order = sorted(range(n-recent_start), key=lambda i: (-float(recent[j,i]), -i))
                for i in order[:self.config.neighbors]:
                    s = float(recent[j,i]); weight = max(0., s)**2
                    if weight > 0:
                        idx = recent_start+i
                        nearest.append({'turn': records[idx]['turn'], 'similarity': s,
                                        'weight': weight, 'gain': float(gains[idx])})
            mass = math.fsum(x['weight'] for x in nearest)
            local_mean, delta, confidence, prediction = mean, 0., 0., mean
            if mass:
                local_mean = math.fsum(x['weight']*x['gain'] for x in nearest)/mass
                confidence = mass/(mass+self.config.shrinkage)
                ordered = sorted(nearest, key=lambda x:x['turn'])
                if len(ordered) >= 2:
                    a,b = ordered[-2:]
                    delta = min(a['weight'],b['weight'])*(b['gain']-a['gain'])
                prediction = max(0., local_mean+self.config.delta_weight*delta)
            advantage = confidence*(prediction-mean)/std if ready and mass and self.config.feedback else 0.
            score = advantage-self.config.similarity_weight*penalty
            if not math.isfinite(score):
                raise ValueError('Nonfinite selection score')
            rows.append({'candidate_id':candidate['id'], 'question':q, 'score':score,
                         'advantage':advantage, 'penalty':penalty, 'max_similarity':max_sim if n else None,
                         'local_mean':local_mean, 'delta':delta, 'prediction':prediction,
                         'confidence':confidence, 'weight_mass':mass, 'neighbors':nearest})
        rows.sort(key=lambda r:(-r['score'],r['penalty'],r['candidate_id']))
        return rows, {'n':n,'mean':mean,'std':std,'ddof':0,'ready':ready,
                      'unit':'uncovered_clause_equivalents','config':asdict(self.config)}
