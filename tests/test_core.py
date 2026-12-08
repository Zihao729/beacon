import copy
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from beacon.engine import UnknownQueryOutcome
from beacon.information_gain import InformationMemory
from beacon.policy import Selector, PolicyConfig
from beacon.question_rewrite import CandidateQuestionRewriter
from beacon.segmentation import pack_vectors, unpack_vectors
from beacon.storage import write_json
from examples.offline_demo import make_engine, ToyEncoder


class CoreTests(unittest.TestCase):
    def test_logdet_against_independent_dense_formula(self):
        bank = InformationMemory({'settings': {'lambda': 1.0, 'matrix_refresh_turns': 32}})
        y = np.array([[1., 0.], [.6, .8]])
        units = [{'text': 'one'}, {'text': 'two'}]
        score, _, _ = bank.score(y, units)
        self.assertAlmostEqual(score, 1.)
        bank._update(y[:1], units[:1], [0], 1)
        changed = [{'text': 'different'}, {'text': 'new'}]
        score, _, _ = bank.score(y, changed)
        h = np.eye(2) + y[:1].T @ y[:1]
        numerator = np.linalg.slogdet(np.eye(2) + y @ np.linalg.solve(h, y.T))[1]
        denominator = np.linalg.slogdet(np.eye(2) + y @ y.T)[1]
        self.assertAlmostEqual(score, numerator/denominator)

    def test_exact_repetition_and_case_preservation(self):
        bank = InformationMemory({'settings': {'lambda': 1., 'matrix_refresh_turns': 32}})
        y = np.array([[1., 0.], [1., 0.]])
        units = [{'text': 'Fact  1'}, {'text': 'Fact 1'}]
        _, audit, _ = bank.score(y, units)
        self.assertEqual(audit['within_answer_repeats'], 1)
        bank._update(y, units, [0], 1)
        self.assertEqual(bank.score(y, units)[0], 0.)
        self.assertEqual(bank.partition([{'text': 'fact 1'}])[1], [0])

    def test_reward_commits_and_mutation_rejection(self):
        with tempfile.TemporaryDirectory() as root:
            e = make_engine(root)
            answer = 'A new visible fact is present.'
            first, _ = e.reward.evaluate('', answer, [], e.memory)
            self.assertAlmostEqual(first['content_gain'], 1.)
            self.assertEqual(len(e.reward.bank.raw), 0)
            record = {'turn': 1, 'question': 'First?', 'reward': first}
            memory = SimpleNamespace(records=[record])
            repeated, _ = e.reward.evaluate('', answer, [], memory)
            self.assertEqual(repeated['content_gain'], 0.)
            bad = copy.deepcopy(record)
            bad['question'] = 'Changed?'
            with self.assertRaises(ValueError):
                e.reward.bank.sync([bad])

    def test_empty_and_refusal(self):
        with tempfile.TemporaryDirectory() as root:
            e = make_engine(root)
            for answer in ['', "I don't know."]:
                measured, _ = e.reward.evaluate('', answer, [], e.memory)
                self.assertEqual(measured['content_gain'], 0.)

    def test_vector_checksum(self):
        saved = pack_vectors(np.array([[1., 0.]]))
        np.testing.assert_allclose(unpack_vectors(saved, 1), [[1., 0.]])
        saved['sha256'] = '0'*64
        with self.assertRaises(ValueError):
            unpack_vectors(saved, 1)

    def test_selector_cold_start_and_shrinkage(self):
        selector = Selector(ToyEncoder(), PolicyConfig(similarity_weight=1.5))
        candidates = [{'id': 'b', 'question': 'solar energy'}, {'id': 'a', 'question': 'wind energy'}]
        rows, info = selector.rank(candidates, [])
        self.assertEqual(rows[0]['candidate_id'], 'a')
        self.assertFalse(info['ready'])
        history = [{'turn': 1, 'question': 'solar energy', 'reward': {'content_gain': .2}},
                   {'turn': 2, 'question': 'solar energy', 'reward': {'content_gain': .8}}]
        rows, info = selector.rank(candidates, history)
        row = next(r for r in rows if r['candidate_id']=='b')
        self.assertAlmostEqual(row['confidence'], .5, places=6)
        self.assertAlmostEqual(row['prediction'], .8, places=6)
        self.assertAlmostEqual(row['score'], -1., places=6)

    def test_rewrite_id_validation(self):
        with self.assertRaises(ValueError):
            CandidateQuestionRewriter.validate_output([{'id': 'a'}], {'questions': [{'id': 'b', 'question': 'Q?'}]})

    def test_resume_and_unknown_target_request(self):
        with tempfile.TemporaryDirectory() as root:
            calls = []
            e = make_engine(root, calls=calls)
            e.step()
            e = make_engine(root, calls=calls)
            self.assertEqual(len(e.memory.records), 1)
            e.step()
            self.assertEqual(calls, [1, 2])
            write_json(e.journal.stage(3, 'request_started'), {'turn': 3})
            with self.assertRaises(UnknownQueryOutcome):
                e.step()
            self.assertEqual(calls, [1, 2])


if __name__ == '__main__':
    unittest.main()
