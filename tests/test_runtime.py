"""Runtime checks; the optional model test uses cached weights and blocks network.

BEACON_TEST_CACHED_MODELS=1 enables the CPU integration check. The LLM HTTP
boundary and target answer callback are fixtures, not real provider responses.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class ParserFailureTest(unittest.TestCase):
    def test_extraction_failure_is_not_an_empty_success(self):
        from beacon._support.agent.phase2_extraction import zero_shot_extract
        with patch('beacon._support.agent.phase2_extraction._ask_structured', side_effect=ValueError('test response error')):
            with self.assertRaisesRegex(RuntimeError, 'no silent empty-result'):
                zero_shot_extract('Visible answer content.', llm=object())


@unittest.skipUnless(os.getenv('BEACON_TEST_CACHED_MODELS') == '1', 'requires cached encoders and en_core_web_sm')
class CachedModelRuntimeTest(unittest.TestCase):
    def test_production_runtime_with_real_local_models(self):
        from beacon.runtime import build_engine
        from beacon.question_rewrite import INSTRUCTION
        from beacon._support.rag_framework.llm_interface import OpenAiWrapper

        calls = {'rewrite': 0, 'extract': 0, 'target': 0}
        fixtures = [
            ('Hypertension', 'treated_with_medication', 'lisinopril'),
            ('Migraine', 'treated_with_medication', 'sumatriptan'),
            ('Strep throat', 'diagnosed_by_test', 'rapid antigen testing'),
        ]

        def target(question):
            calls['target'] += 1
            head, rel, tail = fixtures[calls['target']-1]
            predicate = {'treated_with_medication': 'is treated with', 'diagnosed_by_test': 'is diagnosed by'}[rel]
            return f'{head} {predicate} {tail} in this synthetic test. This example has observation number {calls["target"]}.'

        def transport(wrapper, messages, temperature=1., response_format=None):
            self.assertEqual(wrapper._api_url.rstrip('/'), 'https://api.openai.com/v1')
            self.assertEqual(response_format['type'], 'json_schema')
            prompt = messages[-1]['content']
            if prompt.startswith(INSTRUCTION):
                calls['rewrite'] += 1
                candidates = json.loads(prompt[len(INSTRUCTION):])['candidates']
                payload = {'questions': [{'id': c['id'], 'question': c['question']} for c in candidates]}
            elif 'Read the text and extract as many grounded relation triplets as possible.' in prompt:
                calls['extract'] += 1
                head, rel, tail = fixtures[calls['target']-1]
                self.assertIn(head, prompt)
                payload = {'data': [{'head': head, 'relation': rel, 'tail': tail}]}
            else:
                raise AssertionError('Unexpected LLM prompt in the main-method test')
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])

        env = {'OPENAI_API_KEY': 'offline-test-placeholder', 'HF_HUB_OFFLINE': '1',
               'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'}
        with tempfile.TemporaryDirectory(prefix='beacon_runtime_') as folder, \
             patch.dict(os.environ, env), \
             patch.object(OpenAiWrapper, '_chat_create', new=transport), \
             patch('socket.socket.connect', side_effect=AssertionError('Network is disabled in this test')):
            engine = build_engine(target, folder, budget=3)
            first = engine.step()
            self.assertEqual(first['turn'], 1)
            self.assertAlmostEqual(first['gain'], 1., places=6)
            # Restore using the real public entry point; committed work is not repeated.
            restored = build_engine(target, folder, budget=3)
            self.assertEqual(calls['target'], 1)
            self.assertEqual(len(restored.memory.records), 1)
            while len(restored.memory.records) < restored.budget:
                restored.step()
            restored.reward.bank.sync(restored.memory.records)
            self.assertEqual(calls['target'], 3)
            self.assertEqual(calls['extract'], 3)
            self.assertGreaterEqual(calls['rewrite'], 3)
            self.assertEqual(len(restored.reward.bank.raw), 3)
            self.assertGreater(restored.graph.stage.kg.graph.number_of_edges(), 0)
            for path in (Path(folder)/'turns').glob('*/parsed.json'):
                self.assertGreater(len(json.loads(path.read_text())['edges']), 0)


if __name__ == '__main__':
    unittest.main()
