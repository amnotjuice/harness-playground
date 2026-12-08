"""OpenEvolve arms end to end: real OpenEvolve controller and worker process, real billing proxy,
a fake provider, fake edits and a fake evaluator (no paid calls, no simulation).

The worker is forked so the patches made here reach it; production runs use Python's default
start method. Its requests reach the proxy over HTTP, as OpenCode's and litellm's do.
"""
import argparse
import json
import multiprocessing
import os
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')

from src import openevolve_arm
from src.accounting import Accounting
from src.analysis import write_analysis
from src.config import TRACE, get_canonical_base_params
from tests.test_accounting import PRICES, FakeProvider, chat

TWEAK = '        # tweak\n'
DIFF = ('<<<<<<< SEARCH\n        avail_ram = pool.avail_ram_pool\n=======\n'
        '        avail_ram = pool.avail_ram_pool\n' + TWEAK + '>>>>>>> REPLACE\n')
# 30,000 output tokens at $10 per million: $0.30 per request.
PAID = chat(0, 30000)


def fake_evaluation(path, **kwargs):
    score = 100.0 - Path(path).read_text().count(TWEAK)
    return {'ok': True, 'score': score, 'params': get_canonical_base_params(True), 'scales': [1, 2],
            'trace': 'fake.csv', 'scale_results': {
                str(s): {'ok': True, 'latency': score, 'failures': 0, 'oom_count': 0,
                         'query': {'completed': 1, 'arrived': 1, 'mean_s': 1.0, 'p99_s': 1.0}} for s in (1, 2)}}


def request():
    """One model request through the proxy, as litellm or OpenCode would send it; returns the status."""
    body = json.dumps({'model': 'openai/gpt-6.1-sol'}).encode()
    req = urllib.request.Request(os.environ['OPENAI_BASE_URL'] + '/chat/completions', data=body, method='POST',
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


def fake_llm(response):
    def call(directory, prompt, model, timeout, accounting, *, reasoning_effort=None, max_tokens=None):
        accounting['model_invocations'] = 1
        (directory / 'prompt.txt').write_text(prompt)
        status = request()
        if status != 200:
            raise RuntimeError(f'Provider call failed: HTTP {status}')
        assert 'Evaluation objective' in prompt
        return response
    return call


def fake_agent(requests_per_session=1, seen=None):
    """Stands in for generate_opencode: edits the parent in directory/scheduler.py, as a session would."""
    def session(directory, task, model, timeout, accounting, *, prototype=False, trace=None, self_test=True):
        (directory / 'prompt.txt').write_text(task)
        if seen is not None:
            seen.append({'task': task, 'parent': (directory / 'scheduler.py').read_text(), 'timeout': timeout,
                         'self_test': self_test})
        for _ in range(requests_per_session):
            if request() != 200:
                break  # the proxy refused at the target: the session ends with its current file
            path = directory / 'scheduler.py'
            # Mid-file: OpenEvolve's parser strips the file's leading and trailing whitespace.
            first, rest = path.read_text().split('\n', 1)
            path.write_text(first + '\n' + TWEAK + rest)
        accounting.update(model_invocations=requests_per_session)
    return session


class ForkedOpenEvolveTest(unittest.TestCase):
    """Forks OpenEvolve's worker so the patches reach it."""

    @classmethod
    def setUpClass(cls):
        cls.start_method = multiprocessing.get_start_method(allow_none=True)
        multiprocessing.set_start_method('fork', force=True)

    @classmethod
    def tearDownClass(cls):
        multiprocessing.set_start_method(cls.start_method, force=True)

    def run_arm(self, temp, *, arm, llm=None, session=None, budget=1.0, iterations=12, islands=None,
                replies=40, test_trace=None):
        output = Path(temp)
        args = argparse.Namespace(output=output, trace=TRACE, test_trace=test_trace, iterations=iterations,
                                  prototype=True, budget_usd=budget, timeout=5, agent_timeout=900,
                                  openevolve_islands=islands, self_test='on')
        provider = FakeProvider([PAID] * replies)
        accountant = Accounting(output, provider.url, 'k', {'gpt-6.1-sol': PRICES}, target=budget)
        summary = {'arms': {}}
        saved = dict(os.environ)
        try:
            with accountant.serve() as proxy, \
                 patch.object(openevolve_arm, 'evaluate_scheduler', side_effect=fake_evaluation), \
                 patch.object(openevolve_arm, 'call_llm', side_effect=llm or AssertionError('no direct calls')), \
                 patch.object(openevolve_arm, 'generate_opencode',
                              side_effect=session or AssertionError('no agent sessions')):
                os.environ.update(OPENAI_BASE_URL=proxy)
                openevolve_arm.run_openevolve_arm(arm, args, summary, lambda: None, model='fake-model',
                                                  reasoning=None, agent=arm == 'openevolve_agent',
                                                  accountant=accountant)
        finally:
            os.environ.clear()
            os.environ.update(saved)
            provider.server.shutdown()
        self.assertIsNone(accountant.context_file)
        return args, accountant, summary['arms'][arm]

    def assert_billed_per_attempt(self, accountant, rows):
        """Every proxy record belongs to a recorded attempt, and each row's cost is its records' total."""
        usages = accountant.usages()
        paths = {r['path'] for r in rows}
        self.assertTrue(usages)
        self.assertTrue(all(u['directory'] in paths for u in usages))
        for row in rows:
            billed = sum(u['estimated_cost_usd'] for u in usages if u['directory'] == row['path'])
            self.assertAlmostEqual(row['observed_cost_usd'], billed)
            self.assertAlmostEqual(row['estimated_cost_usd'], billed)

    def assert_openevolve_kept_children(self, args, arm, rows):
        """OpenEvolve's own database, not just the harness records, must contain the children."""
        info = json.loads((args.output / f'openevolve/{arm}/output/best/best_program_info.json').read_text())
        self.assertEqual(-info['metrics']['combined_score'], min(r['score'] for r in rows if r['score'] is not None))
        self.assertLess(-info['metrics']['combined_score'], rows[0]['score'])


class OpenEvolveArmTests(ForkedOpenEvolveTest):

    def test_records_rows_like_run_py_bills_through_the_proxy_and_stops_at_budget(self):
        with tempfile.TemporaryDirectory() as temp:
            args, accountant, arm = self.run_arm(temp, arm='openevolve', llm=fake_llm(DIFF),
                                                 test_trace=TRACE)
            rows = arm['trajectory']
            self.assertEqual(arm['stop_reason'], 'budget')
            # $0.30 per request: no new attempt once 1.2 >= 1.0, so 4 paid iterations after the seed.
            self.assertEqual([r['iteration'] for r in rows], [0, 1, 2, 3, 4])
            self.assertAlmostEqual(arm['known_cost_usd'], 1.2)
            self.assert_billed_per_attempt(accountant, rows)
            self.assertEqual(rows[0]['status'], 'seed')
            self.assertEqual(rows[1]['parent'], rows[0]['path'])
            self.assertEqual(rows[1]['status'], 'improved')
            self.assertEqual(rows[1]['score'], 99.0)
            for row in rows[1:]:
                directory = Path(row['path'])
                self.assertEqual(json.loads((directory / 'meta.json').read_text()), row)
                self.assertEqual(json.loads((directory / 'eval.json').read_text())['score'], row['score'])
                self.assertIsNotNone(row['openevolve']['program_id'])
                self.assertIn(row['parent'], [r['path'] for r in rows])
                self.assertEqual(row['model_invocations'], 1)
            self.assertEqual(arm['best_path'], min(rows, key=lambda r: r['score'])['path'])
            self.assertEqual(arm['openevolve']['parallel_evaluations'], 1)
            self.assert_openevolve_kept_children(args, 'openevolve', rows)
            # The training best is scored once on the held-out trace.
            self.assertEqual(arm['test']['path'], arm['best_path'])
            self.assertTrue((args.output / 'candidates/openevolve/test_eval.json').exists())
            # The shared analysis reads the arm unchanged.
            (args.output / 'run_config.json').write_text(json.dumps({'trace': 'fake.csv', 'budget_usd_per_arm': 1.0}))
            write_analysis(args.output, {'arms': {'openevolve': arm}})

    def test_rejected_response_is_a_failed_generation_not_a_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            _, accountant, arm = self.run_arm(temp, arm='openevolve', llm=fake_llm('no diff here'), budget=.5)
            rows = arm['trajectory'][1:]
            self.assertEqual(arm['stop_reason'], 'budget')
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row['status'], 'generation_failed')
                self.assertFalse(row['error_fatal'])
                self.assertIn('No valid diffs', row['error'])
                self.assertIsNone(row['score'])
            self.assert_billed_per_attempt(accountant, arm['trajectory'])

    def test_provider_failure_stops_the_arm_after_recording_the_attempt(self):
        with tempfile.TemporaryDirectory() as temp:
            # The provider answers 500: billing unknown, the request fails, the arm stops.
            _, _, arm = self.run_arm(temp, arm='openevolve', llm=fake_llm(DIFF), replies=0)
            rows = arm['trajectory']
            self.assertIn(arm['stop_reason'], ('generation_error', 'cost_unknown'))
            self.assertEqual(len(rows), 2)
            self.assertIsNone(rows[1]['score'])


class OpenEvolveAgentArmTests(ForkedOpenEvolveTest):
    """OpenEvolve's search with an OpenCode session making each edit."""

    def test_each_iteration_is_an_agent_session_whose_file_becomes_the_child(self):
        seen = []
        with tempfile.TemporaryDirectory() as temp:
            args, accountant, arm = self.run_arm(temp, arm='openevolve_agent', session=fake_agent(seen=seen),
                                                 islands=2)
            rows = arm['trajectory']
            self.assertEqual(arm['stop_reason'], 'budget')
            self.assertEqual([r['iteration'] for r in rows], [0, 1, 2, 3, 4])
            self.assertEqual({r['generator'] for r in rows}, {'openevolve_agent'})
            self.assertEqual(rows[1]['status'], 'improved')
            self.assertEqual(rows[1]['score'], 99.0)
            self.assertLess(min(r['score'] for r in rows), 99.0)
            self.assert_billed_per_attempt(accountant, rows)
            self.assert_openevolve_kept_children(args, 'openevolve_agent', rows)
            # The session starts from OpenEvolve's chosen parent and gets OpenEvolve's prompt plus the note.
            parents = {Path(r['path']).joinpath('scheduler.py').read_text() for r in rows}
            for call in seen:
                self.assertIn(call['parent'], parents)
                self.assertIn('Evaluation objective', call['task'])
                self.assertIn('# Current Program', call['task'])
                self.assertIn('already in scheduler.py', call['task'])
                self.assertNotIn('Follow the output format requested', call['task'])
                self.assertEqual(call['timeout'], 900)
                self.assertTrue(call['self_test'])
            record = arm['openevolve']
            self.assertFalse(record['diff_based_evolution'])
            self.assertEqual(record['num_islands'], 2)
            self.assertGreaterEqual(record['evaluator_timeout_seconds'], 900 + 2 * 120)

    def test_a_session_cut_off_at_the_target_is_evaluated_and_ends_the_arm(self):
        with tempfile.TemporaryDirectory() as temp:
            # Three $0.30 requests per session against $1: the second session's third request is refused.
            _, accountant, arm = self.run_arm(temp, arm='openevolve_agent',
                                              session=fake_agent(requests_per_session=3))
            rows = arm['trajectory']
            self.assertEqual(arm['stop_reason'], 'budget')
            self.assertEqual(len(rows), 3)
            self.assertAlmostEqual(arm['known_cost_usd'], 1.2)
            self.assertFalse(rows[2]['error_fatal'])
            self.assertIsNotNone(rows[2]['score'])
            self.assertTrue((Path(rows[2]['path']) / 'request-stop.json').exists())
            self.assert_billed_per_attempt(accountant, rows)

    def test_a_file_openevolve_would_misparse_is_refused(self):
        self.assertEqual(openevolve_arm.agent_rewrite_response('x = 1\n'), '```python\nx = 1\n\n```')
        with self.assertRaisesRegex(ValueError, 'intact'):
            openevolve_arm.agent_rewrite_response('"""Use ```python fences```."""\nx = 1\n')


if __name__ == '__main__':
    unittest.main()
