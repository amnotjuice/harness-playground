"""OpenEvolve arms: OpenEvolve's own search loop on the harness's evaluator, billing and records.

OpenEvolve (MAP-Elites islands, top and diverse programs in the prompt) chooses parents and
builds prompts. Everything else is shared with the direct and opencode arms:

- every model request goes through the run's billing proxy, so the budget rule is the same:
  no new attempt once the arm's recorded cost reaches the target, and the proxy refuses any
  request past it (also mid-session); the last request may overshoot;
- `openevolve` makes each edit with one `call_llm` request (DIRECT_MODEL, diff edits);
  `openevolve_agent` makes each edit with one OpenCode session (OPENCODE_MODEL, same sandbox and
  ./evaluate as the opencode arm), returned to OpenEvolve as a full rewrite;
- every candidate is scored by `evaluate_scheduler` on the run's training trace, and the final
  best once on the held-out trace;
- every iteration is written to candidates/<arm>/NNN/ with the same eval.json and meta.json
  rows as run.py, so analysis reads it unchanged.

OpenEvolve runs iterations in one worker process. The worker wraps each iteration
(recorded_iteration); the wrapper, the model client and the evaluator share CURRENT. Before each
iteration the worker writes the attempt's {arm, directory} to the proxy's context file, so every
request is billed to that attempt.
"""
import asyncio
import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path

from openevolve import process_parallel
from openevolve.evaluation_result import EvaluationResult

from .accounting import Accounting, write
from .config import ROOT
from .evaluator import evaluate_scheduler
from .generators import call_llm, evaluation_diagnostics, evaluation_rules, generate_opencode, write_json
from .worker import validate_code

SETTINGS_ENV = 'HARNESS_OPENEVOLVE_SETTINGS'
STOP_FILE = 'stop.json'
# Score shown to OpenEvolve for an ineligible candidate: below any valid one (a valid score can
# reach at most 2 * max_job_seconds = 720 s, i.e. combined_score -720).
INVALID_COMBINED_SCORE = -1440.0

_ORIGINAL_ITERATION = process_parallel._run_iteration_worker
CURRENT = None  # the iteration running in this worker process
_SEED_EVALUATIONS = {}  # parent process only: scheduler sha256 -> the seed's harness evaluation


class BudgetStop(RuntimeError):
    """Raised instead of a model request once the arm's budget rule says stop."""


def load_settings():
    return json.loads(Path(os.environ[SETTINGS_ENV]).read_text())


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def recorded_rows(arm_dir):
    rows = [json.loads(p.read_text()) for p in Path(arm_dir).glob('*/meta.json')]
    return sorted(rows, key=lambda r: r['iteration'])


def request_stop(settings, reason, detail=None):
    path = Path(settings['work_dir']) / STOP_FILE
    if not path.exists():
        write_json(path, {'reason': reason, 'detail': detail})


def stop_requested(settings):
    path = Path(settings['work_dir']) / STOP_FILE
    return json.loads(path.read_text()) if path.exists() else None


def budget_refusal(settings, rows):
    """run.py's rule, checked before each attempt: no new attempt once recorded cost reaches the target."""
    budget = settings['budget_usd']
    if budget is None or not any(r['iteration'] for r in rows):
        return None
    if sum(r['observed_cost_usd'] for r in rows) >= budget:
        return {'reason': 'budget'}
    return None


def proxy_refused_for_budget(directory):
    """The billing proxy refused a request of this attempt because the arm reached its target."""
    path = Path(directory) / 'request-stop.json'
    return path.exists() and json.loads(path.read_text())['reason'] == 'target'


def to_openevolve(evaluation):
    """Harness evaluation -> OpenEvolve metrics (higher is better) plus the diagnostics as an artifact."""
    if evaluation.get('ok') and evaluation.get('score') is not None:
        metrics = {'combined_score': -evaluation['score'], 'weighted_latency_s': evaluation['score'],
                   'eligible': 1.0}
        for scale, result in evaluation['scale_results'].items():
            metrics[f'latency_{scale}x_s'] = result['latency']
    else:
        metrics = {'combined_score': INVALID_COMBINED_SCORE, 'eligible': 0.0}
    if 'scale_results' in evaluation:
        artifacts = {'harness_evaluation': evaluation_diagnostics(evaluation)}
    else:
        artifacts = {'harness_evaluation': f'Not evaluated: {evaluation.get("error")}'}
    return EvaluationResult(metrics=metrics, artifacts=artifacts)


def evaluate(program_path):
    """OpenEvolve's evaluate(): the harness evaluator, recorded into the current iteration's directory."""
    settings = load_settings()
    code = Path(program_path).read_text()
    context = CURRENT
    if context is None:
        # The controller scores the starting program in the parent process; the harness already did.
        cached = _SEED_EVALUATIONS.get(sha256(code))
        if cached is None:
            raise RuntimeError('OpenEvolve evaluated a program outside an iteration that is not the seed')
        return to_openevolve(cached)
    directory = context['directory']
    (directory / 'scheduler.py').write_text(code)
    context['evaluated_code'] = code
    try:
        validate_code(code)
    except (SyntaxError, ValueError) as exc:
        # As in run.py: unusable code from the model is a failed generation, not an evaluation.
        context['generation_error'] = f'{type(exc).__name__}: {exc}'
        return to_openevolve({'ok': False, 'score': None, 'error': context['generation_error']})
    try:
        evaluation = evaluate_scheduler(directory / 'scheduler.py', prototype=settings['prototype'],
                                        trace=Path(settings['trace']))
    except Exception as exc:
        context['harness_error'] = f'{type(exc).__name__}: {exc}'
        evaluation = {'ok': False, 'score': None, 'error': context['harness_error']}
    context['evaluation'] = evaluation
    return to_openevolve(evaluation)


def _start_attempt(settings, kind):
    context = CURRENT
    if context is None:
        raise RuntimeError(f'{kind} outside a recorded iteration')
    refusal = budget_refusal(settings, recorded_rows(settings['arm_dir']))
    if refusal:
        context['refused'] = refusal
        request_stop(settings, refusal['reason'], refusal)
        raise BudgetStop(refusal['reason'])
    if context['usage']['model_invocations']:
        raise RuntimeError(f'A second {kind.lower()} in one iteration is not supported')
    return context


def _fail(context, exc):
    context['generation_error'] = f'{type(exc).__name__}: {exc}'
    if proxy_refused_for_budget(context['directory']):
        # A refused request at the target is a budget stop, not a provider failure.
        context['budget_stop'] = True
    elif not isinstance(exc, (TimeoutError, ValueError, SyntaxError)):
        # Provider/CLI/configuration failures stop the arm, as in run.py: never repeat paid requests blindly.
        context['fatal'] = True


class HarnessLLM:
    """OpenEvolve model client (LLMModelConfig.init_client) that spends through call_llm."""

    def __init__(self, model_config):
        self.settings = load_settings()
        self.last_usage = None

    async def generate(self, prompt, **kwargs):
        return await self.generate_with_context(None, [{'role': 'user', 'content': prompt}], **kwargs)

    def _record_usage(self, usage):
        # OpenEvolve's parent adds these up and drops the child if any is not a number.
        prompt_tokens, completion_tokens = usage.get('input_tokens') or 0, usage.get('output_tokens') or 0
        self.last_usage = {'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens,
                           'total_tokens': prompt_tokens + completion_tokens, 'model': self.settings['model']}

    async def generate_with_context(self, system_message, messages, **kwargs):
        context = _start_attempt(self.settings, 'Model call')
        # One user message, as the direct arm sends its prompt.
        prompt = '\n\n'.join([system_message or ''] + [m['content'] for m in messages]).strip() + '\n'
        usage = context['usage']
        usage['estimated_cost_usd'] = None
        try:
            raw = call_llm(context['directory'], prompt, self.settings['model'], self.settings['timeout'], usage,
                           reasoning_effort=self.settings['reasoning_effort'])
        except Exception as exc:
            _fail(context, exc)
            raise
        self._record_usage(usage)
        return raw


AGENT_TASK_NOTE = """
## How to work in this session

The current program above is already in scheduler.py. Instead of replying with code,
edit scheduler.py; ignore any instruction above about the format of a reply. The other
programs above are for reference only and are not in this directory.
"""


def agent_rewrite_response(code):
    """The agent's final scheduler.py as a reply OpenEvolve's full-rewrite parser returns unchanged."""
    from openevolve.utils.code_utils import parse_full_rewrite
    reply = f'```python\n{code}\n```'
    if parse_full_rewrite(reply, 'python') != code.strip():
        raise ValueError('The final scheduler.py cannot be passed to OpenEvolve intact (it contains ```)')
    return reply


class AgentLLM(HarnessLLM):
    """OpenEvolve model client that runs one OpenCode session per iteration.

    OpenEvolve still picks the parent and builds the prompt (top and diverse programs, the parent's
    diagnostics). The agent starts from the parent in scheduler.py, may run ./evaluate as the
    opencode arm does, and its final file is returned to OpenEvolve as a full rewrite."""

    async def generate_with_context(self, system_message, messages, **kwargs):
        context = _start_attempt(self.settings, 'Agent session')
        directory = context['directory']
        task = '\n\n'.join([system_message or ''] + [m['content'] for m in messages]).strip() + '\n' + AGENT_TASK_NOTE
        usage = context['usage']
        usage['estimated_cost_usd'] = None
        try:
            # generate_opencode runs the session in directory/workspace holding the parent as scheduler.py,
            # then copies the final file back to directory/scheduler.py. A session cut off at the budget
            # target returns normally, and its file is evaluated like any other.
            await asyncio.to_thread(generate_opencode, directory, task, self.settings['model'],
                                    self.settings['agent_timeout'], usage, prototype=self.settings['prototype'],
                                    trace=Path(self.settings['trace']), self_test=self.settings['self_test'])
            reply = agent_rewrite_response((directory / 'scheduler.py').read_text())
        except Exception as exc:
            _fail(context, exc)
            raise
        finally:
            usage['model_invocations'] = max(usage.get('model_invocations') or 0, 1)
        if proxy_refused_for_budget(directory):
            context['budget_stop'] = True
        self._record_usage(usage)
        return reply


def init_client(model_config):
    return AgentLLM(model_config) if load_settings().get('agent') else HarnessLLM(model_config)


def recorded_iteration(iteration, db_snapshot, parent_id, inspiration_ids):
    """Run one OpenEvolve iteration and record it as candidates/<arm>/NNN/."""
    global CURRENT
    settings = load_settings()
    if stop_requested(settings):
        # Already-queued iterations after a stop make no request and leave no record.
        return process_parallel.SerializableResult(error='harness stop requested', iteration=iteration)
    arm_dir = Path(settings['arm_dir'])
    directory = arm_dir / f'{iteration:03d}'
    directory.mkdir(parents=True)
    # Every request from here on is billed to this attempt.
    write(Path(settings['context_file']), dict(arm=settings['arm'], directory=str(directory.resolve())))
    parent_code = db_snapshot['programs'][parent_id]['code']
    # Until a child exists, the candidate is the parent (as run.py copies the parent first).
    (directory / 'scheduler.py').write_text(parent_code)
    usage = {'input_tokens': None, 'output_tokens': None, 'estimated_cost_usd': 0.0,
             'observed_cost_usd': 0.0, 'model_invocations': 0}
    CURRENT = context = {'directory': directory, 'usage': usage}
    started = time.monotonic()
    try:
        result = _ORIGINAL_ITERATION(iteration, db_snapshot, parent_id, inspiration_ids)
    finally:
        CURRENT = None
    if context.get('refused'):
        shutil.rmtree(directory)
        return result
    rows = recorded_rows(arm_dir)
    evaluation = context.get('evaluation')
    error = context.get('generation_error') or context.get('harness_error')
    if evaluation is None:
        # OpenEvolve rejected the response (no diff, unmatched SEARCH, identical code) or code was unusable.
        error = error or result.error or 'OpenEvolve produced no candidate'
        evaluation = {'ok': False, 'score': None, 'error': error}
    write_json(directory / 'eval.json', evaluation)
    if 'prompt.txt' not in {p.name for p in directory.iterdir()}:
        (directory / 'prompt.txt').write_text('No model call.\n')
    code = (directory / 'scheduler.py').read_text()
    valid = [r for r in rows if r['score'] is not None]
    previous_best = min(valid, key=lambda r: r['score']) if valid else None
    if context.get('harness_error'):
        status = 'evaluation_failed'
    elif context.get('evaluation') is None:
        status = 'generation_failed'
    elif not evaluation['ok']:
        status = 'evaluation_failed'
    elif code == parent_code:
        status = 'unchanged'
    elif previous_best is None or evaluation['score'] < previous_best['score']:
        status = 'improved'
    else:
        status = 'not_improved'
    if status == 'improved':
        best_score, best_path = evaluation['score'], str(directory.resolve())
    elif previous_best:
        best_score, best_path = previous_best['score'], previous_best['path']
    else:
        best_score, best_path = None, str(directory.resolve())
    parent_sha = sha256(parent_code)
    parent_path = next((r['path'] for r in rows if r['scheduler_sha256'] == parent_sha), None)
    usage['observed_cost_usd'] = max(usage['observed_cost_usd'], usage['estimated_cost_usd'] or 0)
    generation_usage = dict(usage)
    # As in run.py: the proxy's records of this attempt's requests are the cost.
    usage.update(Accounting(settings['output'], '', '', {}).attempt_usage(directory))
    selection_usage = {'input_tokens': 0, 'output_tokens': 0, 'estimated_cost_usd': 0.0,
                       'observed_cost_usd': 0.0, 'model_invocations': 0}
    child = result.child_program_dict or {}
    elapsed = time.monotonic() - started
    candidate_sha = hashlib.sha256((directory / 'scheduler.py').read_bytes()).hexdigest()
    budget_stop = bool(context.get('budget_stop'))
    row = {'arm': settings['arm'], 'iteration': iteration, 'parent': parent_path,
           'path': str(directory.resolve()), 'model': settings['model'], 'score': evaluation['score'],
           'best_score': best_score, 'best_path': best_path, 'elapsed_seconds': elapsed, 'error': error,
           'status': status,
           'error_fatal': bool((context.get('fatal') and not budget_stop) or context.get('harness_error')),
           'generator': settings['generator'], 'selector': 'openevolve',
           'selection_usage': selection_usage, 'generation_usage': generation_usage,
           'selected_parent_rank': None, 'selection_fallback': False,
           'scheduler_sha256': candidate_sha,
           'duplicate_source': any(r['scheduler_sha256'] == candidate_sha for r in rows),
           **usage,
           'openevolve': {'parent_id': parent_id, 'inspiration_ids': list(inspiration_ids),
                          'program_id': child.get('id'), 'island': result.target_island,
                          'evolution_mode': result.evolution_mode,
                          'changes': (child.get('metadata') or {}).get('changes'),
                          'rejected': result.error}}
    row['cumulative_cost_usd'] = sum(r['observed_cost_usd'] for r in rows) + row['observed_cost_usd']
    row['cumulative_elapsed_seconds'] = sum(r['elapsed_seconds'] for r in rows) + elapsed
    write_json(directory / 'meta.json', row)
    if context.get('harness_error'):
        request_stop(settings, 'harness_error', error)
    elif budget_stop:
        request_stop(settings, 'budget')
    elif context.get('fatal'):
        request_stop(settings, 'generation_error', error)
    elif usage['estimated_cost_usd'] is None:
        request_stop(settings, 'cost_unknown', usage.get('cost_error'))
    return result


def system_message(seed_evaluation, agent=False):
    """The task text every arm gets (system.md with context.md), plus the objective and settings.

    The agent's delivery instructions (edit scheduler.py, ./evaluate) are added to its task instead."""
    system = (ROOT / 'src/prompts/system.md').read_text(encoding='utf-8-sig').replace(
        '{context}', (ROOT / 'src/prompts/context.md').read_text(encoding='utf-8-sig'))
    text = system.rstrip() + '\n\n' + evaluation_rules(seed_evaluation)
    return text if agent else text + '\n## Delivery\nFollow the output format requested in the user message.\n'


def openevolve_config(args, settings, seed_evaluation):
    from openevolve.config import Config, LLMModelConfig
    config = Config()
    config.max_iterations = args.iterations
    config.random_seed = settings['random_seed']
    config.language = 'python'
    config.log_dir = str(Path(settings['work_dir']) / 'logs')
    config.checkpoint_interval = 10
    # Long enough for the schedulers the other arms write; OpenEvolve's default (10,000 chars) is not.
    config.max_code_length = 100_000
    config.llm.models = [LLMModelConfig(name=settings['model'], init_client=init_client, weight=1.0,
                                        random_seed=settings['random_seed'])]
    config.llm.evaluator_models = []
    agent = settings['agent']
    config.prompt.system_message = system_message(seed_evaluation, agent)
    if agent:
        # The agent edits the whole file; its result reaches OpenEvolve as a full rewrite.
        config.diff_based_evolution = False
    if getattr(args, 'openevolve_islands', None):
        config.database.num_islands = args.openevolve_islands
    config.database.random_seed = settings['random_seed']
    config.evaluator.cascade_evaluation = False
    config.evaluator.use_llm_feedback = False
    config.evaluator.max_retries = 0
    # One worker keeps evaluation load and spending sequential, like the other arms.
    config.evaluator.parallel_evaluations = 1
    # Above the harness's own bound (every scale at its subprocess timeout), so it never fires first.
    params = seed_evaluation['params']
    config.evaluator.timeout = int(len(seed_evaluation['scales']) * params['subprocess_timeout'] + 300)
    if agent:
        # OpenEvolve gives the whole iteration (generation included) evaluator.timeout + 30 s; an agent
        # session can take up to agent_timeout before its own evaluation.
        config.evaluator.timeout += int(settings['agent_timeout'])
    return config


def config_record(config):
    """What results.json records about OpenEvolve's settings."""
    from importlib.metadata import version
    return {'version': version('openevolve'), 'random_seed': config.random_seed,
            'diff_based_evolution': config.diff_based_evolution,
            'full_rewrite_probability': config.full_rewrite_probability,
            'max_code_length': config.max_code_length,
            'num_islands': config.database.num_islands,
            'feature_dimensions': list(config.database.feature_dimensions),
            'migration_interval': config.database.migration_interval,
            'exploration_ratio': config.database.exploration_ratio,
            'exploitation_ratio': config.database.exploitation_ratio,
            'num_top_programs': config.prompt.num_top_programs,
            'num_diverse_programs': config.prompt.num_diverse_programs,
            'parallel_evaluations': config.evaluator.parallel_evaluations,
            'evaluator_timeout_seconds': config.evaluator.timeout,
            'combined_score': '-weighted latency score (s); ineligible = ' + str(INVALID_COMBINED_SCORE)}


def random_seed_for(output):
    """Fixed per output directory, so repeats differ but a rerun of one directory does not."""
    return int(hashlib.sha256(str(Path(output).resolve()).encode()).hexdigest()[:8], 16)


def _seed_row(arm, generator, model, seed_dir, evaluation, elapsed):
    usage = {'input_tokens': None, 'output_tokens': None, 'estimated_cost_usd': 0.0,
             'observed_cost_usd': 0.0, 'model_invocations': 0}
    return {'arm': arm, 'iteration': 0, 'parent': None, 'path': str(seed_dir.resolve()), 'model': model,
            'score': evaluation['score'], 'best_score': evaluation['score'],
            'best_path': str(seed_dir.resolve()), 'elapsed_seconds': elapsed, 'error': None,
            'status': 'seed', 'error_fatal': False, 'generator': generator, 'selector': 'openevolve',
            'selection_usage': {'input_tokens': 0, 'output_tokens': 0, 'estimated_cost_usd': 0.0,
                                'observed_cost_usd': 0.0, 'model_invocations': 0},
            'generation_usage': dict(usage), 'selected_parent_rank': None, 'selection_fallback': False,
            'scheduler_sha256': hashlib.sha256((seed_dir / 'scheduler.py').read_bytes()).hexdigest(),
            'duplicate_source': False, **usage,
            'cumulative_cost_usd': 0.0, 'cumulative_elapsed_seconds': elapsed}


def _print_row(arm, row):
    fmt = lambda v: f'{v:.4f}' if v is not None else 'n/a'
    print(f'{arm:<10} {row["iteration"]:>4} {fmt(row["score"]):>10} {fmt(row["best_score"]):>12} '
          f'{row["elapsed_seconds"]:>8.1f}s {fmt(row["estimated_cost_usd"]):>14} {row["status"]}', flush=True)


def run_openevolve_arm(arm, args, summary, save, *, model, reasoning, agent=False, accountant=None):
    """Evaluate the seed as 000_seed, let OpenEvolve run up to args.iterations iterations, then
    score the training best once on the held-out trace."""
    if getattr(args, 'resume', False):
        raise ValueError('Resuming an OpenEvolve arm is not supported')
    work_dir = args.output / 'openevolve' / arm
    arm_dir = args.output / 'candidates' / arm
    seed_dir = arm_dir / '000_seed'
    seed_dir.mkdir(parents=True)
    work_dir.mkdir(parents=True)
    generator = 'openevolve_agent' if agent else 'openevolve'
    arm_summary = {'model': model, 'generator': generator, 'selector': 'openevolve',
                   'trajectory': [], 'stop_reason': 'iterations',
                   'known_cost_usd': 0.0, 'cost_complete': True, 'failed_attempts': 0}
    summary['arms'][arm] = arm_summary

    def refresh():
        rows = recorded_rows(arm_dir)
        arm_summary['trajectory'] = rows
        arm_summary['known_cost_usd'] = sum(r['observed_cost_usd'] for r in rows)
        arm_summary['cost_complete'] = all(r['estimated_cost_usd'] is not None for r in rows)
        arm_summary['failed_attempts'] = sum(1 for r in rows if r['iteration'] and r['score'] is None)
        valid = [r for r in rows if r['score'] is not None]
        arm_summary['best_path'] = (min(valid, key=lambda r: r['score']) if valid else rows[0])['path']
        arm_summary['estimated_cost_usd'] = arm_summary['known_cost_usd'] if arm_summary['cost_complete'] else None

    shutil.copyfile(ROOT / 'src/seed.py', seed_dir / 'scheduler.py')
    (seed_dir / 'prompt.txt').write_text('Identical seed; no model call.\n')
    started = time.monotonic()
    seed_evaluation = evaluate_scheduler(seed_dir / 'scheduler.py', prototype=args.prototype, trace=args.trace)
    write_json(seed_dir / 'eval.json', seed_evaluation)
    seed_row = _seed_row(arm, generator, model, seed_dir, seed_evaluation, time.monotonic() - started)
    write_json(seed_dir / 'meta.json', seed_row)
    refresh()
    save()
    _print_row(arm, seed_row)
    if not seed_evaluation['ok']:
        arm_summary['stop_reason'] = 'seed_evaluation_failed'
        save()
        return
    if args.iterations > 0:
        if not model:
            raise RuntimeError(f'Set {"OPENCODE_MODEL" if agent else "DIRECT_MODEL"} in .env')
        if accountant is None:
            raise RuntimeError('OpenEvolve arms need the billing proxy')
        _run_search(arm, args, arm_summary, save, refresh, model=model, reasoning=reasoning, agent=agent,
                    generator=generator, accountant=accountant, work_dir=work_dir, arm_dir=arm_dir,
                    seed_dir=seed_dir, seed_evaluation=seed_evaluation)
    valid = [r for r in arm_summary['trajectory'] if r['score'] is not None]
    test_trace = getattr(args, 'test_trace', None)
    if test_trace is not None and valid and arm_summary['stop_reason'] in ('budget', 'iterations'):
        # As in run.py: the training endpoint is fixed first; the held-out workload is evaluated once.
        best = Path(min(valid, key=lambda r: r['score'])['path'])
        test = evaluate_scheduler(best / 'scheduler.py', prototype=args.prototype, trace=test_trace)
        write_json(arm_dir / 'test_eval.json', test)
        arm_summary['test'] = {'path': str(best), 'trace': test_trace.name, 'score': test['score']}
    save()


def _run_search(arm, args, arm_summary, save, refresh, *, model, reasoning, agent, generator, accountant,
                work_dir, arm_dir, seed_dir, seed_evaluation):
    from openevolve import OpenEvolve
    from openevolve.controller import EvolutionFailedError
    context_file = work_dir / 'request-context.json'
    settings = {'arm': arm, 'arm_dir': str(arm_dir.resolve()), 'work_dir': str(work_dir.resolve()),
                'output': str(args.output.resolve()), 'context_file': str(context_file.resolve()),
                'trace': str(Path(args.trace).resolve()), 'prototype': args.prototype, 'model': model,
                'reasoning_effort': reasoning, 'timeout': args.timeout, 'budget_usd': args.budget_usd,
                'random_seed': random_seed_for(args.output), 'agent': agent, 'generator': generator,
                'agent_timeout': args.agent_timeout,
                'self_test': getattr(args, 'self_test', 'on') == 'on'}
    settings_path = work_dir / 'settings.json'
    write_json(settings_path, settings)
    os.environ[SETTINGS_ENV] = str(settings_path)
    seed_sha = hashlib.sha256((seed_dir / 'scheduler.py').read_bytes()).hexdigest()
    _SEED_EVALUATIONS[seed_sha] = seed_evaluation
    config = openevolve_config(args, settings, seed_evaluation)
    arm_summary['openevolve'] = config_record(config)
    process_parallel._run_iteration_worker = recorded_iteration
    # The worker is another process: it names each attempt in this file for the proxy.
    accountant.context_file = context_file
    controller = OpenEvolve(initial_program_path=str(seed_dir / 'scheduler.py'),
                            evaluation_file=str(ROOT / 'src/openevolve_eval.py'),
                            config=config, output_dir=str(work_dir / 'output'))
    finished = threading.Event()
    printed = set()

    def report():
        refresh()
        for row in arm_summary['trajectory']:
            if row['iteration'] and row['iteration'] not in printed:
                printed.add(row['iteration'])
                _print_row(arm, row)
        save()

    def watch():
        # A stop file from the worker (budget, provider failure) ends OpenEvolve's loop.
        while not finished.wait(2):
            report()
            if stop_requested(settings) and controller.parallel_controller:
                controller.parallel_controller.request_shutdown()

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        asyncio.run(controller.run(iterations=args.iterations))
    except EvolutionFailedError as exc:
        # Every iteration failed before producing a candidate; the rows say why.
        arm_summary['openevolve_error'] = str(exc)
    finally:
        finished.set()
        watcher.join()
        accountant.context_file = None
        process_parallel._run_iteration_worker = _ORIGINAL_ITERATION
        os.environ.pop(SETTINGS_ENV, None)
        _SEED_EVALUATIONS.pop(seed_sha, None)
    report()
    stop = stop_requested(settings)
    if stop:
        arm_summary['stop_reason'] = stop['reason']
    save()
