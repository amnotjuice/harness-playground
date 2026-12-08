"""Two generators; the experiment driver owns all evaluation and selection."""
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from .config import ROOT, TRACE, default_agent_timeout
from .worker import validate_code


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def _number(value, suffix=''):
    return f'{value:.4f}{suffix}' if isinstance(value, (int, float)) else 'n/a'


def evaluation_diagnostics(evaluation):
    """One candidate's evaluation: eligibility, aggregate score and per-scale results."""
    params = evaluation['params']
    results = evaluation['scale_results']
    scales = evaluation['scales']
    number = _number
    rows = []
    for scale in scales:
        r = results[str(scale)]
        cpus = params['cpus_per_pool'] * scale
        ram = params['ram_gb_per_pool'] * scale
        rows.append(f'### {scale}x: {cpus} CPUs, {ram} GB RAM per pool')
        if not r.get('ok'):
            rows.append(f'Simulation FAILED: {r.get("error", "unknown error")}')
            continue
        rows.extend([
            f'Weighted latency: {number(r["latency"], " s")}',
            f'Failures: {r.get("failures", "n/a")}; OOMs: {r.get("oom_count", "n/a")}; '
            f'error counts: {r.get("failure_error_counts", {})}',
            f'Mean memory allocated: {number(r.get("mean_memory_allocated_percent"), "%")}; '
            f'consumed: {number(r.get("mean_memory_consumed_percent"), "%")}',
            f'Assignments: {r.get("assignments", "n/a")}; '
            f'containers completed: {r.get("containers_completed", "n/a")}; '
            f'suspensions: {r.get("suspensions", "n/a")}',
            '| Priority | Completed / arrived | Mean completed latency (s) | p99 completed latency (s) |',
            '| --- | ---: | ---: | ---: |',
        ])
        for priority in ('query', 'interactive', 'batch'):
            p = r.get(priority)
            if p:
                rows.append(f'| {priority} | {p["completed"]}/{p["arrived"]} | '
                            f'{number(p.get("mean_s"))} | {number(p.get("p99_s"))} |')
        rows.append('')
    diagnostics = '\n'.join(rows)
    return f'''Eligible: {evaluation['ok']}; aggregate score: {number(evaluation['score'], ' s')}.
Per-priority mean/p99 below cover completed pipelines only; they exclude the
unfinished penalty. n/a means unavailable, not zero.

{diagnostics}
'''


def evaluation_rules(evaluation):
    """The objective and simulation settings, which are the same for every candidate in a run."""
    params = evaluation['params']
    scales = evaluation['scales']
    penalty = 2 * params['max_job_seconds']
    settings = (
        f'Trace: {evaluation["trace"]}; the same workload is used at every scale.\n'
        f'Scales: {", ".join(str(s) + "x" for s in scales)}; CPU and RAM scale together.\n'
        f'Pools: {params["num_pools"]}; base CPU/RAM per pool: '
        f'{params["cpus_per_pool"]} CPUs / {params["ram_gb_per_pool"]} GB.\n'
        f'Simulation duration: {params["duration"]} s; ticks per second: {params["ticks_per_second"]}.\n'
        f'Max job duration: {params["max_job_seconds"]} s; '
        f'wall-clock timeout: {params["subprocess_timeout"]} s per scale.\n'
        f'Multiple operators per container: {params["multi_operator_containers"]}.'
    )
    return f'''## Evaluation objective

Lower is better. For every arrived pipeline, latency is its actual end-to-end
latency if completed, or {penalty:g} seconds if unfinished/failed
(2 * max_job_seconds, with max_job_seconds={params['max_job_seconds']:g}).

For each scale:
weighted_latency = sum(priority_weight * pipeline_latency) / sum(priority_weight)
The sums cover all arrived pipelines. Weights: query=10, interactive=5, batch=1.

The candidate score is the geometric mean of weighted_latency across ALL
configured scales, with each scale weighted equally. Implementation:
exp(mean(log(max(weighted_latency, 1e-12)))).
Every scale must finish simulation without a structural error or timeout and
return a finite, nonnegative latency. Otherwise the candidate is ineligible
(score=null); failed scales are never dropped from the aggregate.

Unfinished pipelines incur the penalty above. Recoverable OOM events do not
independently invalidate a candidate. Completion, memory utilization, failure
counts, and p99 are diagnostic information, not additional score terms.

## Evaluation settings

{settings}
'''


def get_iteration_feedback_prompt(scheduler_code, evaluation):
    return f'''## Improvement request

Improve the supplied selected valid parent scheduler. Use its code and
feedback to choose changes; both incremental improvements and redesigns are allowed.

{evaluation_rules(evaluation)}
## Parent scheduler

```python
{scheduler_code.rstrip()}
```

## Parent evaluation

{evaluation_diagnostics(evaluation)}'''


def build_prompt(code, evaluation):
    system = (ROOT / 'src/prompts/system.md').read_text(encoding='utf-8-sig').replace(
        '{context}', (ROOT / 'src/prompts/context.md').read_text(encoding='utf-8-sig'))
    return system.rstrip() + '\n\n' + get_iteration_feedback_prompt(code, evaluation)


def render_direct_prompt(prompt, *, output='full'):
    if output == 'full':
        return prompt + '\n## Delivery\nReturn ONLY the complete Python scheduler code. No Markdown fences or prose outside the code.\n'
    # Patch delivery (archived 2026-11-16 Direct patch study): edit the parent instead of rewriting it.
    return prompt + ('\n## Delivery\nReturn ONLY an apply_patch block updating the supplied parent as scheduler.py. '
                     'Begin with *** Begin Patch, then *** Update File: scheduler.py; '
                     'use @@ hunks with unchanged lines prefixed by a space, removed lines by -, '
                     'and added lines by +; finish with *** End Patch. '
                     'Context must match the supplied parent exactly. You may make any changes, '
                     'including replacing the whole file. No Markdown fences or prose outside the patch.\n')


def render_opencode_prompt(prompt, *, prototype=False, timeout=None, self_test=True):
    if timeout is None:
        timeout = default_agent_timeout(prototype)
    if not self_test:
        # Same Delivery minus the self-test instructions; the time limit stays stated.
        return prompt + f'''\n## Delivery
Edit scheduler.py within this session's {timeout:g}-second limit.
This session has no evaluator: the scheduler cannot be executed here.
Leave the final policy in scheduler.py for independent evaluation.
'''
    return prompt + f'''\n## Delivery
Edit scheduler.py. You may test and revise it within this session's
{timeout:g}-second limit by running:

```sh
./evaluate
```

This uses the evaluation settings above and saves each tested version and result.
Leave the final policy in scheduler.py for independent evaluation.
'''


def write_evaluation_launcher(work, *, prototype=False, trace=TRACE):
    """Resolve this machine's paths at setup; expose only ./evaluate to the agent."""
    work = work.resolve()
    command = [sys.executable, '-m', 'src.evaluator',
               '--scheduler', str(work / 'scheduler.py'),
               # Inside the workspace: OpenCode ends a session when it is refused a read outside it.
               '--output-dir', str(work / 'internal_evals'), '--trace', str(trace.resolve())]
    if prototype:
        command.append('--prototype')
    launcher = work / 'evaluate'
    launcher.write_text('#!/bin/sh\ncd ' + shlex.quote(str(ROOT)) + ' || exit 1\nexec ' + shlex.join(command) + '\n')
    launcher.chmod(0o700)
    return launcher


def call_llm(directory, prompt, model, timeout, accounting, *, reasoning_effort=None, max_tokens=None):
    """One paid call; save the exact prompt, response and usage before parsing."""
    import litellm
    # Official standard short-context rates checked 2026-10-08. Older LiteLLM
    # catalogs lack this new model. Long-context/other-tier pricing stays unknown.
    if model == 'openai/gpt-6.1-sol':
        try:
            prices = json.loads((ROOT / 'src/opencode.json').read_text())['provider']['openai']['models']['gpt-6.1-sol']['cost']
            if any(not math.isfinite(prices[key]) or prices[key] < 0
                   for key in ('input', 'output', 'cache_read', 'cache_write')):
                raise ValueError('Prices must be finite and nonnegative')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f'Invalid model pricing in opencode.json: {exc}') from exc
        # OpenCode uses dollars per million tokens; LiteLLM uses dollars per token.
        litellm.register_model({'gpt-6.1-sol': {
            'litellm_provider': 'openai', 'mode': 'chat',
            'input_cost_per_token': prices['input'] / 1e6,
            'output_cost_per_token': prices['output'] / 1e6,
            'cache_read_input_token_cost': prices['cache_read'] / 1e6,
            'cache_creation_input_token_cost': prices['cache_write'] / 1e6}})
    (directory / 'prompt.txt').write_text(prompt)
    kwargs = {'model': model, 'messages': [{'role': 'user', 'content': prompt}],
              'num_retries': 0, 'timeout': timeout}
    if reasoning_effort:
        kwargs['reasoning_effort'] = reasoning_effort
    if not reasoning_effort or reasoning_effort == 'none':
        kwargs['temperature'] = 1.0
    if max_tokens is not None:
        kwargs['max_completion_tokens'] = max_tokens
    accounting['model_invocations'] = 1  # attempted; provider failure can leave usage unknown
    try:
        response = litellm.completion(**kwargs)
    except litellm.Timeout as exc:
        raise TimeoutError('Model call timed out') from exc
    except Exception as exc:
        raise RuntimeError(f'Provider call failed ({type(exc).__name__}): {exc}') from exc
    write_json(directory / 'response.json', response.model_dump(mode='json'))
    raw = response.choices[0].message.content or ''
    (directory / 'response.txt').write_text(raw)
    usage = response.usage
    accounting.update(input_tokens=getattr(usage, 'prompt_tokens', None),
                      output_tokens=getattr(usage, 'completion_tokens', None))
    if model == 'openai/gpt-6.1-sol' and (
        (accounting['input_tokens'] or 0) > 272000
        or getattr(response, 'service_tier', None) not in (None, 'default', 'standard')
    ):
        accounting['cost_error'] = 'Pricing outside verified standard short-context rates'
        return raw
    try:
        cost = litellm.completion_cost(completion_response=response)
        if cost is None or not math.isfinite(cost) or cost < 0:
            raise ValueError(f'Invalid cost estimate: {cost!r}')
    except Exception as exc:
        raise RuntimeError(f'Cost estimation failed ({type(exc).__name__}): {exc}') from exc
    accounting.update(estimated_cost_usd=cost, observed_cost_usd=cost)
    return raw


def generate_direct(directory, prompt, model, timeout, accounting, *, output='full'):
    parent = (directory / 'scheduler.py').read_text() if output == 'patch' else None
    raw = call_llm(directory, render_direct_prompt(prompt, output=output), model, timeout, accounting,
                   reasoning_effort=os.getenv('DIRECT_REASONING_EFFORT'))
    if output == 'patch':
        from .patching import apply_scheduler_patch
        match = re.search(r'```(?:diff|patch)?\s*\n(.*?)```', raw, re.DOTALL)
        patch_text = match.group(1).strip() if match else raw.strip()
        (directory / 'patch.txt').write_text(patch_text + '\n')
        # A patch that does not apply is an invalid candidate (ValueError), like unparsable code.
        code = apply_scheduler_patch(parent, patch_text).rstrip('\n')
    else:
        match = re.search(r'```(?:python)?\s*\n(.*?)```', raw, re.DOTALL)
        code = match.group(1).strip() if match else raw.strip()
    (directory / 'scheduler.py').write_text(code + '\n')
    validate_code(code)


# OpenCode receives only these variables, as in the archived experiment drivers. Without
# HOME it cannot load user-level instructions such as ~/.claude/CLAUDE.md.
OPENCODE_ENV_KEYS = ('PATH', 'LANG', 'LC_ALL', 'SHELL', 'OPENAI_API_KEY', 'OPENAI_BASE_URL')


def opencode_environment(state=ROOT / '.tools/state'):
    env = {key: os.environ[key] for key in OPENCODE_ENV_KEYS if key in os.environ}
    for kind in ('DATA', 'CONFIG', 'CACHE', 'STATE'):
        env[f'XDG_{kind}_HOME'] = str(state / kind.lower())
    env['OPENCODE_CONFIG'] = str(ROOT / 'src/opencode.json')
    env['OPENCODE_DISABLE_MODELS_FETCH'] = '1'
    return env


def sandbox_profile(directory, trace, *, self_test=True):
    """Deny-by-default macOS sandbox from the archived native drivers.

    The session may read system files, the interpreter, OpenCode, the shared source, the
    training workload and its own attempt, and write only its own attempt. Other runs, the
    held-out workload, docs/ and the repository's AGENTS.md stay unreadable; the network
    stays open for the billing proxy and native web tools.
    """
    directory = directory.resolve()
    work, state = directory / 'workspace', directory / 'native-state'
    executable, _ = detect_opencode()
    reads = ['/System', '/Library', '/usr', '/opt/homebrew', '/dev', '/private/var/db/timezone',
             str(Path(sys.prefix).resolve()), str(Path(executable).resolve()), str(ROOT / 'src'),
             str(work), str(state)]
    trace = trace.resolve()
    literals = [str(trace)] + [str(p) for p in trace.parents] + [str(p) for p in Path(sys.executable).parents]
    if not self_test:
        # Without self-tests the session cannot read the simulator, its interpreter or the workload.
        blocked = {'/opt/homebrew', str(Path(sys.prefix).resolve()), str(ROOT / 'src')}
        reads = [p for p in reads if p not in blocked]
        # OpenCode still needs its configuration and to list the workspace's parent directories.
        literals = [str(ROOT / 'src/opencode.json')] + [str(p) for p in directory.parents]
    writes = [str(work), str(state)]
    rules = ['(version 1)', '(deny default)', '(allow process*)', '(allow signal (target children))',
             '(allow sysctl-read)', '(allow mach-lookup)', '(allow file-read-metadata)',
             '(allow file-map-executable)', '(allow network*)', '(allow ipc-posix-shm-read-data)',
             '(allow file-read* ' + ' '.join(f'(subpath {json.dumps(p)})' for p in reads) + ' '
             + ' '.join(f'(literal {json.dumps(p)})' for p in literals) + ')',
             '(allow file-write* ' + ' '.join(f'(subpath {json.dumps(p)})' for p in writes)
             + ' (literal "/dev/null"))']
    profile = directory / 'native-sandbox.sb'
    profile.write_text('\n'.join(rules) + '\n')
    return profile


def _symlinks_along(path):
    """(link, target) for every symlink met while resolving path, outermost first."""
    links, current = [], Path(os.path.abspath(path))
    for _ in range(40):
        prefix = Path('/')
        for part in current.parts[1:]:
            prefix = prefix / part
            if prefix.is_symlink():
                target = os.readlink(prefix)
                links.append((prefix, target))
                current = Path(os.path.normpath(prefix.parent / target)) / current.relative_to(prefix)
                break
        else:
            return links
    return links


def linux_sandbox_prefix(directory, trace, executable, *, self_test=True):
    """bubblewrap equivalent of sandbox_profile, for Linux hosts.

    The session sees system directories, the interpreter, OpenCode, the shared source, the
    training workload and its own attempt (read-only, except its workspace and state). The
    rest of the filesystem (other runs, the held-out workload, the repository) does not
    exist inside the sandbox. The network stays shared for the billing proxy.
    """
    directory = directory.resolve()
    work, state = directory / 'workspace', directory / 'native-state'
    args = ['bwrap', '--die-with-parent', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp']
    for path in ('/usr', '/bin', '/sbin', '/lib', '/lib64', '/lib32', '/etc'):
        if os.path.islink(path):
            args += ['--symlink', os.readlink(path), path]
        elif os.path.isdir(path):
            args += ['--ro-bind', path, path]
    reads = [Path(executable).resolve()]
    if self_test:
        reads += [Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(), ROOT / 'src', trace.resolve()]
    else:
        # Without self-tests the session cannot read the simulator, its interpreter or the workload.
        reads += [ROOT / 'src/opencode.json']
    for path in dict.fromkeys(reads):
        args += ['--ro-bind', str(path), str(path)]
    if self_test:
        # ./evaluate runs sys.executable by its unresolved path; recreate the symlinks along it
        # (for example uv's cpython-3.14 -> cpython-3.14.9 directory) outside the bound trees.
        for link, target in _symlinks_along(sys.executable):
            if not any(link == r or r in link.parents for r in reads):
                args += ['--symlink', target, str(link)]
    if Path(executable).absolute() != reads[0]:
        # A symlinked launcher (.tools/opencode) must exist at the path the command uses.
        args += ['--ro-bind', str(reads[0]), str(Path(executable).absolute())]
    for path in (work, state):
        args += ['--bind', str(path), str(path)]
    return args + ['--chdir', str(work)]


def sandbox_prefix(directory, trace, executable, *, self_test=True):
    if sys.platform == 'darwin':
        return ['/usr/bin/sandbox-exec', '-f', str(sandbox_profile(directory, trace, self_test=self_test))]
    if shutil.which('bwrap'):
        return linux_sandbox_prefix(directory, trace, executable, self_test=self_test)
    raise RuntimeError('No sandbox available: OpenCode sessions need macOS sandbox-exec or Linux bwrap')


def detect_opencode():
    local = ROOT / '.tools/opencode'
    executable = str(local) if local.is_file() else shutil.which('opencode')
    if not executable:
        raise RuntimeError('opencode is not installed/on PATH; install it manually, then run opencode run --help')
    help_result = subprocess.run([executable, 'run', '--help'], capture_output=True, text=True, timeout=20, env=opencode_environment())
    help_text = help_result.stdout + help_result.stderr
    if help_result.returncode or any(flag not in help_text for flag in ('--model', '--format', '--dir')):
        raise RuntimeError('Installed opencode must support run --model, --format json and --dir')
    return executable, help_text


def parse_opencode_usage(stdout):
    steps = {}
    errors = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get('type') == 'error':
            errors.append(event.get('error'))
        if event.get('type') == 'step_finish':
            part = event.get('part', {})
            steps[part.get('id', str(len(steps)))] = part
    def total(field):
        vals = [p.get('tokens', {}).get(field) for p in steps.values()]
        return sum(vals) if vals and all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in vals) else None
    costs = [p.get('cost') for p in steps.values()]
    observed_cost = sum(v for v in costs if isinstance(v, (int, float)) and math.isfinite(v) and v > 0)
    # A zero can mean missing model pricing/subscription billing. Do not call it free.
    cost = observed_cost if costs and all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in costs) and not errors else None
    return {'input_tokens': total('input'), 'output_tokens': total('output'),
            'reasoning_tokens': total('reasoning'),
            'estimated_cost_usd': cost, 'observed_cost_usd': observed_cost,
            'model_invocations': len(steps) or None,
            'usage_note': 'Observed step_finish events; hidden retries/subagents may be unreported.',
            'errors': errors, 'step_usage': list(steps.values())}


def generate_opencode(directory, prompt, model, timeout, accounting, *, prototype=False, trace=TRACE, self_test=True):
    rendered = render_opencode_prompt(prompt, prototype=prototype, timeout=timeout, self_test=self_test)
    (directory / 'prompt.txt').write_text(rendered)
    executable, help_text = detect_opencode()
    (directory / 'opencode-help.txt').write_text(help_text)
    # Separate the agent's mutable workspace from the immutable evaluation artifacts.
    work = directory / 'workspace'
    work.mkdir()
    if self_test:
        write_evaluation_launcher(work, prototype=prototype, trace=trace)
    original = (directory / 'scheduler.py').read_text()
    (work / 'scheduler.py').write_text(original)
    (work / 'task.md').write_text(rendered)
    # Each session gets fresh OpenCode state, so no session can read another's history.
    state = directory / 'native-state'
    state.mkdir()
    cmd = [*sandbox_prefix(directory, trace, executable, self_test=self_test),
           executable, 'run', '--dir', str(work.resolve()), '--model', model, '--format', 'json']
    if os.getenv('OPENCODE_VARIANT'):
        cmd += ['--variant', os.environ['OPENCODE_VARIANT']]
    cmd += ['Read task.md and edit scheduler.py as instructed.']
    write_json(directory / 'command.json', {'argv': cmd, 'cwd': str(work.resolve())})
    env = opencode_environment(state.resolve())
    env['TMPDIR'] = str(state.resolve())
    # OpenCode resolves its root from PWD before falling back to process.cwd().
    # subprocess cwd alone leaves the parent's PWD pointing at the project root.
    env['PWD'] = str(work.resolve())
    with (directory / 'response.txt').open('w') as out, (directory / 'stderr.txt').open('w') as err:
        # Without a closed stdin, `opencode run` started from a non-terminal waits for piped input.
        proc = subprocess.Popen(cmd, cwd=work, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                start_new_session=True, env=env)
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    accounting.update(parse_opencode_usage((directory / 'response.txt').read_text()))
    result = work / 'scheduler.py'
    if result.exists():
        shutil.copyfile(result, directory / 'scheduler.py')
    stop = directory / 'request-stop.json'
    # The billing proxy refused a request because the arm reached its target. The session
    # ends there and its current scheduler.py is evaluated like any other candidate.
    budget_stop = (stop.exists() and json.loads(stop.read_text())['reason'] == 'target'
                   and all('HARNESS_STOP_target' in json.dumps(e) for e in accounting['errors']))
    if timed_out or (not budget_stop and (proc.returncode or accounting['errors'])):
        # Keep the observed lower bound even though incomplete events cannot establish a total.
        accounting['estimated_cost_usd'] = None
        if timed_out:
            raise TimeoutError('OpenCode session timed out')
        raise RuntimeError(f'OpenCode failed: timeout={timed_out}, exit={proc.returncode}, errors={accounting["errors"]}')
    if not result.exists():
        raise ValueError('OpenCode did not produce scheduler.py')
    # An unchanged valid policy is an unsuccessful improvement, not a broken run.
    validate_code(result.read_text())
