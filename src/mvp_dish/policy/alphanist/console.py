"""Compact terminal progress while preserving complete worker output on disk."""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

from tqdm import tqdm

# A PhysX error record from this worker's own simulator: '<time> [<n>ms] [Error] [omni.physx.plugin] PhysX error: ...'
PHYSX_ERROR = re.compile(r'\S+ \[[\d,]+ms\] \[Error\] \[omni\.physx\.plugin\] PhysX error')


class WorkerError(RuntimeError):
    """A worker failed; its detailed traceback is in the log file."""


def _stop_worker(process, log):
    """Let Python finally blocks flush W&B before terminating a stuck worker."""
    if process.poll() is None:
        try:
            process.send_signal(signal.SIGINT)
        except ProcessLookupError:
            pass
    try:
        output, _ = process.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            output, _ = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate(timeout=5)
    if output:
        log.write(output)


def run_worker(command, log_path, *, total, initial=0, evaluation=False, options=None, output=None):
    """Run an isolated worker and show only its structured progress events.

    The returned summary is populated for evaluation. Training publishes its
    checkpoint through the existing receipt file. No GPU libraries are loaded.
    """
    options = options or {}
    output = output if output is not None else sys.stderr
    verbose = options.get('console', 'compact') == 'verbose'
    show_bar = options.get('progress_bar', True)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    label = 'Eval' if evaluation else 'PPO'
    summary = None
    tail = deque(maxlen=12)
    with log_path.open('a', buffering=1) as log, tqdm(
        total=total, initial=initial, desc=f'{label} init', unit='episode' if evaluation else 'update',
        file=output, disable=not show_bar, dynamic_ncols=True, mininterval=1., miniters=1,
        bar_format='{desc} {n_fmt}/{total_fmt} [{elapsed}<{remaining}] |{bar}|{postfix}',
    ) as bar:
        def note(message):
            tqdm.write(message, file=output)

        # Without OMNI_KIT_ACCEPT_EULA, Isaac Sim asks for EULA acceptance on stdin behind a prompt
        # with no newline, so it never reaches the log and the worker waits forever at 'init'.
        # No stdin: any other prompt fails with EOFError instead.
        env = os.environ | {'PYTHONUNBUFFERED': '1'}
        env.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, errors='replace', bufsize=1, start_new_session=True,
            env=env)
        try:
            for line in process.stdout:
                log.write(line)
                tail.append(line.rstrip())
                if verbose:
                    note(line.rstrip())
                if PHYSX_ERROR.match(line):
                    # After a failed GPU allocation or kernel launch PhysX keeps serving stale
                    # state, so the worker would train on a dead scene. Healthy runs log none.
                    # Anchored: the trainer's report of a failed eval worker quotes that worker's line.
                    raise WorkerError(f'{label} worker stopped on a PhysX error; the simulation cannot continue. '
                                      f'{line.strip()[:400]}\nFull log: {log_path}')
                prefix, _, payload = line.partition(' ')
                if prefix not in ('ALPHANIST_METRICS', 'WANDB_RUN',
                                   'ALPHANIST_EVAL_PROGRESS', 'ALPHANIST_EVALUATION',
                                   'ALPHANIST_PERIODIC_EVALUATION', 'ALPHANIST_PERIODIC_EVALUATION_SKIPPED'):
                    continue
                event = json.loads(payload)
                if prefix == 'WANDB_RUN':
                    if not verbose:
                        note(f"W&B: {event['url']}")
                    continue
                if prefix == 'ALPHANIST_EVALUATION':
                    summary = event
                    continue
                if prefix == 'ALPHANIST_PERIODIC_EVALUATION_SKIPPED':
                    note(f"Eval @{event['optimizer_updates']}: skipped after two worker failures; training continues")
                    continue
                if prefix == 'ALPHANIST_PERIODIC_EVALUATION':
                    rates = ' '.join(f"{name}={event['metrics']['eval/success_rate/'+name]:.1%}"
                                     for name in ('curriculum','balanced_bank','ordinary','ordinary_perturbed')
                                     if 'eval/success_rate/'+name in event['metrics'])
                    if event.get('learning_rate_restart'):
                        rates += f" LR restart={event['learning_rate_restart']['family']}"
                    if event.get('video_error'):
                        rates += ' videos=FAILED (see videos.log)'
                    note(f"Eval @{event['optimizer_updates']}: {rates} | {event['output']}")
                    continue
                if prefix == 'ALPHANIST_METRICS':
                    completed = event['updates']
                    episodes = sum(event['episodes'])
                    success = f"{sum(event['successes'])/episodes:.0%}" if episodes else '--'
                    postfix = (f"pi={event['loss']['surrogate']:.3g} v={event['loss']['value']:.3g} "
                               f"SR={success} t/s={event['total_transitions_per_second']:.0f}")
                else:
                    completed = event['completed']
                    postfix = f"success={event['successes']}/{completed}"
                bar.set_description_str(label, refresh=False)
                bar.set_postfix_str(postfix, refresh=False)
                # Resume and partial PPO iterations report actual optimizer counts.
                bar.update(max(0, completed-bar.n))
                if not show_bar and not verbose:
                    note(f'{label} {completed}/{total} | {postfix}')
            returncode = process.wait()
        except BaseException:
            note(f'Stopping {label} worker; flushing logs...')
            _stop_worker(process, log)
            raise
        finally:
            process.stdout.close()
    if returncode:
        detail = next((line for line in reversed(tail) if line.strip()), '')
        raise WorkerError(f'{label} worker exited with code {returncode}. {detail[:400]}\nFull log: {log_path}')
    return summary
