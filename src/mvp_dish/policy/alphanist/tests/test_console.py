"""Exercise compact output, native worker logs and interruption without simulation."""
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

POLICY = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(POLICY))
from alphanist.console import WorkerError, run_worker


def test_compact_progress_preserves_native_logs_and_resume_count(tmp_path):
    log = tmp_path/'train.log'
    metrics = dict(updates=40,episodes=[2,0,0,0],successes=[1,0,0,0],
                   loss=dict(surrogate=-.002,value=.05),total_transitions_per_second=17000)
    script = ("import os\n"
              "os.write(1,b'native stdout noise\\n'*5000)\n"
              "os.write(2,b'native stderr noise\\n')\n"
              f"print('WANDB_RUN '+{json.dumps(json.dumps(dict(url='https://example.invalid/run')))},flush=True)\n"
              f"print('ALPHANIST_METRICS '+{json.dumps(json.dumps(metrics))},flush=True)\n")
    terminal = io.StringIO()
    run_worker([sys.executable,'-c',script],log,total=40,initial=20,output=terminal)
    screen = terminal.getvalue()
    assert '40/40' in screen and '20/40' in screen
    assert 'pi=-0.002' in screen and 'v=0.05' in screen and 'SR=50%' in screen
    assert 'https://example.invalid/run' in screen
    assert 'native stdout noise' not in screen and 'native stderr noise' not in screen
    assert 'ALPHANIST_METRICS' not in screen
    text = log.read_text()
    assert text.count('native stdout noise') == 5000
    assert 'native stderr noise' in text and 'ALPHANIST_METRICS' in text


def test_worker_failure_exposes_error_and_full_log(tmp_path):
    log = tmp_path/'train.log'
    terminal = io.StringIO()
    with pytest.raises(WorkerError,match='code 3') as error:
        run_worker([sys.executable,'-c',"import sys; print('RuntimeError: bad simulation',file=sys.stderr); sys.exit(3)"],
                   log,total=100,output=terminal)
    assert str(log) in str(error.value) and 'bad simulation' in str(error.value)
    assert 'RuntimeError: bad simulation' in log.read_text()
    assert '100/100' not in terminal.getvalue()


def test_interrupt_flushes_worker_and_exits_without_orphan(tmp_path):
    log, flushed, pid_file = tmp_path/'train.log',tmp_path/'flushed',tmp_path/'child.pid'
    worker = tmp_path/'worker.py'
    worker.write_text(f"""import os, time
from pathlib import Path
Path({str(pid_file)!r}).write_text(str(os.getpid()))
try:
    print('READY',flush=True)
    time.sleep(30)
finally:
    Path({str(flushed)!r}).write_text('flushed')
    print('FLUSHED',flush=True)
""")
    driver = tmp_path/'driver.py'
    driver.write_text(f"""import sys
from pathlib import Path
sys.path.insert(0,{str(POLICY)!r})
from alphanist.console import run_worker
try:
    run_worker([sys.executable,{str(worker)!r}],Path({str(log)!r}),total=100)
except KeyboardInterrupt:
    sys.exit(130)
""")
    process = subprocess.Popen([sys.executable,str(driver)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    try:
        deadline = time.monotonic()+10
        while not log.exists() or 'READY' not in log.read_text():
            assert time.monotonic() < deadline, 'worker did not start'
            time.sleep(.02)
        process.send_signal(signal.SIGINT)
        output,_ = process.communicate(timeout=15)
        assert process.returncode == 130
        assert flushed.read_text() == 'flushed' and 'FLUSHED' in log.read_text()
        assert 'Stopping PPO worker' in output
        assert not Path(f'/proc/{pid_file.read_text()}').exists()
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
        if pid_file.exists() and Path(f'/proc/{pid_file.read_text()}').exists():
            os.kill(int(pid_file.read_text()),signal.SIGKILL)


def _run_with_open_stdin(tmp_path, script):
    """Drive run_worker from a process whose stdin stays open, like a terminal nobody types into."""
    log, pid_file, output = tmp_path/'train.log',tmp_path/'child.pid',tmp_path/'driver.out'
    worker = tmp_path/'worker.py'
    worker.write_text(f"import os\nfrom pathlib import Path\nPath({str(pid_file)!r}).write_text(str(os.getpid()))\n"+script)
    driver = tmp_path/'driver.py'
    driver.write_text(f"""import sys
from pathlib import Path
sys.path.insert(0,{str(POLICY)!r})
from alphanist.console import WorkerError, run_worker
try:
    run_worker([sys.executable,{str(worker)!r}],Path({str(log)!r}),total=100)
except WorkerError as error:
    print(error)
    sys.exit(1)
""")
    env = {key:value for key,value in os.environ.items() if key != 'OMNI_KIT_ACCEPT_EULA'}
    with output.open('w') as sink:
        process = subprocess.Popen([sys.executable,str(driver)],stdin=subprocess.PIPE,stdout=sink,
                                   stderr=subprocess.STDOUT,env=env)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pytest.fail('worker is blocked reading stdin')
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdin.close()
            if pid_file.exists() and Path(f'/proc/{pid_file.read_text()}').exists():
                os.kill(int(pid_file.read_text()),signal.SIGKILL)
    return process.returncode,output.read_text(),log.read_text()


def test_isaac_eula_prompt_cannot_stall_the_worker(tmp_path):
    # Mirrors isaacsim/kit/kit_app.py: without OMNI_KIT_ACCEPT_EULA it asks on stdin, and the prompt has
    # no newline, so it never reaches the log; the run sat at 'PPO init 0/N' with an idle GPU.
    script = ("if os.environ.get('OMNI_KIT_ACCEPT_EULA','N').lower() not in ('y','yes','1'):\n"
              "    input('Do you accept the EULA? (Yes/No): ')\n"
              "print('SIMULATOR READY',flush=True)\n")
    code,_,log = _run_with_open_stdin(tmp_path,script)
    assert code == 0 and 'SIMULATOR READY' in log


def test_worker_reading_stdin_fails_instead_of_waiting(tmp_path):
    code,output,log = _run_with_open_stdin(tmp_path,"input()\n")
    assert code == 1 and 'EOFError' in output and 'EOFError' in log


PHYSX_LINE = ('2026-10-25T06:33:22Z [8,386,492ms] [Error] [omni.physx.plugin] PhysX error: '
              'PxgCudaDeviceMemoryAllocator failed to allocate memory 1432420352 bytes! Result = 2')


def test_physx_error_stops_the_worker_instead_of_training_on_a_dead_scene(tmp_path):
    # GPU PhysX keeps returning stale state after a failed allocation; the worker never exits by itself.
    log = tmp_path/'train.log'
    script = ("import time\n"
              f"print({PHYSX_LINE!r},flush=True)\n"
              "time.sleep(60)\n")
    start = time.monotonic()
    with pytest.raises(WorkerError,match='PhysX error') as error:
        run_worker([sys.executable,'-c',script],log,total=100,output=io.StringIO())
    assert time.monotonic()-start < 30
    assert 'failed to allocate memory' in str(error.value) and str(log) in str(error.value)
    assert 'PhysX error' in log.read_text()


def test_quoted_physx_error_from_a_failed_eval_does_not_stop_training(tmp_path):
    # The trainer reports a failed eval worker with its PhysX line; the trainer's own scene is healthy.
    relayed = ('Periodic evaluation failed; retrying in 60 s. Eval worker stopped on a PhysX error; '
               f'the simulation cannot continue. {PHYSX_LINE}')
    script = f"print({relayed!r},flush=True)\n"
    assert run_worker([sys.executable,'-c',script],tmp_path/'train.log',total=100,output=io.StringIO()) is None
