"""The host's turns for Verilator: a model takes many cores and its host
threads spin while they wait, so the simulations that measure (GVN
estimates, the tool bench, Verilator regressions of the timeline) take turns.
Each turn takes half the host, so two run side by side.

A waiter leaves a ticket in log/bench-verilator.queue/, named by when it
came and its process; the two oldest tickets whose processes live go first
(first come, first served: a bare flock is not), and each then takes the
flock of one of the two turns, log/bench-verilator.lock and
log/bench-verilator.lock.1. A ticket's process is a bbdev server that
outlives the tasks it runs, so a waiter whose task was cancelled leaves the
queue itself.
"""

import contextlib
import fcntl
import os
import time
from pathlib import Path

from utils.process_registry import cancellation_requested, current_task_scope


@contextlib.contextmanager
def verilator_turn(repo: Path):
    queue = repo / "log/bench-verilator.queue"
    queue.mkdir(parents=True, exist_ok=True)
    ticket = queue / f"{time.time_ns()}-{os.getpid()}"
    ticket.touch()
    scope = current_task_scope()
    locks = [repo / "log/bench-verilator.lock", repo / "log/bench-verilator.lock.1"]
    try:
        while True:
            if scope is not None and cancellation_requested(scope):
                raise RuntimeError("cancelled while waiting for the Verilator turn")
            live = []
            for waiting in sorted(queue.iterdir()):
                if Path(f"/proc/{waiting.name.split('-')[1]}").exists():
                    live.append(waiting)
                else:
                    waiting.unlink(missing_ok=True)
            if ticket in live[:2]:
                held = None
                for path in locks:
                    lock = open(path, "w")
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        lock.close()
                        continue
                    held = lock
                    break
                if held is not None:
                    break
            time.sleep(5)
        with held:
            yield
    finally:
        ticket.unlink()
