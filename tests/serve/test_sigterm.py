"""SIGTERM shuts laplaced down inside launchd's 5 s exit timeout (card dad0389f).

Each test runs tests/serve/_sigterm_child.py in a subprocess (the production
laplace_serve.__main__.run path, fake adapter and fake upstream, ephemeral
loopback port) and sends it a real SIGTERM.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import plistlib
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
import pytest

from laplace_serve.__main__ import SHUTDOWN_TIMEOUT_S

REPO = Path(__file__).resolve().parents[2]
# launchd's default ExitTimeOut (5 s): SIGKILL after this. The repo plist sets
# 10, but the installed job keeps 5 until the operator reinstalls it.
LAUNCHD_EXIT_TIMEOUT_S = 5.0
# Interpreter start plus imports; generous so a loaded CI host does not flake.
STARTUP_TIMEOUT_S = 30.0


def _read_ready_line(proc: subprocess.Popen, deadline: float) -> bytes:
    """Read stdout until a newline or ``deadline``; select alone only proves some bytes."""
    fd = proc.stdout.fileno()
    buf = b""
    while b"\n" not in buf:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        ready, _, _ = select.select([fd], [], [], remaining)
        if not ready:
            break
        chunk = os.read(fd, 4096)
        if not chunk:  # EOF: the child exited
            break
        buf += chunk
    return buf


@contextlib.contextmanager
def _child(chunks: int, interval_s: float):
    """Yield (proc, port); always kill, reap and close the pipes afterwards."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "tests.serve._sigterm_child", str(chunks), str(interval_s)],
        cwd=REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        env={**os.environ, "PYTHONPATH": str(REPO)},
    )
    try:
        line = _read_ready_line(proc, time.monotonic() + STARTUP_TIMEOUT_S)
        if not (line.startswith(b"PORT ") and line.endswith(b"\n")):
            proc.kill()
            proc.wait()
            raise AssertionError(f"child did not start: {line!r} {_stderr(proc)}")
        yield proc, int(line.split()[1])
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()


def _stderr(proc: subprocess.Popen) -> str:
    """Child stderr; call only once the child has exited."""
    return proc.stderr.read().decode(errors="replace")


async def _wait_exit(proc: subprocess.Popen, deadline: float) -> int | None:
    """Returncode if the child exits before monotonic ``deadline``, else None.

    An exit observed only after the deadline counts as a miss: launchd would
    already have sent SIGKILL.
    """
    while True:
        rc = proc.poll()
        if time.monotonic() >= deadline:
            return None
        if rc is not None:
            return rc
        await asyncio.sleep(0.02)


def _body() -> bytes:
    return json.dumps({"model": "qwen3-coder-30b", "stream": True}).encode()


def test_worst_case_drain_is_inside_launchd_exit_timeout():
    # aiohttp waits up to the timeout for a handler, then again after cancelling it.
    assert 2 * SHUTDOWN_TIMEOUT_S < LAUNCHD_EXIT_TIMEOUT_S


def test_repo_plist_exit_timeout_leaves_margin_over_the_drain():
    with open(REPO / "deploy" / "com.axis.laplaced.plist", "rb") as fh:
        plist = plistlib.load(fh)
    assert plist["ExitTimeOut"] >= 2 * (2 * SHUTDOWN_TIMEOUT_S)


@pytest.mark.asyncio
async def test_sigterm_lets_an_in_flight_stream_finish_then_exits_zero():
    # 10 frames, 0.1 s apart: ~0.9 s left after SIGTERM, inside the drain bound.
    with _child(10, 0.1) as (proc, port):
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"http://127.0.0.1:{port}/hermes/v1/chat/completions",
                data=_body(),
                headers={"Content-Type": "application/json"},
            ) as resp:
                assert resp.status == 200
                first = await resp.content.readany()
                assert first.startswith(b'data: {"i": 0}')
                sent = time.monotonic()
                proc.send_signal(signal.SIGTERM)
                # Bounded from SIGTERM, so a body that never ends cannot hide a slow exit.
                rest = await asyncio.wait_for(
                    resp.content.read(), sent + LAUNCHD_EXIT_TIMEOUT_S - time.monotonic()
                )
        body = first + rest
        assert body.count(b"data: ") == 11
        assert body.endswith(b"data: [DONE]\n\n")
        rc = await _wait_exit(proc, sent + LAUNCHD_EXIT_TIMEOUT_S)
        assert rc == 0, _stderr(proc) if rc is not None else "no exit before the deadline"


@pytest.mark.asyncio
async def test_sigterm_cuts_a_stream_longer_than_the_bound_and_exits_zero_in_time():
    # Never-ending upstream stream: the drain must give up at SHUTDOWN_TIMEOUT_S.
    with _child(-1, 0.1) as (proc, port):
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"http://127.0.0.1:{port}/hermes/v1/chat/completions",
                data=_body(),
                headers={"Content-Type": "application/json"},
            ) as resp:
                assert resp.status == 200
                await resp.content.readany()
                sent = time.monotonic()
                proc.send_signal(signal.SIGTERM)
                rc = await _wait_exit(proc, sent + LAUNCHD_EXIT_TIMEOUT_S)
        assert rc == 0, _stderr(proc) if rc is not None else "no exit before the deadline"


@pytest.mark.asyncio
async def test_sigterm_when_idle_exits_zero_without_a_drain_wait():
    # No connection open, so nothing to drain: exiting before one drain window
    # (SHUTDOWN_TIMEOUT_S) ends shows the wait was skipped.
    with _child(1, 0.0) as (proc, _port):
        sent = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        rc = await _wait_exit(proc, sent + SHUTDOWN_TIMEOUT_S)
        assert rc == 0, _stderr(proc) if rc is not None else "no exit before the deadline"
