"""SIGTERM shuts laplaced down inside launchd's 5 s exit timeout (card dad0389f).

Each test runs tests/serve/_sigterm_child.py in a subprocess (the production
laplace_serve.__main__.run path, fake adapter and fake upstream, ephemeral
loopback port) and sends it a real SIGTERM.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
import pytest

from laplace_serve.__main__ import SHUTDOWN_TIMEOUT_S

REPO = Path(__file__).resolve().parents[2]
# launchd's ExitTimeOut for com.axis.laplaced (default 5 s): SIGKILL after this.
LAUNCHD_EXIT_TIMEOUT_S = 5.0


def _spawn(chunks: int, interval_s: float) -> tuple[subprocess.Popen, int]:
    proc = subprocess.Popen(
        [sys.executable, "-m", "tests.serve._sigterm_child", str(chunks), str(interval_s)],
        cwd=REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO)},
    )
    line = proc.stdout.readline()
    if not line.startswith("PORT "):
        proc.kill()
        raise AssertionError(f"child did not start: {line!r} {proc.stderr.read()}")
    return proc, int(line.split()[1])


async def _wait_exit(proc: subprocess.Popen, timeout: float) -> tuple[int | None, float]:
    """Poll without blocking the loop; return (returncode or None, seconds)."""
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        rc = proc.poll()
        if rc is not None:
            return rc, time.monotonic() - start
        await asyncio.sleep(0.02)
    return None, time.monotonic() - start


def _body() -> bytes:
    return json.dumps({"model": "qwen3-coder-30b", "stream": True}).encode()


def test_worst_case_drain_is_inside_launchd_exit_timeout():
    # aiohttp waits up to the timeout for a handler, then again after cancelling it.
    assert 2 * SHUTDOWN_TIMEOUT_S < LAUNCHD_EXIT_TIMEOUT_S


@pytest.mark.asyncio
async def test_sigterm_lets_an_in_flight_stream_finish_then_exits_zero():
    # 10 frames, 0.1 s apart: ~0.9 s left after SIGTERM, inside the drain bound.
    proc, port = _spawn(10, 0.1)
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"http://127.0.0.1:{port}/hermes/v1/chat/completions",
                data=_body(),
                headers={"Content-Type": "application/json"},
            ) as resp:
                assert resp.status == 200
                first = await resp.content.readany()
                assert first.startswith(b'data: {"i": 0}')
                proc.send_signal(signal.SIGTERM)
                rest = await resp.content.read()
        body = first + rest
        assert body.count(b"data: ") == 11
        assert body.endswith(b"data: [DONE]\n\n")
        rc, elapsed = await _wait_exit(proc, LAUNCHD_EXIT_TIMEOUT_S)
        assert rc == 0, proc.stderr.read()
        assert elapsed < LAUNCHD_EXIT_TIMEOUT_S
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


@pytest.mark.asyncio
async def test_sigterm_cuts_a_stream_longer_than_the_bound_and_exits_zero_in_time():
    # Never-ending upstream stream: the drain must give up at SHUTDOWN_TIMEOUT_S.
    proc, port = _spawn(-1, 0.1)
    try:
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
                rc, _ = await _wait_exit(proc, LAUNCHD_EXIT_TIMEOUT_S)
                elapsed = time.monotonic() - sent
        assert rc == 0, proc.stderr.read()
        assert elapsed < LAUNCHD_EXIT_TIMEOUT_S
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


@pytest.mark.asyncio
async def test_sigterm_when_idle_exits_zero_promptly():
    proc, _port = _spawn(1, 0.0)
    try:
        proc.send_signal(signal.SIGTERM)
        rc, elapsed = await _wait_exit(proc, LAUNCHD_EXIT_TIMEOUT_S)
        assert rc == 0, proc.stderr.read()
        assert elapsed < 1.0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
