"""Queue-line throttling, blocked= reasons, and the serve shutdown timeout."""

from __future__ import annotations

import asyncio
import logging

import pytest

from laplace import broker as broker_mod
from laplace.broker import ContentionBroker
from laplace.priority import PriorityTier
from laplace.reaper import Reaper
from tests.fakes import loaded_model
from tests.test_live_admission import COSTS, CTX, CostAdapter, Probe, _GIB, _cost


def _queue_lines(caplog):
    return [r.getMessage() for r in caplog.records if "decision=queue" in r.getMessage()]


def _idle_pool(headroom):
    """bot/c (33984 MB) never fits: idle bot/a credits only 17600 MB."""
    adapter = CostAdapter(
        costs=COSTS,
        loaded=[loaded_model("bot/a", size_bytes=16 * _GIB, status="idle", context_length=CTX)],
    )
    reaper = Reaper(adapter)
    reaper.acquire("bot/a")
    reaper.release("bot/a")
    return adapter, reaper


@pytest.mark.asyncio
async def test_hundred_rechecks_of_one_waiter_emit_at_most_two_lines(caplog):
    adapter, reaper = _idle_pool(5000)
    probe = Probe(5000)
    broker = ContentionBroker(adapter, reaper, headroom_mb=probe, timeout_s=30)
    with caplog.at_level(logging.INFO, logger="laplace.broker"):
        task = asyncio.create_task(broker.admit("bot/c", CTX))
        for _ in range(100):
            await asyncio.sleep(0)
            await broker.notify_freed()
            for _ in range(5):
                await asyncio.sleep(0)
        assert probe.calls >= 100
        probe.values = [60000]
        await broker.notify_freed()
        assert await asyncio.wait_for(task, 5) == "admit"
    assert 1 <= len(_queue_lines(caplog)) <= 2


@pytest.mark.asyncio
async def test_queue_line_relogs_on_reason_change_and_after_interval(caplog, monkeypatch):
    adapter, reaper = _idle_pool(5000)
    probe = Probe(5000)
    broker = ContentionBroker(adapter, reaper, headroom_mb=probe, timeout_s=0.1)
    now = [1000.0]
    broker._clock = lambda: now[0]
    tier = PriorityTier.SCHEDULED
    with caplog.at_level(logging.INFO, logger="laplace.broker"):
        for _ in range(10):
            assert await broker._try_admit("bot/c", tier, context_length=CTX) is None
        assert len(_queue_lines(caplog)) == 1
        # Shortfall moves to another 2 GB bucket: a new line.
        probe.values = [1000]
        assert await broker._try_admit("bot/c", tier, context_length=CTX) is None
        assert len(_queue_lines(caplog)) == 2
        assert await broker._try_admit("bot/c", tier, context_length=CTX) is None
        now[0] += broker_mod.QUEUE_LOG_INTERVAL_S
        assert await broker._try_admit("bot/c", tier, context_length=CTX) is None
    lines = _queue_lines(caplog)
    assert len(lines) == 3
    assert "suppressed=9" in lines[1]
    assert lines[2].endswith("suppressed=1")


@pytest.mark.asyncio
async def test_backpressure_line_names_last_queue_reason(caplog):
    adapter, reaper = _idle_pool(5000)
    broker = ContentionBroker(adapter, reaper, headroom_mb=Probe(5000), timeout_s=0.05)
    with caplog.at_level(logging.INFO, logger="laplace.broker"):
        assert await broker.admit("bot/c", CTX) == "backpressure"
    line = next(r.getMessage() for r in caplog.records if "decision=backpressure" in r.getMessage())
    assert "model=bot/c" in line and "last_queue_reason=shortfall/" in line
    assert broker._queue_log == {}


@pytest.mark.asyncio
async def test_queue_line_names_busy_sibling_and_ineligible_residents(caplog):
    # bot/a:2 is idle but its base bot/a is in flight (the base-wide busy rule);
    # bot/b is keep_loaded. Neither can be evicted for bot/c.
    adapter = CostAdapter(
        costs={**COSTS, "keep/b": _cost(16000, 16384)},
        loaded=[
            loaded_model("bot/a", status="idle", context_length=CTX),
            loaded_model("bot/a:2", status="idle", context_length=CTX),
            loaded_model("keep/b", status="idle", context_length=CTX),
        ],
    )
    reaper = Reaper(adapter, keep_loaded={"keep/b"})
    reaper.acquire("bot/a:2")
    reaper.release("bot/a:2")
    reaper.acquire("bot/a")
    broker = ContentionBroker(adapter, reaper, headroom_mb=Probe(40000), timeout_s=0.1)
    with caplog.at_level(logging.INFO, logger="laplace.broker"):
        assert await broker._try_admit("bot/c", PriorityTier.SCHEDULED, context_length=CTX) is None
    (line,) = _queue_lines(caplog)
    assert "blocked=bot/a:in-flight,bot/a:2:busy-sibling,keep/b:ineligible" in line


@pytest.mark.asyncio
async def test_sibling_in_flight_marks_idle_base_busy_sibling(caplog):
    adapter = CostAdapter(
        costs=COSTS,
        loaded=[
            loaded_model("bot/a", status="idle", context_length=CTX),
            loaded_model("bot/a:2", status="idle", context_length=CTX),
        ],
    )
    reaper = Reaper(adapter)
    reaper.acquire("bot/a")
    reaper.release("bot/a")
    reaper.acquire("bot/a:2")
    broker = ContentionBroker(adapter, reaper, headroom_mb=Probe(40000), timeout_s=0.1)
    with caplog.at_level(logging.INFO, logger="laplace.broker"):
        assert await broker._try_admit("bot/c", PriorityTier.SCHEDULED, context_length=CTX) is None
    (line,) = _queue_lines(caplog)
    assert "blocked=bot/a:busy-sibling,bot/a:2:in-flight" in line


def test_run_app_gets_shutdown_timeout_below_launchd_exit_timeout(tmp_path, monkeypatch):
    from laplace_serve import __main__ as serve_main

    config = tmp_path / "laplaced.toml"
    config.write_text("")
    calls = []
    monkeypatch.setattr(serve_main, "_configure_logging", lambda config: None)
    monkeypatch.setattr(serve_main.web, "run_app", lambda app, **kwargs: calls.append(kwargs))
    serve_main.main(["--config", str(config)])
    (kwargs,) = calls
    assert kwargs["shutdown_timeout"] < 5
