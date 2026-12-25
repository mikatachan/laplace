"""A load cut by the SIGTERM drain leaves the same post-restart state as one that finished.

Codex review of PR #48 (I2): with SHUTDOWN_TIMEOUT_S 2.0, a first-touch load
that would have finished in the 2-3 s band after SIGTERM is cancelled, and
cancellation runs reaper.unmark_managed. Managed state lives only in the
dying process's memory, so the next laplaced starts from an empty managed set
either way: what it sees depends only on what LM Studio has resident, which
adopt_resident_on_start adopts (live laplaced.toml sets it true).
"""

from __future__ import annotations

import asyncio

import pytest
from aiohttp import web

from laplace.broker import ContentionBroker
from laplace.reaper import Reaper
from laplace_serve.admission import govern
from laplace_serve.config import LaplacedConfig
from tests.fakes import FakeAdapter
from tests.serve.harness import make_harness

MODEL = "qwen/qwen3-coder-30b"
CTX = 32768


class SlowLoadAdapter(FakeAdapter):
    """ensure_loaded parks until released; the upstream load then lands even if
    the caller was cancelled (lms CLI killed, LM Studio keeps loading)."""

    def __init__(self, upstream: FakeAdapter):
        super().__init__()
        self.upstream = upstream
        self.loading = asyncio.Event()

    async def list_loaded(self):
        return await self.upstream.list_loaded()

    async def ensure_loaded(self, model_id, context_length):
        self.loading.set()
        await asyncio.sleep(3600)


async def _old_process(upstream: FakeAdapter, *, cut: bool) -> bool:
    """One laplaced lifetime with one first-touch load; returns is_managed at exit."""
    adapter = SlowLoadAdapter(upstream) if cut else upstream
    reaper = Reaper(adapter, delay_seconds=300.0)
    broker = ContentionBroker(adapter, reaper, budget_mb=90000)

    async def request():
        async with govern(
            broker, reaper, adapter, model=MODEL, ctx=CTX, tier="interactive", fail_open=False
        ) as admission:
            assert admission.decision == "admit"

    if cut:
        task = asyncio.create_task(request())
        await asyncio.wait_for(adapter.loading.wait(), 5)
        task.cancel()  # what aiohttp's post-drain cancel does to the handler
        with pytest.raises(asyncio.CancelledError):
            await task
        await upstream.ensure_loaded(MODEL, CTX)  # LM Studio finishes the load anyway
    else:
        await request()
    return reaper.is_managed(MODEL)


async def _next_process_manages(upstream: FakeAdapter, *, adopt: bool) -> bool:
    config = LaplacedConfig(reaper_sweep=False, adopt_resident_on_start=adopt)
    reaper = Reaper(upstream, delay_seconds=300.0)
    async with make_harness(
        upstream_app=web.Application(), config=config, adapter=upstream, reaper=reaper
    ):
        return reaper.is_managed(MODEL)


@pytest.mark.asyncio
@pytest.mark.parametrize("adopt", [True, False])
async def test_cut_load_and_finished_load_give_the_same_post_restart_state(adopt):
    finished, cut = FakeAdapter(), FakeAdapter()
    assert await _old_process(finished, cut=False) is True
    # The difference Codex named exists only inside the dying process.
    assert await _old_process(cut, cut=True) is False

    assert [m.id for m in await cut.list_loaded()] == [m.id for m in await finished.list_loaded()]
    after_finished = await _next_process_manages(finished, adopt=adopt)
    after_cut = await _next_process_manages(cut, adopt=adopt)
    assert after_cut == after_finished == adopt
