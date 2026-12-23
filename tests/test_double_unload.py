"""refuse_double_unload (card 3663f194): two reaper unloads of one base.

Evictions pick victims from their own list_loaded() snapshot and run outside
the broker lock, so two of them can pick the same idle model. Without the flag
both run `lms unload` and both are credited with its memory.
"""
from __future__ import annotations

import asyncio
import time

import pytest

from laplace.reaper import Reaper
from laplace_serve.__main__ import build_components
from laplace_serve.config import LaplacedConfig
from tests.fakes import GatedUnloadAdapter, loaded_model

_GIB = 1024 ** 3


def _setup(models, *, refuse):
    adapter = GatedUnloadAdapter(
        loaded=[loaded_model(m, size_bytes=10 * _GIB) for m in models]
    )
    reaper = Reaper(adapter, delay_seconds=0.0, refuse_double_unload=refuse)
    now = time.monotonic()
    for age, model in enumerate(reversed(models)):
        reaper.mark_managed(model)
        reaper._last_used[model] = now - 100.0 * (age + 1)
    return adapter, reaper


async def _until(predicate, what):
    for _ in range(1000):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError(f"timed out waiting for {what}")


async def _two_request_frees(adapter, reaper, second_ready, needed_mb=5000):
    """Run two evictions; open the gate only once ``second_ready(second)``.

    Waiting on an explicit condition (not a fixed number of yields) proves the
    second eviction reached its unload decision while the first unload was
    still open, so the assertions cannot pass vacuously.
    """
    first = asyncio.create_task(reaper.request_free(needed_mb))
    await asyncio.wait_for(adapter.unload_started.wait(), 1.0)
    second = asyncio.create_task(reaper.request_free(needed_mb))
    await _until(lambda: second_ready(second), "the second eviction")
    assert reaper.is_unloading("a/m") and not first.done()
    adapter.gate.set()
    return await asyncio.wait_for(asyncio.gather(first, second), 2.0)


@pytest.mark.asyncio
async def test_flag_off_two_evictions_unload_the_same_model_twice():
    # The old path, kept while the flag is off: documents the bug.
    adapter, reaper = _setup(["a/m"], refuse=False)
    results = await _two_request_frees(
        adapter, reaper, lambda _: adapter.events.count("unload-start:a/m") == 2
    )
    assert adapter.force_unload_calls == ["a/m", "a/m"]
    assert results == [True, True]


@pytest.mark.asyncio
async def test_two_concurrent_evictions_yield_one_unload():
    adapter, reaper = _setup(["a/m"], refuse=True)
    # The second eviction is refused and returns before the first unload ends.
    results = await _two_request_frees(adapter, reaper, lambda second: second.done())
    assert adapter.force_unload_calls == ["a/m"]
    # Only the eviction that unloaded the model is credited with it.
    assert results == [True, False]
    assert not reaper.is_unloading("a/m")


@pytest.mark.asyncio
async def test_second_eviction_moves_on_to_the_next_victim():
    adapter, reaper = _setup(["a/m", "b/m"], refuse=True)
    results = await _two_request_frees(
        adapter, reaper, lambda _: "unload-start:b/m" in adapter.events
    )
    assert adapter.force_unload_calls == ["a/m", "b/m"]
    assert results == [True, True]


@pytest.mark.asyncio
async def test_sweep_unload_skips_a_base_already_unloading():
    adapter, reaper = _setup(["a/m"], refuse=True)
    first = asyncio.create_task(reaper._unload("a/m", reason="reaper:request-free"))
    await asyncio.wait_for(adapter.unload_started.wait(), 1.0)
    assert await asyncio.wait_for(
        reaper._unload("a/m", reason="reaper:managed-idle-sweep"), 1.0
    ) is False
    adapter.gate.set()
    assert await asyncio.wait_for(first, 2.0) is True
    assert adapter.force_unload_calls == ["a/m"]
    assert not reaper.is_unloading("a/m")


@pytest.mark.asyncio
async def test_sibling_instance_of_a_base_being_unloaded_is_skipped():
    # The mark is per base: "a/m:2" shares a/m's unload in progress.
    adapter, reaper = _setup(["a/m", "a/m:2"], refuse=True)
    first = asyncio.create_task(reaper._unload("a/m", reason="reaper:request-free"))
    await asyncio.wait_for(adapter.unload_started.wait(), 1.0)
    assert await asyncio.wait_for(
        reaper._unload("a/m:2", reason="reaper:duplicate"), 1.0
    ) is False
    adapter.gate.set()
    await asyncio.wait_for(first, 2.0)
    assert adapter.force_unload_calls == ["a/m"]


@pytest.mark.asyncio
async def test_unload_for_replace_still_unloads_with_flag_on():
    # unload_for_replace holds the base's mark before calling _unload: its own
    # mark must not make _unload refuse.
    adapter, reaper = _setup(["a/m"], refuse=True)
    adapter.gate.set()
    assert await reaper.unload_for_replace("a/m") is True
    assert adapter.force_unload_calls == ["a/m"]
    assert not reaper.is_unloading("a/m")


@pytest.mark.asyncio
async def test_eviction_during_replace_is_refused_with_flag_on():
    adapter, reaper = _setup(["a/m"], refuse=True)
    replace = asyncio.create_task(reaper.unload_for_replace("a/m"))
    await asyncio.wait_for(adapter.unload_started.wait(), 1.0)
    # Bounded: on the old path this eviction blocks on the replace's gate.
    assert await asyncio.wait_for(reaper.request_free(5000), 1.0) is False
    adapter.gate.set()
    assert await asyncio.wait_for(replace, 2.0) is True
    assert adapter.force_unload_calls == ["a/m"]


def test_flag_is_opt_in_validated_and_wired():
    assert LaplacedConfig().refuse_double_unload is False
    _, reaper, _ = build_components(LaplacedConfig())
    assert reaper._refuse_double_unload is False
    _, reaper, _ = build_components(
        LaplacedConfig.from_dict({"refuse_double_unload": True})
    )
    assert reaper._refuse_double_unload is True
    with pytest.raises(ValueError, match="refuse_double_unload"):
        LaplacedConfig.from_dict({"refuse_double_unload": "yes"})
