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


async def _until(predicate, what, timeout=1.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        await asyncio.sleep(0)


async def _two_request_frees(
    adapter, reaper, second_ready, needed_mb=5000, victim="a/m"
):
    """Run two evictions; open the gate only once ``second_ready(second)``.

    Waiting on an explicit condition (not a fixed number of yields) proves the
    second eviction reached its unload decision while the first unload was
    still open, so the assertions cannot pass vacuously.
    """
    tasks = []
    try:
        tasks.append(asyncio.create_task(reaper.request_free(needed_mb)))
        await asyncio.wait_for(adapter.unload_started.wait(), 1.0)
        tasks.append(asyncio.create_task(reaper.request_free(needed_mb)))
        await _until(lambda: second_ready(tasks[1]), "the second eviction")
        assert reaper.is_unloading(victim) and not tasks[0].done()
        adapter.gate.set()
        return await asyncio.wait_for(asyncio.gather(*tasks), 2.0)
    finally:
        # On a failed assertion, do not leave evictions parked on the gate.
        adapter.gate.set()
        for task in tasks:
            if not task.done():
                task.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("victim", ["a/m", "a/m:2"])
async def test_flag_off_two_evictions_unload_the_same_model_twice(victim):
    # The old path, kept while the flag is off: documents the bug.
    adapter, reaper = _setup([victim], refuse=False)
    results = await _two_request_frees(
        adapter,
        reaper,
        lambda _: adapter.events.count(f"unload-start:{victim}") == 2,
        victim=victim,
    )
    assert adapter.force_unload_calls == [victim, victim]
    assert results == [True, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("victim", ["a/m", "a/m:2"])
async def test_two_concurrent_evictions_yield_one_unload(victim):
    adapter, reaper = _setup([victim], refuse=True)
    # The second eviction is refused and returns before the first unload ends.
    results = await _two_request_frees(
        adapter, reaper, lambda second: second.done(), victim=victim
    )
    assert adapter.force_unload_calls == [victim]
    # Only the eviction that unloaded the model is credited with it.
    assert results == [True, False]
    assert not reaper.is_unloading(victim)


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


async def _stale_second_eviction(adapter, reaper):
    """Eviction B lists a/m, eviction A then unloads a/m to completion, then B
    reaches a/m from its old snapshot. B is held in the adopted-guard await,
    which runs between its snapshot and its _unload call.
    """
    adapter.gate.set()
    hold, entered = asyncio.Event(), asyncio.Event()
    guard = reaper._adopted_guard_allows
    calls = []

    async def held_guard(model_id, seen, reason):
        calls.append(model_id)
        if len(calls) == 1:
            entered.set()
            await hold.wait()
        return await guard(model_id, seen, reason)

    reaper._adopted_guard_allows = held_guard
    second = asyncio.create_task(reaper.request_free(5000))
    try:
        await asyncio.wait_for(entered.wait(), 1.0)
        first = await asyncio.wait_for(reaper.request_free(5000), 1.0)
        # A's unload is over, not overlapping: the in-progress mark is gone.
        assert not reaper.is_unloading("a/m") and "a/m" not in adapter.loaded
        hold.set()
        return first, await asyncio.wait_for(second, 2.0)
    finally:
        hold.set()
        if not second.done():
            second.cancel()


@pytest.mark.asyncio
async def test_flag_off_stale_snapshot_unloads_again():
    # The old path, kept while the flag is off: documents gap (2).
    adapter, reaper = _setup(["a/m"], refuse=False)
    assert await _stale_second_eviction(adapter, reaper) == (True, True)
    assert adapter.force_unload_calls == ["a/m", "a/m"]


@pytest.mark.asyncio
async def test_stale_snapshot_victim_is_not_unloaded_again():
    adapter, reaper = _setup(["a/m"], refuse=True)
    assert await _stale_second_eviction(adapter, reaper) == (True, False)
    assert adapter.force_unload_calls == ["a/m"]
    assert not reaper.is_unloading("a/m")


@pytest.mark.asyncio
async def test_flag_off_unload_does_not_list_loaded():
    # Flag off, _unload goes straight to force_unload as on main: no residency
    # probe, so the adapter call sequence is unchanged, even for a model that
    # is no longer listed.
    adapter, reaper = _setup(["x/y"], refuse=False)
    adapter.gate.set()
    listed = []
    real_list = adapter.list_loaded

    async def counting_list():
        listed.append(1)
        return await real_list()

    adapter.list_loaded = counting_list
    await reaper._unload("a/m", reason="reaper:request-free")
    assert listed == []
    assert adapter.force_unload_calls == ["a/m"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resident, victim, unloads",
    [
        (["a/m"], "a/m", True),
        (["a/m:2"], "a/m", True),  # a base id covers its instances
        (["a/m"], "a/m:2", False),  # an instance id must be listed exactly
        ([], "a/m", False),  # empty or failed listing: skip
    ],
)
async def test_residency_recheck_with_flag_on(resident, victim, unloads):
    adapter, reaper = _setup(resident, refuse=True)
    adapter.gate.set()
    assert await reaper._unload(victim, reason="reaper:request-free") is unloads
    assert adapter.force_unload_calls == ([victim] if unloads else [])
    assert not reaper.is_unloading(victim)


@pytest.mark.asyncio
async def test_replace_after_an_eviction_started_is_refused():
    # Gap (1), eviction first: replace refuses on the held mark.
    adapter, reaper = _setup(["a/m"], refuse=True)
    eviction = asyncio.create_task(reaper.request_free(5000))
    await asyncio.wait_for(adapter.unload_started.wait(), 1.0)
    assert await asyncio.wait_for(reaper.unload_for_replace("a/m"), 1.0) is False
    adapter.gate.set()
    assert await asyncio.wait_for(eviction, 2.0) is True
    assert adapter.force_unload_calls == ["a/m"]


@pytest.mark.asyncio
async def test_eviction_while_replace_awaits_its_guard_is_refused():
    # Gap (1), replace first: its mark is taken before the adopted-guard await,
    # so an eviction in that window is refused and _unload(claimed=True) runs
    # with no other holder.
    adapter, reaper = _setup(["a/m"], refuse=True)
    adapter.gate.set()
    release, entered = asyncio.Event(), asyncio.Event()

    async def held_guard(model_id, seen, reason):
        if reason.startswith("broker:"):
            entered.set()
            await release.wait()
        return True

    reaper._adopted_guard_allows = held_guard
    replace = asyncio.create_task(reaper.unload_for_replace("a/m"))
    try:
        await asyncio.wait_for(entered.wait(), 1.0)
        assert await asyncio.wait_for(reaper.request_free(5000), 1.0) is False
        release.set()
        assert await asyncio.wait_for(replace, 2.0) is True
    finally:
        release.set()
        if not replace.done():
            replace.cancel()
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
