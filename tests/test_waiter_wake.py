"""wake_on_state_change: parked waiters are woken once per state change, never
by each other (card 8db14549)."""
from __future__ import annotations

import asyncio

import pytest

from laplace import broker as broker_module
from laplace.adapter import LoadCost
from laplace.broker import ContentionBroker
from laplace.reaper import Reaper
from laplace_serve.__main__ import build_components
from laplace_serve.config import LaplacedConfig
from tests.test_live_admission import COSTS, CTX, CostAdapter


class Headroom:
    """Live-headroom reading that can be changed mid-test; counts evaluations.

    ``on_call`` runs after the value for this call is read, so a change it
    makes is seen by the next evaluation only.
    """

    def __init__(self, value, on_call=None):
        self.value = value
        self.calls = 0
        self.on_call = on_call

    async def __call__(self):
        self.calls += 1
        value = self.value
        if self.on_call is not None:
            self.on_call(self)
        return value


def _broker(headroom, *, timeout_s=5.0, wake=True, backstop_s=60.0, adapter=None):
    adapter = adapter or CostAdapter(costs=COSTS)
    return ContentionBroker(
        adapter,
        Reaper(adapter),
        headroom_mb=headroom,
        timeout_s=timeout_s,
        max_concurrent_lms=8,
        wake_on_state_change=wake,
        backstop_s=backstop_s,
    )


async def _cancel(*tasks):
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [2, 4])
async def test_parked_same_tier_waiters_do_not_wake_each_other(n):
    # The bld-laplace-v1 probe: on main two waiters made 16220 evaluations in
    # 0.5 s with no external wake. Each waiter evaluates once, then sleeps.
    headroom = Headroom(0)
    broker = _broker(headroom)
    tasks = [asyncio.create_task(broker.admit("bot/c", CTX)) for _ in range(n)]
    await asyncio.sleep(0.5)
    assert headroom.calls == n
    assert len(broker._waiters) == n
    await _cancel(*tasks)


@pytest.mark.asyncio
async def test_flag_off_keeps_the_old_wake():
    # Documents what the flag changes: the old re-park wake still spins.
    headroom = Headroom(0)
    broker = _broker(headroom, wake=False)
    tasks = [asyncio.create_task(broker.admit("bot/c", CTX)) for _ in range(2)]
    await asyncio.sleep(0.2)
    assert headroom.calls > 100
    await _cancel(*tasks)


@pytest.mark.asyncio
async def test_one_state_change_reaches_a_fittable_waiter_behind_an_unfittable_head():
    # hermes/80b costs 53444 MB, bot/c 33984 MB. After the change only bot/c fits.
    headroom = Headroom(0)
    broker = _broker(headroom)
    head = asyncio.create_task(broker.admit("hermes/80b", CTX, priority="interactive"))
    await asyncio.sleep(0.01)
    tail = asyncio.create_task(broker.admit("bot/c", CTX, priority="dreaming"))
    await asyncio.sleep(0.05)
    assert headroom.calls == 2

    headroom.value = 40000
    await broker.notify_freed(40000)
    assert await asyncio.wait_for(tail, timeout=1.0) == "admit"
    await asyncio.sleep(0.05)
    assert not head.done()
    # head once (fails, passes the wake on), tail once (admits). tail's admit
    # adds a reservation, so the head gets one more look; then everyone sleeps.
    assert headroom.calls == 5
    await asyncio.sleep(0.2)
    assert headroom.calls == 5
    await _cancel(head)


@pytest.mark.asyncio
async def test_state_change_during_an_evaluation_is_not_lost():
    # The reaper's unload exit (wake_waiter, no lock) fires while the only
    # waiter is mid-evaluation: it must evaluate again instead of parking
    # until the timeout.
    broker = None

    def unload_finishes(h):
        if h.calls == 1:
            broker.wake_waiter()
            h.value = 40000

    headroom = Headroom(0, on_call=unload_finishes)
    broker = _broker(headroom, timeout_s=2.0)
    task = asyncio.create_task(broker.admit("bot/c", CTX))
    assert await asyncio.wait_for(task, timeout=1.0) == "admit"
    assert headroom.calls == 2


@pytest.mark.asyncio
async def test_admit_lets_a_same_model_waiter_ride_the_pending_load():
    # Y fails on memory and parks. X then admits the same model at a context
    # that covers Y's; Y rides X's pending load with no done().
    class Fixed(CostAdapter):
        async def load_cost(self, model_id, context_length):
            return LoadCost(20000, context_length // 10, 0, context_length, 1, ())

    headroom = Headroom(10000)
    broker = _broker(headroom, adapter=Fixed(costs={}))
    y = asyncio.create_task(broker.admit("big/m", 65536, priority="dreaming"))
    await asyncio.sleep(0.05)
    assert not y.done()
    headroom.value = 40000
    x = await broker.admit("big/m", 131072, priority="interactive")
    assert x == "admit"
    assert await asyncio.wait_for(y, timeout=1.0) == "admit"


@pytest.mark.asyncio
async def test_expired_head_passes_its_wake_to_a_fittable_lower_waiter():
    # H's deadline has passed by the time it is woken; L must still be
    # evaluated on the same done().
    headroom = Headroom(0)
    broker = _broker(headroom, timeout_s=0.3)
    head = asyncio.create_task(broker.admit("hermes/80b", CTX, priority="interactive"))
    await asyncio.sleep(0.01)
    lower = asyncio.create_task(
        broker.admit("bot/c", CTX, priority="dreaming", timeout_s=5.0)
    )
    await asyncio.sleep(0.05)
    assert broker._waiters
    # Wake H after its deadline, before its own timer fires: hold the loop.
    loop = asyncio.get_running_loop()
    end = loop.time() + 0.3
    while loop.time() < end:
        pass
    headroom.value = 40000
    await broker.done("bot/a")
    assert await asyncio.wait_for(head, timeout=1.0) == "backpressure"
    assert await asyncio.wait_for(lower, timeout=1.0) == "admit"


@pytest.mark.asyncio
async def test_abandon_with_no_state_change_costs_no_extra_evaluations(monkeypatch):
    monkeypatch.setattr(broker_module, "ABANDON_POLL_S", 0.01)
    headroom = Headroom(0)
    broker = _broker(headroom)
    gone = False
    first = asyncio.create_task(broker.admit("bot/c", CTX, abandoned=lambda: gone))
    second = asyncio.create_task(broker.admit("bot/c", CTX))
    await asyncio.sleep(0.05)
    assert headroom.calls == 2
    gone = True
    assert await asyncio.wait_for(first, timeout=1.0) == "abandoned"
    await asyncio.sleep(0.1)
    assert headroom.calls == 2
    assert not second.done()
    await _cancel(second)


@pytest.mark.asyncio
async def test_abandon_by_the_baton_holder_still_reaches_the_next_waiter(monkeypatch):
    monkeypatch.setattr(broker_module, "ABANDON_POLL_S", 0.01)
    headroom = Headroom(0)
    broker = _broker(headroom)
    gone = False
    head = asyncio.create_task(
        broker.admit("bot/c", CTX, priority="interactive", abandoned=lambda: gone)
    )
    await asyncio.sleep(0.01)
    lower = asyncio.create_task(broker.admit("bot/c", CTX, priority="dreaming"))
    await asyncio.sleep(0.05)
    headroom.value = 40000
    gone = True
    await broker.done("bot/a")  # wakes the head, which is gone
    assert await asyncio.wait_for(head, timeout=1.0) == "abandoned"
    assert await asyncio.wait_for(lower, timeout=1.0) == "admit"


@pytest.mark.asyncio
async def test_backstop_lets_the_head_see_a_change_no_event_reported():
    # Memory freed outside laplace raises no broker event.
    headroom = Headroom(0)
    broker = _broker(headroom, backstop_s=0.1)
    head = asyncio.create_task(broker.admit("bot/c", CTX, priority="interactive"))
    await asyncio.sleep(0.01)
    other = asyncio.create_task(broker.admit("hermes/80b", CTX, priority="dreaming"))
    await asyncio.sleep(0.05)
    assert headroom.calls == 2
    headroom.value = 40000
    assert await asyncio.wait_for(head, timeout=1.0) == "admit"
    await _cancel(other)


@pytest.mark.asyncio
async def test_backstop_wakes_only_the_head_at_a_bounded_rate():
    headroom = Headroom(0)
    broker = _broker(headroom, backstop_s=0.1)
    tasks = [asyncio.create_task(broker.admit("bot/c", CTX)) for _ in range(3)]
    await asyncio.sleep(0.55)
    # 3 first evaluations, then one head re-evaluation per backstop interval.
    assert 3 + 3 <= headroom.calls <= 3 + 6
    await _cancel(*tasks)


@pytest.mark.asyncio
async def test_done_wakes_a_waiter_that_already_evaluated():
    headroom = Headroom(0)
    broker = _broker(headroom)
    task = asyncio.create_task(broker.admit("bot/c", CTX))
    await asyncio.sleep(0.05)
    assert headroom.calls == 1
    headroom.value = 40000
    await broker.done("bot/a")
    assert await asyncio.wait_for(task, timeout=1.0) == "admit"


@pytest.mark.asyncio
async def test_cancelled_waiter_leaves_the_heap_and_wakes_skip_it():
    headroom = Headroom(0)
    broker = _broker(headroom)
    dead = asyncio.create_task(broker.admit("bot/c", CTX, priority="interactive"))
    await asyncio.sleep(0.01)
    live = asyncio.create_task(broker.admit("bot/c", CTX, priority="dreaming"))
    await asyncio.sleep(0.05)
    await _cancel(dead)
    assert len(broker._waiters) == 1
    headroom.value = 40000
    broker.wake_waiter()
    assert await asyncio.wait_for(live, timeout=1.0) == "admit"


@pytest.mark.asyncio
async def test_timeout_still_ends_in_backpressure():
    headroom = Headroom(0)
    broker = _broker(headroom, timeout_s=0.1)
    assert await broker.admit("bot/c", CTX) == "backpressure"
    assert broker._waiters == []


def test_flag_is_opt_in_validated_and_wired():
    assert LaplacedConfig().wake_on_state_change is False
    _, _, broker = build_components(LaplacedConfig())
    assert broker._wake_gen is False
    _, _, broker = build_components(LaplacedConfig.from_dict({
        "live_memory_admission": True, "wake_on_state_change": True, "waiter_backstop_s": 2.5,
    }))
    assert broker._wake_gen is True and broker._backstop_s == 2.5
    with pytest.raises(ValueError, match="wake_on_state_change"):
        LaplacedConfig.from_dict({"wake_on_state_change": "yes"})
    with pytest.raises(ValueError, match="waiter_backstop_s"):
        LaplacedConfig.from_dict({"waiter_backstop_s": 0})


@pytest.mark.asyncio
async def test_change_during_a_no_evict_pass_allows_eviction_again(monkeypatch):
    # Pass 1 evicts; pass 2 runs with eviction off and a state change lands
    # during it; pass 3 must be allowed to evict again (Gemini r1 finding 1).
    headroom = Headroom(0)
    broker = _broker(headroom)
    seen = []

    async def scripted(model_id, priority, *, allow_evict=True, **kwargs):
        seen.append(allow_evict)
        if len(seen) == 1:
            return ("evict", 100, priority)
        if len(seen) == 2:
            broker.wake_waiter()
            return None
        return "admit" if allow_evict else None

    async def no_free(*args, **kwargs):
        return None

    monkeypatch.setattr(broker, "_try_admit", scripted)
    monkeypatch.setattr(broker._reaper, "request_free", no_free)
    assert await asyncio.wait_for(broker.admit("bot/c", CTX), timeout=1.0) == "admit"
    assert seen == [True, False, True]


@pytest.mark.asyncio
async def test_waiter_cancelled_after_its_wake_passes_the_wake_on():
    headroom = Headroom(0)
    broker = _broker(headroom)
    first = asyncio.create_task(broker.admit("bot/c", CTX, priority="interactive"))
    await asyncio.sleep(0.01)
    second = asyncio.create_task(broker.admit("bot/c", CTX, priority="dreaming"))
    await asyncio.sleep(0.05)
    headroom.value = 40000
    broker.wake_waiter()  # the wake lands on first...
    first.cancel()        # ...which is cancelled before it can use it
    await asyncio.gather(first, return_exceptions=True)
    assert await asyncio.wait_for(second, timeout=1.0) == "admit"


def test_backstop_must_be_finite():
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="waiter_backstop_s"):
            LaplacedConfig.from_dict({"waiter_backstop_s": bad})
