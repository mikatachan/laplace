"""fail_unknown_model: a model with no cost and no catalog entry fails fast (card b8602c65)."""
from __future__ import annotations

import asyncio
import json
import logging
import time

import pytest
from aiohttp import web

from laplace.adapters import lmstudio
from laplace.broker import ContentionBroker
from laplace.reaper import Reaper
from laplace_serve.__main__ import build_components
from laplace_serve.config import LaplacedConfig
from tests.serve.harness import UpstreamState, make_harness
from tests.test_live_admission import COSTS, CTX, CostAdapter, Probe, _cost


class CatalogAdapter(CostAdapter):
    """CostAdapter whose catalog check returns scripted answers."""

    def __init__(self, *, absent, **kwargs):
        super().__init__(**kwargs)
        self.absent = list(absent)
        self.absent_calls = 0

    async def catalog_status(self, model_id):
        self.absent_calls += 1
        answer = self.absent.pop(0) if len(self.absent) > 1 else self.absent[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _broker(adapter, *, fail, timeout_s):
    return ContentionBroker(
        adapter,
        Reaper(adapter),
        headroom_mb=Probe(40000),
        timeout_s=timeout_s,
        fail_unknown_model=fail,
    )


@pytest.mark.asyncio
async def test_absent_model_fails_fast_with_flag(caplog):
    adapter = CatalogAdapter(costs=COSTS, absent=["absent"])
    broker = _broker(adapter, fail=True, timeout_s=30.0)
    start = time.monotonic()
    with caplog.at_level(logging.INFO, logger="laplace.broker"):
        decision = await broker.admit_sized("openai/gpt-oss-120b", 64000)
    assert decision == ("unknown-model", None)
    assert time.monotonic() - start < 1.0
    lines = [r.getMessage() for r in caplog.records if "load decision" in r.getMessage()]
    assert any(
        "model=openai/gpt-oss-120b" in line and "reason=unknown-model" in line for line in lines
    )
    assert not any("cost-unknown" in line for line in lines)
    assert broker._reserved == {}
    assert adapter.ensure_loaded_calls == []


@pytest.mark.asyncio
async def test_flag_off_keeps_queueing_until_timeout():
    adapter = CatalogAdapter(costs=COSTS, absent=["absent"])
    broker = _broker(adapter, fail=False, timeout_s=0.1)
    assert await broker.admit("openai/gpt-oss-120b", 64000) == "backpressure"
    assert adapter.absent_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["unknown", "present", None, RuntimeError("lms ls hung")])
async def test_unconfirmed_absence_still_queues_and_is_checked_once(answer):
    # A failed or inconclusive listing is "unknown", not "absent"; a model
    # listed without a size stays cost-unknown. Either way: one check per
    # admission, however many wakes follow.
    adapter = CatalogAdapter(costs=COSTS, absent=[answer])
    broker = _broker(adapter, fail=True, timeout_s=0.3)
    task = asyncio.create_task(broker.admit("openai/gpt-oss-120b", 64000))
    for _ in range(5):
        await asyncio.sleep(0.03)
        await broker.notify_freed()
    assert await task == "backpressure"
    assert adapter.absent_calls == 1


@pytest.mark.asyncio
async def test_known_model_never_consults_catalog_check():
    adapter = CatalogAdapter(costs=COSTS, absent=["absent"])
    broker = _broker(adapter, fail=True, timeout_s=0.1)
    assert await broker.admit("bot/c", CTX) == "admit"
    assert adapter.absent_calls == 0


@pytest.mark.asyncio
async def test_freshly_listed_model_is_priced_and_admitted_at_once():
    # The download finished between load_cost's cached miss and the fresh
    # listing: the listing finds it, so the same pass prices and admits it.
    class JustDownloaded(CatalogAdapter):
        async def catalog_status(self, model_id):
            self.absent_calls += 1
            self.costs["new/model"] = _cost(16000, 1000)
            return "present"

    adapter = JustDownloaded(costs=dict(COSTS), absent=["present"])
    broker = _broker(adapter, fail=True, timeout_s=30.0)
    start = time.monotonic()
    assert await broker.admit("new/model", CTX) == "admit"
    assert time.monotonic() - start < 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("wake_on_state_change", [False, True])
async def test_a_woken_unknown_model_passes_its_wake_on(wake_on_state_change):
    # max_concurrent=1: the missing-model request queues before it is priced.
    # One done() wakes it; it is rejected and must wake the next waiter, also
    # under wake_on_state_change (whose backstop is far beyond the wait below).
    adapter = CatalogAdapter(costs=COSTS, absent=["absent"])
    broker = ContentionBroker(
        adapter, Reaper(adapter), headroom_mb=Probe(40000), timeout_s=5.0,
        max_concurrent_lms=1, fail_unknown_model=True,
        wake_on_state_change=wake_on_state_change, backstop_s=60.0,
    )
    assert await broker.admit("bot/a", CTX) == "admit"
    missing = asyncio.create_task(broker.admit("missing/model", CTX, priority="interactive"))
    await asyncio.sleep(0.02)
    nxt = asyncio.create_task(broker.admit("bot/c", CTX, priority="dreaming"))
    await asyncio.sleep(0.02)
    assert adapter.absent_calls == 0
    await broker.done("bot/a")
    assert await asyncio.wait_for(missing, timeout=1.0) == "unknown-model"
    assert await asyncio.wait_for(nxt, timeout=1.0) == "admit"


@pytest.mark.asyncio
async def test_a_fresh_rejection_does_not_wake_a_queued_waiter():
    adapter = CatalogAdapter(costs=COSTS, absent=["absent"])
    broker = _broker(adapter, fail=True, timeout_s=30.0)
    fut = asyncio.get_running_loop().create_future()
    broker._waiters.append((0, 0, fut))
    assert await broker.admit("missing/model", CTX) == "unknown-model"
    assert not fut.done()


@pytest.mark.asyncio
async def test_catalog_check_runs_outside_the_broker_lock():
    # A slow listing must not stall other admissions.
    release = asyncio.Event()

    class Slow(CatalogAdapter):
        async def catalog_status(self, model_id):
            self.absent_calls += 1
            await release.wait()
            return "absent"

    adapter = Slow(costs=COSTS, absent=["absent"])
    broker = _broker(adapter, fail=True, timeout_s=30.0)
    slow = asyncio.create_task(broker.admit("missing/model", CTX))
    await asyncio.sleep(0.02)
    assert adapter.absent_calls == 1
    assert await asyncio.wait_for(broker.admit("bot/c", CTX), timeout=1.0) == "admit"
    release.set()
    assert await slow == "unknown-model"


# --- LMStudioAdapter.catalog_status -------------------------------------------

def _adapter_with_ls(rc, out, calls=None):
    adapter = lmstudio.LMStudioAdapter()

    async def run(args, timeout):
        if calls is not None:
            calls.append(args)
        assert args == ["ls", "--json"]
        if isinstance(out, Exception):
            raise out
        return rc, out, ""

    adapter._run = run
    return adapter


@pytest.mark.asyncio
async def test_catalog_status_absent_only_for_successful_listing_without_id():
    listing = json.dumps([{"modelKey": "txgsync/gpt-oss-120b-derestricted"}])
    assert await _adapter_with_ls(0, listing).catalog_status("openai/gpt-oss-120b") == "absent"


@pytest.mark.asyncio
@pytest.mark.parametrize("request_id", ["qwen/qwen3-coder-30b", "qwen/qwen3-coder-30b:2"])
async def test_catalog_status_present_for_listed_and_versioned_ids(request_id):
    listing = json.dumps([{"modelKey": "qwen/qwen3-coder-30b", "sizeBytes": 1}])
    assert await _adapter_with_ls(0, listing).catalog_status(request_id) == "present"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rc", "out"),
    [
        (1, ""),                       # lms failed
        (0, ""),                       # no output
        (0, "[]"),                     # empty catalog: suspicious, not proof
        (0, "not json"),
        (0, '{"modelKey": "x"}'),       # not a list
        (0, "[null]"),                 # not catalog entries
        (0, '[{"error": "boom"}]'),
        (0, '[{"modelKey": "a"}, 3]'),
        (0, asyncio.TimeoutError()),   # listing timed out
    ],
)
async def test_catalog_status_unknown_when_listing_is_not_conclusive(rc, out):
    assert await _adapter_with_ls(rc, out).catalog_status("openai/gpt-oss-120b") == "unknown"


@pytest.mark.asyncio
async def test_catalog_status_bypasses_negative_cache_and_caches_a_hit():
    calls = []
    listing = json.dumps([{"modelKey": "new/model", "sizeBytes": 2 * 1024 ** 3}])
    adapter = _adapter_with_ls(0, listing, calls)
    adapter._catalog_negative[adapter.base_id("new/model")] = time.monotonic() + 60
    assert await adapter.catalog_status("new/model") == "present"
    assert len(calls) == 1
    # The hit is cached, so pricing no longer reports cost-unknown.
    assert await adapter._catalog_entry("new/model") == {
        "modelKey": "new/model", "sizeBytes": 2 * 1024 ** 3,
    }
    assert len(calls) == 1


# --- config and HTTP ----------------------------------------------------------

@pytest.mark.asyncio
async def test_footprint_table_model_missing_from_catalog_is_not_rejected():
    adapter = lmstudio.LMStudioAdapter(footprint_overrides={"table/model": 1000})

    async def run(args, timeout):
        if args[0] == "ps":
            return 0, "[]", ""
        if args[0] == "ls":
            return 0, json.dumps([{"modelKey": "other/model", "sizeBytes": 1024}]), ""
        raise AssertionError(f"unexpected lms call {args}")

    adapter._run = run
    broker = ContentionBroker(
        adapter, Reaper(adapter), headroom_mb=Probe(40000), timeout_s=5.0,
        fail_unknown_model=True,
    )
    assert await broker.admit("table/model", 4096) == "admit"


def test_flag_without_live_admission_warns(caplog):
    with caplog.at_level(logging.WARNING, logger="laplace_serve.config"):
        LaplacedConfig.from_dict({"fail_unknown_model": True})
    assert any("needs live_memory_admission" in r.getMessage() for r in caplog.records)


def test_fail_unknown_model_flag_is_opt_in_validated_and_wired():
    assert LaplacedConfig().fail_unknown_model is False
    _, _, broker = build_components(LaplacedConfig())
    assert broker._fail_unknown_model is False
    _, _, broker = build_components(LaplacedConfig.from_dict({
        "live_memory_admission": True, "fail_unknown_model": True,
    }))
    assert broker._fail_unknown_model is True
    with pytest.raises(ValueError, match="fail_unknown_model"):
        LaplacedConfig.from_dict({"fail_unknown_model": "yes"})


@pytest.mark.asyncio
async def test_unknown_model_returns_404_naming_the_id_without_upstream_call():
    state = UpstreamState()
    adapter = lmstudio.LMStudioAdapter()

    async def run(args, timeout):
        if args[0] == "ps":
            return 0, "[]", ""
        if args[0] == "ls":
            return 0, json.dumps([{"modelKey": "other/model", "sizeBytes": 1024}]), ""
        raise AssertionError(f"unexpected lms call {args}")

    adapter._run = run

    async def chat(request):
        state.requests.append({"path": request.path})
        return web.json_response({"ok": True})

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", chat)
    reaper = Reaper(adapter)
    broker = ContentionBroker(
        adapter, reaper, headroom_mb=Probe(40000), timeout_s=30.0, fail_unknown_model=True
    )
    async with make_harness(
        upstream_app=upstream, upstream_state=state, adapter=adapter, reaper=reaper, broker=broker,
    ) as h:
        start = time.monotonic()
        resp = await h.client.post(
            "/hermes/v1/chat/completions",
            data=json.dumps({"model": "openai/gpt-oss-120b"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert resp.status == 404
        assert "openai/gpt-oss-120b" in (await resp.json())["error"]
        assert time.monotonic() - start < 5.0
    assert state.requests == []
