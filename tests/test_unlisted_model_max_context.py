import asyncio
import json
import logging

import pytest
from aiohttp import web

from laplace.adapters.lmstudio import LMStudioAdapter
from laplace_serve.config import LaplacedConfig
from tests.serve.harness import make_harness


def test_flag_config():
    assert not LaplacedConfig().unlisted_model_max_context
    assert LaplacedConfig.from_dict({"unlisted_model_max_context": True}).unlisted_model_max_context
    with pytest.raises(ValueError, match="unlisted_model_max_context"):
        LaplacedConfig.from_dict({"unlisted_model_max_context": "yes"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flag,listed,entry,expected",
    [
        (False, False, {"maxContextLength": 1048576}, 64000),
        (True, False, {"maxContextLength": 1048576, "contextLength": 4096}, 1048576),
        (True, False, {"contextLength": 4096}, 64000),
        (False, True, {"maxContextLength": 1048576}, 12345),
        (True, True, {"maxContextLength": 1048576}, 12345),
    ],
)
async def test_request_context_and_startup_warm(monkeypatch, flag, listed, entry, expected):
    import laplace_serve.app as app_mod

    adapter = LMStudioAdapter()
    calls = []

    async def run(args, timeout):
        calls.append(args)
        return 0, json.dumps([{"modelKey": "m", **entry}]), ""

    seen = []

    async def route(request, origin, tier, model, stream, ctx, body, need_ctx):
        seen.append((ctx, need_ctx))
        return web.json_response({"ok": True})

    monkeypatch.setattr(adapter, "_run", run)
    monkeypatch.setattr(app_mod, "_route", route)
    config = LaplacedConfig(reaper_sweep=False, unlisted_model_max_context=flag,
                            fit_context_admission=True, fit_context_output_from_window=True,
                            model_context={"m": 12345} if listed else {})
    async with make_harness(upstream_app=web.Application(), config=config, adapter=adapter) as h:
        if flag and not listed:
            await h.client.server.app[app_mod.CATALOG_WARM_TASK]
        if flag:
            assert await adapter.max_context_length("m") == entry.get("maxContextLength")
            assert len(calls) == 1
        resp = await h.client.post("/v1/completions", json={"model": "m", "prompt": "hi"})
        assert resp.status == 200
    assert seen[0][0] == expected
    assert seen[0][1] >= expected
    assert len(calls) == (1 if flag or listed else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_cache_miss_one_lookup_and_failure_fallback(monkeypatch, failure):
    import laplace_serve.app as app_mod

    adapter = LMStudioAdapter()
    calls = []

    async def run(args, timeout):
        calls.append(args)
        if len(calls) == 1:
            return 0, "[]", ""
        if failure:
            raise asyncio.TimeoutError()
        return 0, json.dumps([{"modelKey": "new", "maxContextLength": 262144}]), ""

    seen = []

    async def route(request, origin, tier, model, stream, ctx, body, need_ctx):
        seen.append(ctx)
        await adapter.load_cost(model, ctx)
        await adapter.load_cost(model, ctx)
        return web.json_response({"ok": True})

    monkeypatch.setattr(adapter, "_run", run)
    monkeypatch.setattr(app_mod, "_route", route)
    config = LaplacedConfig(reaper_sweep=False, unlisted_model_max_context=True)
    async with make_harness(upstream_app=web.Application(), config=config, adapter=adapter) as h:
        await h.client.server.app[app_mod.CATALOG_WARM_TASK]
        resp = await h.client.post("/v1/completions", json={"model": "new"})
        assert resp.status == 200
    assert seen == [64000 if failure else 262144]
    assert len(calls) == 2  # startup listing and one request lookup


@pytest.mark.asyncio
async def test_concurrent_requests_share_cold_lookup(monkeypatch):
    import laplace_serve.app as app_mod
    adapter = LMStudioAdapter()
    calls = []
    started, release = asyncio.Event(), asyncio.Event()

    async def run(args, timeout):
        calls.append(args)
        if len(calls) == 1:
            return 0, "[]", ""
        started.set()
        await release.wait()
        return 0, json.dumps([{"modelKey": "new", "maxContextLength": 262144}]), ""

    seen = []
    async def route(request, origin, tier, model, stream, ctx, body, need_ctx):
        seen.append(ctx)
        return web.json_response({})

    monkeypatch.setattr(adapter, "_run", run)
    monkeypatch.setattr(app_mod, "_route", route)
    cfg = LaplacedConfig(reaper_sweep=False, unlisted_model_max_context=True)
    async with make_harness(upstream_app=web.Application(), config=cfg, adapter=adapter) as h:
        await h.client.server.app[app_mod.CATALOG_WARM_TASK]
        requests = [asyncio.create_task(h.client.post("/v1/completions", json={"model": "new"})) for _ in range(5)]
        await started.wait()
        await asyncio.sleep(0.05)
        release.set()
        responses = await asyncio.gather(*requests)
        assert all(r.status == 200 for r in responses)
    assert len(calls) == 2
    assert seen == [262144] * 5


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_negative_cache_expires(monkeypatch, failure):
    import laplace.adapters.lmstudio as lmstudio
    adapter = LMStudioAdapter()
    adapter.warm_catalog = True
    calls = 0
    now = [100.0]
    monkeypatch.setattr(lmstudio.time, "monotonic", lambda: now[0])
    async def run(args, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            if failure:
                raise asyncio.TimeoutError()
            return 0, "[]", ""
        return 0, '[{"modelKey":"new","maxContextLength":262144}]', ""
    monkeypatch.setattr(adapter, "_run", run)
    assert await adapter.max_context_length("new") is None
    assert await adapter.max_context_length("new") is None
    assert calls == 1
    now[0] += lmstudio._CATALOG_NEGATIVE_TTL_S + 0.1
    assert await adapter.max_context_length("new") == 262144
    assert calls == 2


@pytest.mark.asyncio
async def test_flag_off_load_cost_retries_after_negative_ttl(monkeypatch):
    import laplace.adapters.lmstudio as lmstudio
    adapter = LMStudioAdapter()
    calls = []
    now = [100.0]
    monkeypatch.setattr(lmstudio.time, "monotonic", lambda: now[0])

    async def run(args, timeout):
        calls.append(args)
        if len(calls) == 1:
            raise asyncio.TimeoutError()
        return 0, json.dumps([{"modelKey": "m", "sizeBytes": 4 * 1024**3}]), ""

    monkeypatch.setattr(adapter, "_run", run)
    assert await adapter.load_cost("m", 8192) is None
    assert await adapter.load_cost("m", 8192) is None
    assert len(calls) == 1
    now[0] += lmstudio._CATALOG_NEGATIVE_TTL_S + 0.1
    assert await adapter.load_cost("m", 8192) is not None
    assert calls == [["ls", "--json"], ["ls", "--json"]]


@pytest.mark.asyncio
async def test_flag_off_concurrent_catalog_misses_share_fetch(monkeypatch):
    adapter = LMStudioAdapter()
    entered, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def run(args, timeout):
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        return 0, "[]", ""

    monkeypatch.setattr(adapter, "_run", run)
    tasks = [asyncio.create_task(adapter.load_cost("m", 8192)) for _ in range(2)]
    try:
        await asyncio.wait_for(entered.wait(), 1)
        await asyncio.sleep(0)
    finally:
        release.set()
        results = await asyncio.gather(*tasks)
    assert results == [None, None]
    assert calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["²", "9" * 5000])
async def test_invalid_context_never_returns_500(monkeypatch, value):
    import laplace_serve.app as app_mod
    adapter = LMStudioAdapter()
    async def run(args, timeout):
        return 0, json.dumps([{"modelKey": "m", "maxContextLength": value}]), ""
    seen = []
    async def route(request, origin, tier, model, stream, ctx, body, need_ctx):
        seen.append(ctx)
        return web.json_response({})
    monkeypatch.setattr(adapter, "_run", run)
    monkeypatch.setattr(app_mod, "_route", route)
    cfg = LaplacedConfig(reaper_sweep=False, unlisted_model_max_context=True)
    async with make_harness(upstream_app=web.Application(), config=cfg, adapter=adapter) as h:
        response = await h.client.post("/v1/completions", json={"model": "m"})
        assert response.status == 200
    assert seen == [64000]


@pytest.mark.asyncio
async def test_empty_config_warms_in_background_and_request_can_lookup(monkeypatch):
    import laplace_serve.app as app_mod
    adapter = LMStudioAdapter()
    entered, release = asyncio.Event(), asyncio.Event()
    calls = 0
    async def run(args, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await release.wait()
        return 0, '[{"modelKey":"m","maxContextLength":131072}]', ""
    async def route(request, origin, tier, model, stream, ctx, body, need_ctx):
        return web.json_response({"ctx": ctx})
    monkeypatch.setattr(adapter, "_run", run)
    monkeypatch.setattr(app_mod, "_route", route)
    cfg = LaplacedConfig(reaper_sweep=False, unlisted_model_max_context=True)
    async with make_harness(upstream_app=web.Application(), config=cfg, adapter=adapter) as h:
        await asyncio.wait_for(entered.wait(), 1)
        response = await asyncio.wait_for(h.client.post("/v1/completions", json={"model": "m"}), 1)
        assert (await response.json())["ctx"] == 131072
        assert calls == 2
        release.set()
        await h.client.server.app[app_mod.CATALOG_WARM_TASK]


@pytest.mark.asyncio
async def test_warm_cache_preserves_catalog_match_order_for_load_cost(monkeypatch):
    entries = [{"identifier": "target", "modelKey": "first", "sizeBytes": 1048576},
               {"modelKey": "target", "sizeBytes": 10485760}]
    async def run(args, timeout):
        return 0, json.dumps(entries), ""
    warm, cold = LMStudioAdapter(), LMStudioAdapter()
    monkeypatch.setattr(warm, "_run", run)
    monkeypatch.setattr(cold, "_run", run)
    warm.warm_catalog = True
    assert await warm.validate_model_ids({"target"})
    assert await warm.load_cost("target", 1024) == await cold.load_cost("target", 1024)


@pytest.mark.asyncio
@pytest.mark.parametrize("entries,query", [
    ([{"modelKey": "other", "identifier": "target:2"}], "target:7"),
    ([{"modelKey": "target:2"}], "target:7"),
    ([{"modelKey": "other", "path": "target:2"}], "target:7"),
    ([{"modelKey": "first", "path": "target:2"},
      {"modelKey": "target", "identifier": "target"}], "target:7"),
    ([{"modelKey": "other", "path": ""}], ""),
])
async def test_warm_cache_matches_cold_catalog_order(monkeypatch, entries, query):
    async def run(args, timeout):
        return 0, json.dumps(entries), ""

    warm, cold = LMStudioAdapter(), LMStudioAdapter()
    monkeypatch.setattr(warm, "_run", run)
    monkeypatch.setattr(cold, "_run", run)
    warm.warm_catalog = True
    assert await warm.validate_model_ids(set())
    assert await warm._catalog_entry(query) == await cold._catalog_entry(query) == entries[0]


@pytest.mark.asyncio
async def test_warm_retries_unavailable_catalog_without_unretrieved_exception(monkeypatch, caplog):
    import laplace_serve.app as app_mod

    adapter = LMStudioAdapter()
    calls = 0
    async def run(args, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            return 1, "", "unreachable"
        return 0, '[{"modelKey":"m","maxContextLength":131072}]', ""

    monkeypatch.setattr(adapter, "_run", run)
    monkeypatch.setattr(app_mod, "STARTUP_VALIDATION_RETRY_DELAYS", (0.0,))
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    exceptions = []
    loop.set_exception_handler(lambda loop, context: exceptions.append(context))
    try:
        cfg = LaplacedConfig(reaper_sweep=False, unlisted_model_max_context=True)
        with caplog.at_level(logging.WARNING):
            async with make_harness(upstream_app=web.Application(), config=cfg, adapter=adapter) as h:
                await asyncio.wait_for(h.client.app[app_mod.CATALOG_WARM_TASK], 1)
                assert await adapter.max_context_length("m") == 131072
            await asyncio.sleep(0)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "startup catalog warm-up failed" in warnings[0].message
        assert calls == 2
        assert not exceptions
    finally:
        loop.set_exception_handler(previous)


@pytest.mark.asyncio
async def test_warm_retry_cancelled_on_shutdown(monkeypatch):
    import laplace_serve.app as app_mod

    adapter = LMStudioAdapter()
    failed = asyncio.Event()
    async def run(args, timeout):
        failed.set()
        return 1, "", "unreachable"

    monkeypatch.setattr(adapter, "_run", run)
    monkeypatch.setattr(app_mod, "STARTUP_VALIDATION_RETRY_DELAYS", (3600.0,))
    cfg = LaplacedConfig(reaper_sweep=False, unlisted_model_max_context=True)
    async with make_harness(upstream_app=web.Application(), config=cfg, adapter=adapter) as h:
        task = h.client.app[app_mod.CATALOG_WARM_TASK]
        await asyncio.wait_for(failed.wait(), 1)
    assert task.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize(('contexts', 'expected'), [
    ({'pub/name:2': 111, 'pub/name': 222, 'name': 333, 'cat/alias': 444}, 111),
    ({'pub/name': 222, 'name': 333, 'cat/alias': 444}, 222),
    ({'name': 333, 'cat/alias': 444}, 333),
    ({'cat/alias': 444}, 444),
    ({'alias': 555}, 555),
    ({'cat/identifier': 666}, 666),
    ({'identifier': 777}, 777),
])
async def test_request_context_table_resolution(monkeypatch, contexts, expected):
    import laplace_serve.app as app_mod

    adapter = LMStudioAdapter()
    async def catalog(_):
        return {'modelKey': 'cat/alias:3', 'identifier': 'cat/identifier:4'}
    seen = []
    async def route(request, origin, tier, model, stream, ctx, body, need_ctx):
        seen.append(ctx)
        return web.json_response({})
    async def validate(_):
        return True
    monkeypatch.setattr(adapter, 'validate_model_ids', validate)
    monkeypatch.setattr(adapter, '_catalog_entry', catalog)
    monkeypatch.setattr(app_mod, '_route', route)
    config = LaplacedConfig(reaper_sweep=False, model_context=contexts)
    async with make_harness(upstream_app=web.Application(), config=config, adapter=adapter) as h:
        resp = await h.client.post('/v1/completions', json={'model': 'pub/name:2'})
        assert resp.status == 200
    assert seen == [expected]
