import asyncio
import json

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
        resp = await h.client.post("/v1/completions", json={"model": "new"})
        assert resp.status == 200
    assert seen == [64000 if failure else 262144]
    assert len(calls) == 2  # startup listing and one request lookup
