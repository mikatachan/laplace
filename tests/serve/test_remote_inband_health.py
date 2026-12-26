import asyncio
import sys
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest
from aiohttp import web

import laplace_serve.remote as remote
from laplace_serve.app import FLEET
from laplace_serve.config import LaplacedConfig, RemoteBackendConfig
from tests.serve.harness import make_harness
from tests.serve.test_remote import _start
from tests.serve.test_remote_round2 import Response, backend_for, request


def health(backend, model="m"):
    model_health = backend.ensure_model(model)
    return (backend.state, backend.reason, backend.consecutive_successes,
            backend.consecutive_failures, model_health.state, model_health.reason,
            model_health.consecutive_failures)


async def idle_probe(_self, **_kwargs):
    await asyncio.Event().wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
async def test_repeated_inband_errors_preserve_health_and_retry_first_backend(monkeypatch, stream):
    monkeypatch.setattr(remote.RemoteBackend, "_probe_loop", idle_probe)
    calls = []

    async def first(_request):
        calls.append("first")
        if calls.count("first") <= 2:
            if stream:
                return web.Response(text='data: {"error":"bad"}\n\n', content_type="text/event-stream")
            return web.json_response({"error": "bad"})
        return web.json_response({"backend": "first"})

    async def second(_request):
        calls.append("second")
        return web.json_response({"backend": "second"})

    first_app = web.Application()
    first_app.router.add_post("/v1/chat/completions", first)
    server = await _start(first_app)
    second_app = web.Application()
    second_app.router.add_post("/v1/chat/completions", second)
    config = LaplacedConfig(reaper_sweep=False, backends={
        "first": RemoteBackendConfig(url=str(server.make_url("")).rstrip("/"), probe_model="probe", auth_command=(sys.executable, "-c", "print('stub')"))
    }, placement={"bot:m": ("first", "axis")})
    try:
        async with make_harness(upstream_app=second_app, config=config) as harness:
            backend = harness.client.app[FLEET].backends["first"]
            backend.state, backend.reason, backend.consecutive_successes = "UP", None, 1
            before = health(backend)
            for _ in range(2):
                response = await harness.client.post("/bot/v1/chat/completions", json={"model": "m", "stream": stream})
                assert (await response.json()) == {"backend": "second"}
                assert health(backend) == before == ("UP", None, 1, 0, "UP", None, 0)
            response = await harness.client.post("/bot/v1/chat/completions", json={"model": "m"})
            assert (await response.json()) == {"backend": "first"}
            assert calls == ["first", "second", "first", "second", "first"]
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_all_backends_inband_errors_preserve_health_and_retry(monkeypatch):
    monkeypatch.setattr(remote.RemoteBackend, "_probe_loop", idle_probe)
    calls = []
    valid = False

    async def respond(request):
        name = request.match_info["name"]
        calls.append(name)
        if valid:
            return web.json_response({"backend": name})
        return web.json_response({"error": "bad"})

    app = web.Application()
    app.router.add_post("/{name}/v1/chat/completions", respond)
    server = await _start(app)
    base = str(server.make_url("")).rstrip("/")
    config = LaplacedConfig(reaper_sweep=False, backends={
        name: RemoteBackendConfig(url=f"{base}/{name}", probe_model="probe", auth_command=(sys.executable, "-c", "print('stub')"))
        for name in ("first", "second")
    }, placement={"bot:m": ("first", "second")})
    try:
        async with make_harness(upstream_app=web.Application(), config=config) as harness:
            backends = harness.client.app[FLEET].backends
            for backend in backends.values():
                backend.state, backend.reason, backend.consecutive_successes = "UP", None, 1
            before = {name: health(backend) for name, backend in backends.items()}
            for _ in range(2):
                response = await harness.client.post("/bot/v1/chat/completions", json={"model": "m"})
                assert response.status == 502
                assert await response.json() == {"error": "no backend available"}
                assert {name: health(backend) for name, backend in backends.items()} == before
                assert all(value == ("UP", None, 1, 0, "UP", None, 0) for value in before.values())
            valid = True
            response = await harness.client.post("/bot/v1/chat/completions", json={"model": "m"})
            assert await response.json() == {"backend": "first"}
            assert calls == ["first", "second", "first", "second", "first"]
    finally:
        await server.close()


@pytest.mark.asyncio
async def test_inband_error_does_not_starve_probe_recovery():
    response = Response(200, [b'{"error":"bad"}'])
    backend = backend_for(response)
    backend.record_request_failure("upstream-5xx", "model-b")
    backend.record_probe_success()
    assert backend.consecutive_successes == 1
    assert backend.ensure_model("model-b").state == "DOWN"
    before = health(backend, "model-a")
    result = await backend.forward(request(), "/", b"", "model-a", False)
    assert result.failure_reason == "upstream-inband-error"
    assert response.closed
    assert health(backend, "model-a") == before
    assert backend.ensure_model("model-b").state == "DOWN"
    backend.record_probe_success()
    assert backend.consecutive_successes == 2
    assert backend.ensure_model("model-b").state == "UP"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["connect", "first-byte", "upstream-5xx"])
async def test_transport_and_http_failures_still_record_health(monkeypatch, kind):
    response = Response(503 if kind == "upstream-5xx" else 200, [None])
    backend = backend_for(response)
    backend.record_request_failure = Mock(wraps=backend.record_request_failure)
    if kind == "connect":
        backend._session.request = AsyncMock(side_effect=aiohttp.ClientConnectionError())
    if kind == "first-byte":
        monkeypatch.setattr(remote, "FIRST_BYTE_TIMEOUT_S", 0.01)
    result = await backend.forward(request(), "/", b"", "m", False)
    assert result.failure_reason == kind
    if kind == "connect":
        backend.record_request_failure.assert_called_once_with("connect", host_wide=True)
        assert backend.state == "DOWN"
        assert backend.consecutive_failures == 1
    else:
        backend.record_request_failure.assert_called_once_with(kind, "m")
        assert backend.state == "UP"
        assert backend.ensure_model("m").state == "DOWN"
        assert backend.ensure_model("m").consecutive_failures == 1
        assert response.closed
