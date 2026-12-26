import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import laplace_serve.remote as remote
from laplace_serve.config import RemoteBackendConfig


class Content:
    def __init__(self, chunks):
        self.chunks = iter(chunks)

    async def read(self, _size):
        value = next(self.chunks, b'')
        if value is None:
            await asyncio.Event().wait()
        return value


class Response:
    def __init__(self, status, chunks, content_type='application/json'):
        self.status = status
        self.content = Content(chunks)
        self.headers = {'Content-Type': content_type}
        self.closed = False

    def close(self):
        self.closed = True


def backend_for(response):
    backend = remote.RemoteBackend('test', RemoteBackendConfig(url='http://example.invalid', probe_model='probe', auth_command=('stub',)), active=True)
    backend.state = 'UP'
    backend._credential = 'credential'
    backend._session = SimpleNamespace(request=AsyncMock(return_value=response))
    backend._refresh_credential = AsyncMock(return_value=True)
    return backend


def request():
    return SimpleNamespace(headers={}, method='POST', query_string='', query={})


@pytest.mark.asyncio
async def test_stalled_5xx_body_closes_promptly(monkeypatch):
    monkeypatch.setattr(remote, 'UPSTREAM_ERROR_TIMEOUT_S', 0.01, raising=False)
    response = Response(503, [None])
    backend = backend_for(response)
    result = await asyncio.wait_for(backend.forward(request(), '/', b'', 'm', False), 0.3)
    assert result.failure_reason == 'upstream-5xx'
    assert response.closed


@pytest.mark.asyncio
async def test_nonfallback_4xx_is_relayed(monkeypatch):
    response = Response(403, [b'{"error":"denied"}', b''])
    backend = backend_for(response)
    relay = AsyncMock(return_value='relayed')
    monkeypatch.setattr(remote, 'relay_after_commit', relay)
    result = await backend.forward(request(), '/', b'', 'm', False)
    assert result.response == 'relayed'
    assert not response.closed


@pytest.mark.asyncio
async def test_auth_failure_downs_host_for_other_models():
    response = Response(401, [b'{"error":"denied"}'])
    backend = backend_for(response)
    result = await backend.forward(request(), '/', b'', 'm', False)
    assert result.failure_reason == 'auth'
    assert (backend.state, backend.reason) == ('DOWN', 'auth')
    assert (await backend.forward(request(), '/', b'', 'other', False)).failure_reason == 'state:down'
    assert backend._session.request.await_count == 1


@pytest.mark.asyncio
async def test_queued_request_rechecks_model_health():
    response = Response(200, [b'{}', b''])
    backend = backend_for(response)
    await backend._slots.acquire()
    task = asyncio.create_task(backend.forward(request(), '/', b'', 'm', False))
    while not backend.queued:
        await asyncio.sleep(0)
    backend.record_request_failure('upstream-5xx', 'm')
    backend._slots.release()
    result = await task
    assert result.failure_reason == 'state:model-down'
    backend._session.request.assert_not_awaited()


@pytest.mark.asyncio
async def test_cr_only_sse_error_detected():
    response = Response(200, [b'data: {"error":"bad"}\r\r', None], 'text/event-stream')
    body, message = await asyncio.wait_for(remote._inspect_precommit_response(response, True), 0.3)
    assert message is True
    assert body.endswith(b'\r\r')


@pytest.mark.asyncio
async def test_inband_error_preserves_model_health():
    response = Response(200, [b'{"error":"bad"}', b''])
    backend = backend_for(response)
    result = await backend.forward(request(), '/', b'', 'm', False)
    assert result.failure_reason == 'upstream-inband-error'
    assert (backend.ensure_model('m').state, backend.ensure_model('m').reason) == ('UP', None)


@pytest.mark.asyncio
async def test_stream_json_error_is_not_reparsed_per_chunk(monkeypatch):
    decode = remote._first_json_value
    calls = 0
    def counted(body):
        nonlocal calls
        calls += 1
        return decode(body)
    monkeypatch.setattr(remote, '_first_json_value', counted)
    body = b'{"error":{"message":"bad"}}'
    response = Response(200, [bytes([b]) for b in body])
    _, message = await remote._inspect_precommit_response(response, True)
    assert message is True
    assert calls <= 1


@pytest.mark.asyncio
async def test_oversized_sse_is_not_reparsed_per_chunk(monkeypatch):
    parse = remote._first_sse_event
    calls = 0
    def counted(body):
        nonlocal calls
        calls += 1
        return parse(body)
    monkeypatch.setattr(remote, '_first_sse_event', counted)
    body = b'data: ' + b'x' * (remote.PRECOMMIT_EVENT_LIMIT + 1)
    response = Response(200, [body[i:i + 256] for i in range(0, len(body), 256)], 'text/event-stream')
    buffered, message = await remote._inspect_precommit_response(response, True)
    assert len(buffered) >= remote.PRECOMMIT_EVENT_LIMIT
    assert message is False
    assert calls <= 1


@pytest.mark.asyncio
async def test_stalled_sse_peek_times_out_and_downs_model(monkeypatch):
    monkeypatch.setattr(remote, 'FIRST_BYTE_TIMEOUT_S', 0.01)
    parse = remote._first_sse_event
    calls = 0
    def counted(body):
        nonlocal calls
        calls += 1
        return parse(body)
    monkeypatch.setattr(remote, '_first_sse_event', counted)
    response = Response(200, [b'd', b'a', b't', b'a', b':', None], 'text/event-stream')
    backend = backend_for(response)
    monkeypatch.setattr(remote, 'relay_after_commit', AsyncMock(return_value='relayed'))
    result = await backend.forward(request(), '/', b'', 'm', True)
    assert result.response == 'relayed'
    assert not response.closed
    assert backend.ensure_model('m').state == 'UP'
    assert calls <= 1


@pytest.mark.asyncio
async def test_malformed_stream_json_returns_without_second_read():
    response = Response(200, [b"{]", None])
    body, error = await asyncio.wait_for(
        remote._inspect_precommit_response(response, True), 0.3
    )
    assert body == b"{]"
    assert error is False


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 404, 429, 500, 503])
async def test_fallback_status_does_not_read_body(status):
    response = Response(status, [None])
    response.content.read = AsyncMock(side_effect=AssertionError("body read"))
    result = await backend_for(response).forward(request(), '/', b'', 'm', False)
    assert result.upstream_status == status
    assert response.closed
    response.content.read.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('stream,first', [(False, b'{"backend":'), (True, b'[')])
async def test_later_precommit_stall_relays_without_health_change(monkeypatch, stream, first):
    monkeypatch.setattr(remote, 'FIRST_BYTE_TIMEOUT_S', 0.03)
    response = Response(200, [first, None])
    backend = backend_for(response)
    relay = AsyncMock(return_value='relayed')
    monkeypatch.setattr(remote, 'relay_after_commit', relay)
    result = await backend.forward(request(), '/', b'', 'm', stream)
    assert result.response == 'relayed'
    assert relay.await_args.args[2] == first
    assert (backend.ensure_model('m').state, backend.ensure_model('m').reason) == ('UP', None)


@pytest.mark.asyncio
async def test_later_payload_error_relays_without_health_change(monkeypatch):
    import aiohttp
    response = Response(200, [])
    response.content.read = AsyncMock(side_effect=[b'{"backend":', aiohttp.ClientPayloadError('truncated')])
    backend = backend_for(response)
    relay = AsyncMock(return_value='relayed')
    monkeypatch.setattr(remote, 'relay_after_commit', relay)
    result = await backend.forward(request(), '/', b'', 'm', False)
    assert result.response == 'relayed'
    assert relay.await_args.args[2] == b'{"backend":'
    assert (backend.ensure_model('m').state, backend.ensure_model('m').reason) == ('UP', None)


@pytest.mark.asyncio
@pytest.mark.parametrize('stream', [False, True])
async def test_deep_json_under_limit_passes_through(monkeypatch, stream):
    body = b'[' * 2000 + b']' * 2000
    response = Response(200, [body, b''])
    backend = backend_for(response)
    relay = AsyncMock(return_value='relayed')
    monkeypatch.setattr(remote, 'relay_after_commit', relay)
    result = await backend.forward(request(), '/', b'', 'm', stream)
    assert result.response == 'relayed'
    assert relay.await_args.args[2] == body
    assert (backend.ensure_model('m').state, backend.ensure_model('m').reason) == ('UP', None)


@pytest.mark.asyncio
async def test_stream_json_error_before_partial_utf8():
    response = Response(200, [b'{"error":"x"}\n{"r":"\xc3'])
    body, error = await remote._inspect_precommit_response(response, True)
    assert body == b'{"error":"x"}\n{"r":"\xc3'
    assert error is True
