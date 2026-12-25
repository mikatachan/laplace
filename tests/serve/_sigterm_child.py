"""Child process for test_sigterm: laplaced via laplace_serve.__main__.run.

Usage: python -m tests.serve._sigterm_child CHUNKS INTERVAL_S

Serves a FakeAdapter-backed app on an ephemeral loopback port with an
in-process fake upstream that streams CHUNKS SSE frames, one every INTERVAL_S
(CHUNKS < 0: never ends). Prints "PORT <n>" once listening. Never touches LM
Studio or a live laplaced.
"""

from __future__ import annotations

import asyncio
import socket
import sys

from aiohttp import web

from laplace.broker import ContentionBroker
from laplace.reaper import Reaper
from laplace_serve.__main__ import run
from laplace_serve.app import build_app
from laplace_serve.config import LaplacedConfig
from tests.fakes import FakeAdapter

MODEL = "qwen/qwen3-coder-30b"


def _bound_socket() -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    return sock


def _upstream_app(chunks: int, interval_s: float) -> web.Application:
    async def handler(request: web.Request) -> web.StreamResponse:
        await request.read()
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        i = 0
        while chunks < 0 or i < chunks:
            await resp.write(b'data: {"i": %d}\n\n' % i)
            await asyncio.sleep(interval_s)
            i += 1
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    return app


def main() -> None:
    chunks, interval_s = int(sys.argv[1]), float(sys.argv[2])
    upstream_sock = _bound_socket()
    upstream_port = upstream_sock.getsockname()[1]
    serve_sock = _bound_socket()
    # Listen now so the parent's first connect queues in the backlog instead
    # of being refused while on_startup still runs.
    serve_sock.listen(128)

    config = LaplacedConfig(
        reaper_sweep=False,
        upstream=f"http://127.0.0.1:{upstream_port}",
        model_context={MODEL: 131072},
        model_footprint_mb={MODEL: 22000},
    )
    adapter = FakeAdapter()
    reaper = Reaper(adapter, delay_seconds=300.0)
    broker = ContentionBroker(adapter, reaper, budget_mb=90000)
    app = build_app(config, adapter=adapter, reaper=reaper, broker=broker)

    async def start_upstream(_app: web.Application) -> None:
        runner = web.AppRunner(_upstream_app(chunks, interval_s))
        await runner.setup()
        await web.SockSite(runner, upstream_sock).start()

    app.on_startup.insert(0, start_upstream)

    async def announce(_app: web.Application) -> None:
        print(f"PORT {serve_sock.getsockname()[1]}", flush=True)

    app.on_startup.append(announce)
    run(app, sock=serve_sock)


if __name__ == "__main__":
    main()
