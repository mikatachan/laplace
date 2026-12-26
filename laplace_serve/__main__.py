"""Entry point: python -m laplace_serve --config PATH."""

from __future__ import annotations

import argparse
import logging
import os
from logging.handlers import RotatingFileHandler

from aiohttp import web

from laplace.adapters.lmstudio import LMStudioAdapter
from laplace.broker import ContentionBroker
from laplace.memory import VmStatHeadroom
from laplace.reaper import Reaper

from laplace_serve.app import build_app
from laplace_serve.config import LaplacedConfig

log = logging.getLogger(__name__)

# launchd SIGKILLs the job 5 s after SIGTERM (launchctl print: exit timeout = 5).
# aiohttp's default shutdown_timeout of 60 s waits for in-flight requests past
# that, so every kickstart ended in SIGKILL with cleanup unrun (card dad0389f).
# Shut down inside the window instead; long requests are cut either way.
# aiohttp spends the timeout twice per connection (RequestHandler.shutdown:
# wait for the handler, then cancel and wait again), so the worst case is
# 2 x SHUTDOWN_TIMEOUT_S: 3.0 measured 6.0 s against a never-ending stream
# (tests/serve/test_sigterm.py). 2.0 keeps the worst case near 4 s.
SHUTDOWN_TIMEOUT_S = 2.0


def build_components(
    config: LaplacedConfig,
) -> tuple[LMStudioAdapter, Reaper, ContentionBroker]:
    """Wire adapter -> reaper -> broker from config.

    Footprint overrides and load timeout flow into the adapter; keep-loaded set
    into the reaper; budget, concurrency cap, and admit timeout into the broker.
    """
    adapter = LMStudioAdapter(
        load_timeout_s=config.load_timeout_s,
        load_grace_s=config.load_grace_s,
        footprint_overrides=dict(config.model_footprint_mb) or None,
        parallel_overrides=dict(config.model_parallel) or None,
        kv_bytes_per_token_overrides=dict(config.model_kv_bytes_per_token) or None,
        runtime_overhead_overrides=dict(config.model_runtime_overhead) or None,
    )
    reaper = Reaper(
        adapter,
        keep_loaded=set(config.keep_loaded),
        refuse_double_unload=config.refuse_double_unload,
    )
    broker = ContentionBroker(
        adapter,
        reaper,
        budget_mb=config.budget_mb_or_none(),
        timeout_s=config.admit_timeout_s,
        max_concurrent_lms=config.max_concurrent,
        headroom_mb=(
            VmStatHeadroom(file_cache_reclaim_margin=config.file_cache_reclaim_margin)
            if config.live_memory_admission
            else None
        ),
        fit_context=config.fit_context_admission,
        measured_eviction=config.measured_eviction,
        best_effort=config.fit_context_best_effort,
        fail_unknown_model=config.fail_unknown_model,
        wake_on_state_change=config.wake_on_state_change,
        backstop_s=config.waiter_backstop_s,
    )
    return adapter, reaper, broker


def _configure_logging(config: LaplacedConfig) -> None:
    path = config.resolved_log_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    handler = RotatingFileHandler(
        path,
        maxBytes=config.log_rotate_mb * 1024 * 1024,
        backupCount=config.log_backups,
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="laplace_serve")
    parser.add_argument(
        "--config",
        default=os.path.expanduser("~/.laplace/laplaced.toml"),
        help="path to laplaced.toml",
    )
    args = parser.parse_args(argv)

    config = LaplacedConfig.from_toml_file(args.config)
    _configure_logging(config)

    adapter, reaper, broker = build_components(config)
    app = build_app(config, adapter=adapter, reaper=reaper, broker=broker)

    log.info(
        "laplaced starting on %s:%s -> upstream %s", config.bind, config.port, config.upstream
    )
    run(app, host=config.bind, port=config.port)


def run(app: web.Application, **bind) -> None:
    """Serve until SIGTERM/SIGINT; shutdown takes at most 2 x SHUTDOWN_TIMEOUT_S.

    ``bind`` is host/port (or sock) for web.run_app. Split out of main so the
    SIGTERM subprocess test runs the production shutdown path.
    """
    web.run_app(app, print=None, shutdown_timeout=SHUTDOWN_TIMEOUT_S, **bind)


if __name__ == "__main__":
    main()
