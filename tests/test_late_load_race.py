"""A load that lands after the startup adoption snapshot stays external (card 9d544e08).

On restart the old laplaced cancels an in-flight load after the shutdown
timeout, but LM Studio may still finish it. If it finishes after
adopt_resident ran, the new process never claims it. Accepted and documented
2026-12-25: such a model is not managed, not evictable for admission, and
is normally removed by the external-idle sweep. With no lastUsedTime from the
runtime that sweep never meets its streak; it then stays until a request for it
is admitted, duplicate reaping removes it, or laplaced restarts.
"""

from __future__ import annotations

import time

import pytest

from laplace.reaper import Reaper, _EXTERNAL_IDLE_SWEEPS, _EXTERNAL_IDLE_TTL
from tests.fakes import FakeAdapter, loaded_model

_GIB = 1024 ** 3
LATE, CONTROL, NO_TS = "late/finished-load", "other/external-load", "late/no-last-used"


def _resident(model_id: str, *, last_used_ms: float | None):
    return loaded_model(
        model_id, size_bytes=10 * _GIB, status="idle", queued=0, last_used_ms=last_used_ms
    )


@pytest.mark.asyncio
async def test_load_finishing_after_startup_snapshot_stays_external():
    adapter = FakeAdapter()
    reaper = Reaper(adapter, delay_seconds=300.0)
    assert reaper.adopt_resident(await adapter.list_loaded()) == []  # empty snapshot

    stale_ms = int(time.time() * 1000) - int((_EXTERNAL_IDLE_TTL + 60) * 1000)
    for model_id, last_used_ms in ((LATE, stale_ms), (CONTROL, stale_ms), (NO_TS, None)):
        adapter.loaded[model_id] = _resident(model_id, last_used_ms=last_used_ms)

    for model_id in (LATE, CONTROL, NO_TS):
        assert not reaper.is_managed(model_id)
        assert not reaper._is_adopted(model_id)
        assert reaper._is_external(model_id)
    # ...so admission cannot evict them to make room.
    assert reaper.evictable_models([LATE, CONTROL, NO_TS]) == []

    # Telemetry for the late load is indistinguishable from a genuine external
    # load: reaped only once the idle streak is met, not before.
    for sweep in range(1, _EXTERNAL_IDLE_SWEEPS):
        await reaper.sweep_loaded()
        assert adapter.force_unload_calls == [], f"reaped early on sweep {sweep}"
    await reaper.sweep_loaded()
    assert sorted(adapter.force_unload_calls) == sorted([LATE, CONTROL])

    # Boundary: with last_used_ms None the streak never starts, however many sweeps.
    for _ in range(_EXTERNAL_IDLE_SWEEPS * 5):
        await reaper.sweep_loaded()
    assert NO_TS in adapter.loaded
    assert NO_TS not in adapter.force_unload_calls
    assert reaper._ext_idle_sweeps[NO_TS] == 0


@pytest.mark.asyncio
async def test_admitted_request_for_late_model_marks_it_managed():
    adapter = FakeAdapter()
    reaper = Reaper(adapter, delay_seconds=300.0)
    reaper.adopt_resident(await adapter.list_loaded())
    adapter.loaded[LATE] = _resident(LATE, last_used_ms=None)
    assert reaper.evictable_models([LATE]) == []
    reaper.mark_managed(LATE)  # what govern() does on first touch (admission.py:138-140)
    assert reaper.is_managed(LATE)
    assert reaper.evictable_models([LATE]) == [LATE]
