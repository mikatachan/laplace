"""Daemon configuration: TOML load, dataclass model, startup validation."""

from __future__ import annotations

import logging
import math
import os
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields

from laplace.priority import from_legacy_string

log = logging.getLogger(__name__)

_DEFAULT_ORIGINS: dict[str, str] = {
    "hermes": "interactive",
    "openclaw": "interactive",
    "bot": "interactive",
    "default": "scheduled",
}

# The catch-all origin name used for bare /v1 traffic and for any origin whose
# path prefix has no explicit [origins] tier. Matches the ratified [origins]
# table key (the plan's D4 prose says "other"; the ratified config keys it
# "default", which is the source of truth).
DEFAULT_ORIGIN = "default"


@dataclass(frozen=True)
class RemoteBackendConfig:
    """Configuration for an OpenAI-compatible unmanaged backend."""

    url: str
    alt_urls: tuple[str, ...] = ()
    slots: int = 1
    probe_model: str = ""
    auth_command: tuple[str, ...] = ()


@dataclass(frozen=True)
class InflightConfig:
    """Opt-in in-flight progress records. Empty ``origins`` keeps it off."""

    origins: tuple[str, ...] = ()
    tail_chars: int = 400


@dataclass(frozen=True)
class LaplacedConfig:
    """Validated daemon configuration.

    Every field mirrors a key in ~/.laplace/laplaced.toml. ``budget_mb`` of 0
    means auto-detect (sysctl wired limit, 90112 MB fallback in the broker).
    """

    bind: str = "127.0.0.1"
    port: int = 4242
    upstream: str = "http://127.0.0.1:1234"
    governed_rest_auth: bool = False
    upstream_auth_command: tuple[str, ...] = ()
    budget_mb: int = 0
    # Opt-in: admit cold loads by KV-aware cost against live memory headroom
    # (vm_stat) instead of the static [model_footprint_mb] sum.
    live_memory_admission: bool = False
    # The measured purge shortfall was 4.57% (36002 MiB pool versus 34358 MiB
    # freed); 0.05 is the smallest margin that covers it in MiB.
    file_cache_reclaim_margin: float = 0.05
    # Opt-in, needs live_memory_admission: when the configured context does
    # not fit, load at the largest context that does, if it covers the job's
    # estimated need (prompt + output allowance).
    fit_context_admission: bool = False
    # Output allowance when a request sends no max_tokens. No existing setting
    # covered it; 8192 is a starting value, not a measurement.
    fit_context_min_output_tokens: int = 8192
    # Opt-in: a request with no max_tokens may use the model's whole configured window for output (need = configured context). The caller's own max_tokens always wins. Off keeps fit_context_min_output_tokens.
    fit_context_output_from_window: bool = False
    unlisted_model_max_context: bool = False
    # Origins that get fit_context_output_from_window even when the global flag
    # is off (e.g. ["hermes"]). Empty = only the global flag decides.
    fit_context_output_from_window_origins: tuple[str, ...] = ()
    # Opt-in, needs live_memory_admission: once per admission, evict idle
    # managed models even when their estimated credit is below the shortfall,
    # then decide again on measured headroom.
    measured_eviction: bool = False
    # Opt-in, needs fit_context_admission: when a request's context need costs
    # more than could ever be freed, serve it at the largest achievable context
    # instead of queueing until the admit timeout. Also replaces an idle,
    # smaller resident copy of the same model at once instead of waiting for
    # the reaper's idle unload.
    fit_context_best_effort: bool = False
    # Opt-in, needs live_memory_admission: a request for a model with no
    # catalog size and no footprint table entry gets an immediate 404 naming
    # the id when a fresh catalog listing succeeds without it, instead of
    # queueing as cost-unknown until admit_timeout_s.
    fail_unknown_model: bool = False
    # Opt-in: a queued request is woken once per broker state change (a
    # release, freed memory, an unload exit, an admit), never by another
    # queued request; the head of the queue re-evaluates every
    # waiter_backstop_s anyway. Off keeps the old wake, under which two
    # queued requests of one tier re-evaluate each other in a tight loop.
    wake_on_state_change: bool = False
    waiter_backstop_s: float = 5.0
    # Opt-in: a reaper unload skips a model another reaper unload is already
    # unloading (two evictions that picked the same idle model run one
    # `lms unload`, and only one is credited with the freed memory). Off keeps
    # the old path, which unloads the model a second time.
    refuse_double_unload: bool = False
    # Opt-in, needs fit_context_admission: estimate message text by per-word
    # token costs measured offline instead of one token per byte.
    fit_context_word_estimate: bool = False
    # Opt-in: end a queued admission when its client disconnects, so no load
    # or eviction runs for a caller that is gone.
    cancel_admission_on_disconnect: bool = False
    # Opt-in: at startup, claim every model already resident (except
    # keep_loaded) as managed, so models the previous laplaced process loaded
    # stay evictable after a restart instead of reading as external tenants.
    adopt_resident_on_start: bool = False
    max_concurrent: int = 2
    admit_timeout_s: float = 120.0
    fail_open: bool = True
    reaper_sweep: bool = True
    sweep_interval_s: float = 60.0
    load_timeout_s: float = 300.0
    load_grace_s: float = 90.0
    keep_loaded: tuple[str, ...] = ("nomic-embed-text",)
    default_context_length: int = 64000
    log_rotate_mb: int = 10
    log_backups: int = 5
    log_path: str = "~/.laplace/logs/laplaced.log"
    origins: Mapping[str, str] = field(default_factory=lambda: dict(_DEFAULT_ORIGINS))
    caller_verifiers: Mapping[str, str] = field(default_factory=dict)
    model_context: Mapping[str, int] = field(default_factory=dict)
    model_footprint_mb: Mapping[str, int] = field(default_factory=dict)
    model_parallel: Mapping[str, int] = field(default_factory=dict)
    model_kv_bytes_per_token: Mapping[str, int] = field(default_factory=dict)
    model_runtime_overhead: Mapping[str, float] = field(default_factory=dict)
    backends: Mapping[str, RemoteBackendConfig] = field(default_factory=dict)
    placement: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    inflight: InflightConfig = field(default_factory=InflightConfig)

    def budget_mb_or_none(self) -> int | None:
        """Broker budget: None triggers auto-detection, a positive value pins it."""
        return self.budget_mb if self.budget_mb and self.budget_mb > 0 else None

    def resolved_log_path(self) -> str:
        return os.path.expanduser(self.log_path)

    def tier_for(self, origin: str) -> str:
        return self.origins.get(origin) or self.origins.get(DEFAULT_ORIGIN) or "scheduled"

    def canonical_model_id(self, model_id: str | None) -> str | None:
        """Resolve an unambiguous bare request id to a configured LM Studio key.

        LM Studio reports catalog and resident identities as canonical keys such
        as ``qwen/qwen3-coder-30b`` while callers may send the bare trailing
        segment.  Do not guess when more than one configured key shares that
        segment: preserving the incoming id is safer than admitting a request
        against the wrong model.

        Callers must send the full LM Studio model id.  There is no prefix or
        alias matching: ``nomic-embed-text`` does not resolve to
        ``text-embedding-nomic-embed-text-v1.5`` and gets
        ``default_context_length`` instead of the configured context.
        """
        if not model_id:
            return model_id
        configured = (
            set(self.model_context)
            | set(self.model_footprint_mb)
            | set(self.model_parallel)
            | set(self.model_kv_bytes_per_token)
        )
        if model_id in configured:
            return model_id
        matches = [key for key in configured if key.rsplit("/", 1)[-1] == model_id]
        if len(matches) == 1:
            return matches[0]
        if matches:
            log.warning(
                "laplaced config: ambiguous bare model id %r matches %s; using it unchanged",
                model_id,
                sorted(matches),
            )
        else:
            log.warning(
                "laplaced config: unconfigured model id %r; using default context and unchanged id",
                model_id,
            )
        return model_id

    def validate_governed_rest_auth(self) -> None:
        """Reject incomplete opt-in auth configuration without exposing values."""
        if not self.governed_rest_auth:
            return
        if not self.upstream_auth_command or not all(
            isinstance(item, str) and item for item in self.upstream_auth_command
        ):
            raise ValueError(
                "laplaced config: governed_rest_auth requires upstream_auth_command argv"
            )
        expected = set(self.origins) - {DEFAULT_ORIGIN}
        configured = set(self.caller_verifiers)
        if configured != expected:
            raise ValueError(
                "laplaced config: governed_rest_auth requires exactly one caller verifier "
                "for each non-default origin"
            )
        from laplace_serve.auth import validate_verifier

        for verifier in self.caller_verifiers.values():
            validate_verifier(verifier)

    @classmethod
    def from_dict(cls, data: Mapping | None) -> "LaplacedConfig":
        raw = dict(data or {})

        if "governed_rest_auth" in raw and not isinstance(
            raw["governed_rest_auth"], bool
        ):
            raise ValueError("laplaced config: governed_rest_auth must be a boolean")
        if "live_memory_admission" in raw and not isinstance(
            raw["live_memory_admission"], bool
        ):
            raise ValueError("laplaced config: live_memory_admission must be a boolean")
        for flag in (
            "fit_context_admission",
            "fit_context_output_from_window",
            "unlisted_model_max_context",
            "measured_eviction",
            "fit_context_best_effort",
            "fail_unknown_model",
            "wake_on_state_change",
            "refuse_double_unload",
            "fit_context_word_estimate",
            "adopt_resident_on_start",
            "cancel_admission_on_disconnect",
        ):
            if flag in raw and not isinstance(raw[flag], bool):
                raise ValueError(f"laplaced config: {flag} must be a boolean")
        min_output = raw.get("fit_context_min_output_tokens", 8192)
        if isinstance(min_output, bool) or not isinstance(min_output, int) or min_output <= 0:
            raise ValueError(
                "laplaced config: fit_context_min_output_tokens must be a positive integer"
            )
        if raw.get("fail_unknown_model") and not raw.get("live_memory_admission"):
            log.warning(
                "laplaced config: fail_unknown_model needs live_memory_admission; "
                "it has no effect without it"
            )
        backstop = raw.get("waiter_backstop_s", 5.0)
        if (
            isinstance(backstop, bool)
            or not isinstance(backstop, (int, float))
            or not math.isfinite(backstop)
            or backstop <= 0
        ):
            raise ValueError("laplaced config: waiter_backstop_s must be a positive number")
        margin = raw.get("file_cache_reclaim_margin", 0.05)
        if (
            isinstance(margin, bool)
            or not isinstance(margin, (int, float))
            or not 0 <= margin <= 1
        ):
            raise ValueError(
                "laplaced config: file_cache_reclaim_margin must be between 0 and 1"
            )

        origins = dict(raw.pop("origins", None) or dict(_DEFAULT_ORIGINS))
        caller_verifiers = _coerce_string_map(
            raw.pop("caller_verifiers", None), "caller_verifiers"
        )
        model_context = _coerce_int_map(raw.pop("model_context", None), "model_context")
        model_footprint_mb = _coerce_int_map(
            raw.pop("model_footprint_mb", None), "model_footprint_mb"
        )
        model_parallel = _coerce_int_map(
            raw.pop("model_parallel", None), "model_parallel"
        )
        model_kv_bytes_per_token = _coerce_int_map(
            raw.pop("model_kv_bytes_per_token", None), "model_kv_bytes_per_token"
        )
        model_runtime_overhead = _coerce_fraction_map(
            raw.pop("model_runtime_overhead", None), "model_runtime_overhead"
        )
        backends = _coerce_backends(raw.pop("backends", None))
        placement = _coerce_placement(raw.pop("placement", None), backends)
        inflight = _coerce_inflight(raw.pop("inflight", None))
        for model_id, parallel in model_parallel.items():
            if parallel <= 0:
                raise ValueError(
                    f"laplaced config: [model_parallel] value for {model_id!r} "
                    f"must be positive, got {parallel!r}"
                )
        for model_id, value in model_kv_bytes_per_token.items():
            if value <= 0:
                raise ValueError(
                    f"laplaced config: [model_kv_bytes_per_token] value for {model_id!r} "
                    f"must be positive, got {value!r}"
                )

        for origin, tier in origins.items():
            try:
                from_legacy_string(tier)
            except (ValueError, AttributeError, TypeError):
                raise ValueError(
                    f"laplaced config: origin {origin!r} has invalid tier {tier!r}; "
                    "expected one of interactive/scheduled/dreaming"
                ) from None
        origins.setdefault("bot", "interactive")
        origins.setdefault(DEFAULT_ORIGIN, "scheduled")

        known = {f.name for f in fields(cls)}
        unknown = [key for key in raw if key not in known]
        if unknown:
            log.warning("laplaced config: ignoring unknown keys %s", sorted(unknown))
        kwargs = {key: value for key, value in raw.items() if key in known}
        if "keep_loaded" in kwargs and kwargs["keep_loaded"] is not None:
            kwargs["keep_loaded"] = tuple(kwargs["keep_loaded"])
        if "fit_context_output_from_window_origins" in kwargs:
            names = kwargs["fit_context_output_from_window_origins"]
            if not isinstance(names, (list, tuple)) or not all(
                isinstance(n, str) and n for n in names
            ):
                raise ValueError(
                    "laplaced config: fit_context_output_from_window_origins "
                    "must be a list of non-empty strings"
                )
            kwargs["fit_context_output_from_window_origins"] = tuple(names)
        if "upstream_auth_command" in kwargs:
            command = kwargs["upstream_auth_command"]
            if (
                not isinstance(command, (list, tuple))
                or not all(isinstance(item, str) and item for item in command)
            ):
                raise ValueError(
                    "laplaced config: upstream_auth_command must be an argv list"
                )
            kwargs["upstream_auth_command"] = tuple(command)

        config = cls(
            origins=origins,
            caller_verifiers=caller_verifiers,
            model_context=model_context,
            model_footprint_mb=model_footprint_mb,
            model_parallel=model_parallel,
            model_kv_bytes_per_token=model_kv_bytes_per_token,
            model_runtime_overhead=model_runtime_overhead,
            backends=backends,
            placement=placement,
            inflight=inflight,
            **kwargs,
        )
        config.validate_governed_rest_auth()
        return config

    @classmethod
    def from_toml_file(cls, path: str) -> "LaplacedConfig":
        with open(os.path.expanduser(path), "rb") as handle:
            data = tomllib.load(handle)
        return cls.from_dict(data)


def _coerce_int_map(value: Mapping | None, label: str) -> dict[str, int]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"laplaced config: [{label}] must be a table")
    result: dict[str, int] = {}
    for key, raw in value.items():
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(
                f"laplaced config: [{label}] value for {key!r} must be an integer, got {raw!r}"
            )
        result[str(key)] = raw
    return result


def _coerce_fraction_map(value: Mapping | None, label: str) -> dict[str, float]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"laplaced config: [{label}] must be a table")
    result: dict[str, float] = {}
    for key, raw in value.items():
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not 0 <= raw <= 1
        ):
            raise ValueError(
                f"laplaced config: [{label}] value for {key!r} "
                f"must be a number between 0 and 1, got {raw!r}"
            )
        result[str(key)] = float(raw)
    return result


def _coerce_string_map(value: Mapping | None, label: str) -> dict[str, str]:
    if not value:
        return {}
    if not isinstance(value, Mapping) or not all(
        isinstance(key, str) and key
        and isinstance(item, str) and item
        for key, item in value.items()
    ):
        raise ValueError(f"laplaced config: [{label}] must map strings to strings")
    return dict(value)


def _coerce_backends(value: Mapping | None) -> dict[str, RemoteBackendConfig]:
    if not value:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("laplaced config: [backends] must be a table")
    result: dict[str, RemoteBackendConfig] = {}
    for raw_name, raw_backend in value.items():
        name = str(raw_name)
        if name == "axis":
            raise ValueError("laplaced config: backend name 'axis' is reserved")
        if not isinstance(raw_backend, Mapping):
            raise ValueError(f"laplaced config: [backends.{name}] must be a table")
        unknown = set(raw_backend) - {
            "url", "alt_urls", "slots", "probe_model", "auth_command"
        }
        if unknown:
            raise ValueError(
                f"laplaced config: [backends.{name}] has unknown keys {sorted(unknown)}"
            )
        url = raw_backend.get("url")
        probe_model = raw_backend.get("probe_model")
        alt_urls = raw_backend.get("alt_urls", ())
        slots = raw_backend.get("slots", 1)
        auth_command = raw_backend.get("auth_command", ())
        if not isinstance(url, str) or not url:
            raise ValueError(f"laplaced config: [backends.{name}].url must be a string")
        if not isinstance(probe_model, str) or not probe_model:
            raise ValueError(
                f"laplaced config: [backends.{name}].probe_model must be a string"
            )
        if (
            not isinstance(alt_urls, (list, tuple))
            or not all(isinstance(item, str) and item for item in alt_urls)
        ):
            raise ValueError(
                f"laplaced config: [backends.{name}].alt_urls must be a string list"
            )
        if isinstance(slots, bool) or not isinstance(slots, int) or slots <= 0:
            raise ValueError(
                f"laplaced config: [backends.{name}].slots must be a positive integer"
            )
        if (
            not isinstance(auth_command, (list, tuple))
            or not auth_command
            or not all(isinstance(item, str) and item for item in auth_command)
        ):
            # Never include the command or its arguments in an exception.
            raise ValueError(
                f"laplaced config: [backends.{name}].auth_command must be a non-empty argv list"
            )
        result[name] = RemoteBackendConfig(
            url=url.rstrip("/"),
            alt_urls=tuple(item.rstrip("/") for item in alt_urls),
            slots=slots,
            probe_model=probe_model,
            auth_command=tuple(auth_command),
        )
    return result


def _coerce_placement(
    value: Mapping | None,
    backends: Mapping[str, RemoteBackendConfig],
) -> dict[str, tuple[str, ...]]:
    if not value:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("laplaced config: [placement] must be a table")
    result: dict[str, tuple[str, ...]] = {}
    for raw_key, raw_names in value.items():
        key = str(raw_key)
        if ":" not in key:
            raise ValueError(
                f"laplaced config: placement key {key!r} must be '<origin>:<model>'"
            )
        if (
            not isinstance(raw_names, (list, tuple))
            or not raw_names
            or not all(isinstance(name, str) and name for name in raw_names)
        ):
            raise ValueError(
                f"laplaced config: placement {key!r} must be a non-empty backend list"
            )
        missing = [name for name in raw_names if name != "axis" and name not in backends]
        if missing:
            raise ValueError(
                f"laplaced config: placement {key!r} names unknown backends {missing}"
            )
        result[key] = tuple(raw_names)
    return result


def _coerce_inflight(value: Mapping | None) -> InflightConfig:
    if value is None:
        return InflightConfig()
    if not isinstance(value, Mapping):
        raise ValueError("laplaced config: [inflight] must be a table")
    unknown = set(value) - {"origins", "tail_chars"}
    if unknown:
        raise ValueError(f"laplaced config: [inflight] has unknown keys {sorted(unknown)}")
    origins = value.get("origins", ())
    tail_chars = value.get("tail_chars", 400)
    if (
        not isinstance(origins, (list, tuple))
        or not all(isinstance(item, str) and item for item in origins)
    ):
        raise ValueError("laplaced config: [inflight].origins must be a string list")
    if isinstance(tail_chars, bool) or not isinstance(tail_chars, int) or tail_chars <= 0:
        raise ValueError("laplaced config: [inflight].tail_chars must be a positive integer")
    return InflightConfig(origins=tuple(origins), tail_chars=tail_chars)


def missing_context_ids(roster_ids: Iterable[str], config: LaplacedConfig) -> list[str]:
    """Roster model ids that have no [model_context] entry.

    Used by the roster-completeness check: a live ``lms ls`` roster is compared
    against the configured operating-context map so gaps are visible before a
    consumer cutover picks the fallback context length by accident.
    """
    mapped = set(config.model_context)
    return sorted({mid for mid in roster_ids if mid and mid not in mapped})
