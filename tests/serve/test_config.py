from __future__ import annotations

from pathlib import Path

import pytest

from laplace_serve.config import LaplacedConfig, missing_context_ids
from laplace_serve.__main__ import build_components


def test_defaults_match_plan():
    config = LaplacedConfig.from_dict({})
    assert config.port == 4242
    assert config.upstream == "http://127.0.0.1:1234"
    assert config.max_concurrent == 2
    assert config.default_context_length == 64000
    assert config.tier_for("hermes") == "interactive"
    assert config.tier_for("bot") == "interactive"
    assert config.tier_for("default") == "scheduled"


def test_budget_zero_means_auto():
    assert LaplacedConfig.from_dict({"budget_mb": 0}).budget_mb_or_none() is None
    assert LaplacedConfig.from_dict({"budget_mb": 87040}).budget_mb_or_none() == 87040


def test_full_toml_parses():
    data = {
        "bind": "127.0.0.1",
        "port": 4242,
        "upstream": "http://127.0.0.1:1234",
        "budget_mb": 0,
        "max_concurrent": 2,
        "admit_timeout_s": 120,
        "fail_open": True,
        "reaper_sweep": True,
        "sweep_interval_s": 60,
        "load_timeout_s": 300,
        "load_grace_s": 17,
        "keep_loaded": ["nomic-embed-text"],
        "default_context_length": 64000,
        "log_rotate_mb": 10,
        "log_backups": 5,
        "origins": {"hermes": "interactive", "openclaw": "interactive", "default": "scheduled"},
        "model_context": {"qwen3-next-80b-a3b-thinking": 131072, "text-embedding-nomic-embed-text-v1.5": 2048},
        "model_footprint_mb": {"qwen3-next-80b-a3b-thinking": 48000},
        "model_parallel": {"qwen3-next-80b-a3b-thinking": 1},
    }
    config = LaplacedConfig.from_dict(data)
    assert config.keep_loaded == ("nomic-embed-text",)
    assert config.model_context["qwen3-next-80b-a3b-thinking"] == 131072
    assert config.model_footprint_mb["qwen3-next-80b-a3b-thinking"] == 48000
    assert config.model_parallel["qwen3-next-80b-a3b-thinking"] == 1
    assert config.load_grace_s == 17


def test_install_template_embedder_context_resolves(tmp_path):
    script = (Path(__file__).resolve().parents[2] / "deploy" / "install-launchd.sh").read_text()
    toml_text = script.split("<<'TOML'\n", 1)[1].split("\nTOML\n", 1)[0]
    path = tmp_path / "laplaced.toml"
    path.write_text(toml_text)

    config = LaplacedConfig.from_toml_file(str(path))
    model = "text-embedding-nomic-embed-text-v1.5"

    assert config.canonical_model_id(model) == model
    assert config.model_context[config.canonical_model_id(model)] == 2048


def test_toml_loader_accepts_load_grace_s(tmp_path):
    path = tmp_path / "laplaced.toml"
    path.write_text("load_grace_s = 23\n")

    assert LaplacedConfig.from_toml_file(str(path)).load_grace_s == 23


def test_toml_loader_accepts_remote_backend_and_placement(tmp_path):
    path = tmp_path / "laplaced.toml"
    path.write_text(
        """
[backends.shinobi]
url = "http://127.0.0.1:1234/"
alt_urls = ["http://127.0.0.2:1234/"]
probe_model = "google/gemma-4-e4b"
auth_command = ["/bin/echo", "sentinel-key"]

[placement]
"bot:google/gemma-4-e4b" = ["shinobi", "axis"]
"""
    )

    config = LaplacedConfig.from_toml_file(str(path))

    assert config.backends["shinobi"].url == "http://127.0.0.1:1234"
    assert config.backends["shinobi"].alt_urls == ("http://127.0.0.2:1234",)
    assert config.backends["shinobi"].slots == 1
    assert config.backends["shinobi"].auth_command == ("/bin/echo", "sentinel-key")
    assert config.placement["bot:google/gemma-4-e4b"] == ("shinobi", "axis")


def test_auth_command_validation_does_not_echo_value():
    sentinel = "credential-sentinel-should-not-escape"
    with pytest.raises(ValueError) as caught:
        LaplacedConfig.from_dict(
            {
                "backends": {
                    "shinobi": {
                        "url": "http://127.0.0.1:1234",
                        "probe_model": "m",
                        "auth_command": [sentinel, 3],
                    }
                }
            }
        )
    assert sentinel not in str(caught.value)


def test_bad_tier_rejected():
    with pytest.raises(ValueError):
        LaplacedConfig.from_dict({"origins": {"hermes": "urgent"}})


def test_bad_footprint_type_rejected():
    with pytest.raises(ValueError):
        LaplacedConfig.from_dict({"model_footprint_mb": {"m": "lots"}})


def test_bad_parallel_rejected():
    with pytest.raises(ValueError, match="must be positive"):
        LaplacedConfig.from_dict({"model_parallel": {"m": 0}})


@pytest.mark.parametrize("value", [0, -1, "40960", 1.5, True])
def test_bad_kv_override_rejected_on_toml_load(tmp_path, value):
    path = tmp_path / "config.toml"
    import json
    path.write_text(f'[model_kv_bytes_per_token]\nm = {json.dumps(value)}\n')
    with pytest.raises(ValueError, match=r"\[model_kv_bytes_per_token\].*must be"):
        LaplacedConfig.from_toml_file(str(path))


def test_missing_context_ids_lists_gaps():
    config = LaplacedConfig.from_dict({"model_context": {"a": 4096, "b": 8192}})
    assert missing_context_ids(["a", "b", "c", "d"], config) == ["c", "d"]
    assert missing_context_ids(["a", "b"], config) == []


def test_canonical_model_id_resolves_unambiguous_bare_id():
    config = LaplacedConfig.from_dict(
        {"model_context": {"qwen/qwen3-coder-30b": 131072}}
    )

    assert config.canonical_model_id("qwen3-coder-30b") == "qwen/qwen3-coder-30b"


def test_canonical_model_id_preserves_ambiguous_bare_id():
    config = LaplacedConfig.from_dict(
        {"model_context": {"org-a/model": 4096, "org-b/model": 8192}}
    )

    assert config.canonical_model_id("model") == "model"


def test_canonical_model_id_warns_for_unconfigured_bare_id(caplog):
    config = LaplacedConfig.from_dict({"model_context": {"qwen/configured": 8192}})

    assert config.canonical_model_id("qwen3.6-27b-mlx") == "qwen3.6-27b-mlx"
    assert "unconfigured model id 'qwen3.6-27b-mlx'" in caplog.text


def test_canonical_model_id_warns_for_ambiguous_bare_id(caplog):
    config = LaplacedConfig.from_dict(
        {"model_context": {"a/model": 8192, "b/model": 16384}}
    )

    assert config.canonical_model_id("model") == "model"
    assert "ambiguous bare model id 'model'" in caplog.text


@pytest.mark.asyncio
async def test_footprint_overrides_plumb_to_adapter(monkeypatch):
    config = LaplacedConfig.from_dict(
        {"model_footprint_mb": {"qwen3-next-80b-a3b-thinking": 48000}}
    )
    adapter, _reaper, _broker = build_components(config)

    async def _boom(*_args, **_kwargs):
        raise AssertionError("override must short-circuit before any lms subprocess")

    monkeypatch.setattr(adapter, "_run", _boom)
    assert await adapter.footprint_mb("qwen3-next-80b-a3b-thinking") == 48000


def test_load_grace_default_and_override_reach_adapter():
    default, _, _ = build_components(LaplacedConfig.from_dict({}))
    assert default._load_grace_s == 90
    custom, _, _ = build_components(LaplacedConfig.from_dict({"load_grace_s": 17}))
    assert custom._load_grace_s == 17


def test_model_parallel_reaches_adapter_only_when_configured():
    default, _, _ = build_components(LaplacedConfig.from_dict({}))
    assert default._parallel_overrides == {}
    custom, _, _ = build_components(
        LaplacedConfig.from_dict({"model_parallel": {"org/model": 1}})
    )
    assert custom._parallel_overrides == {"org/model": 1}


def test_inflight_defaults_off():
    config = LaplacedConfig.from_dict({})
    assert config.inflight.origins == ()
    assert config.inflight.tail_chars == 400


def test_inflight_table_parses(tmp_path):
    path = tmp_path / "laplaced.toml"
    path.write_text('[inflight]\norigins = ["hermes"]\ntail_chars = 120\n')
    config = LaplacedConfig.from_toml_file(str(path))
    assert config.inflight.origins == ("hermes",)
    assert config.inflight.tail_chars == 120


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ("not-a-table", r"\[inflight\] must be a table"),
        ({"origins": "hermes"}, r"\[inflight\]\.origins must be a string list"),
        ({"origins": [""]}, r"\[inflight\]\.origins must be a string list"),
        ({"tail_chars": 0}, r"\[inflight\]\.tail_chars must be a positive integer"),
        ({"tail_chars": True}, r"\[inflight\]\.tail_chars must be a positive integer"),
        ({"tail": 10}, r"\[inflight\] has unknown keys \['tail'\]"),
    ],
)
def test_inflight_validation(table, message):
    with pytest.raises(ValueError, match=message):
        LaplacedConfig.from_dict({"inflight": table})


def test_runtime_overhead_defaults_to_empty():
    assert LaplacedConfig.from_dict({}).model_runtime_overhead == {}


def test_runtime_overhead_parsed_as_float():
    config = LaplacedConfig.from_dict({"model_runtime_overhead": {"a/m": 0.03, "b/m": 1}})
    assert config.model_runtime_overhead == {"a/m": 0.03, "b/m": 1.0}
    assert isinstance(config.model_runtime_overhead["b/m"], float)


@pytest.mark.parametrize("value", [-0.01, 1.01, 2, "0.05", True])
def test_bad_runtime_overhead_rejected_on_toml_load(tmp_path, value):
    path = tmp_path / "config.toml"
    import json
    path.write_text(f'[model_runtime_overhead]\nm = {json.dumps(value)}\n')
    with pytest.raises(ValueError, match=r"\[model_runtime_overhead\].*must be"):
        LaplacedConfig.from_toml_file(str(path))


def test_runtime_overhead_key_resolves_bare_canonical_id():
    config = LaplacedConfig.from_dict({"model_runtime_overhead": {"org/big-model": 0.03}})
    assert config.canonical_model_id("big-model") == "org/big-model"


@pytest.mark.parametrize("value", [False, 0, "", []])
def test_falsy_non_table_runtime_overhead_rejected(value):
    with pytest.raises(ValueError, match=r"\[model_runtime_overhead\] must be a table"):
        LaplacedConfig.from_dict({"model_runtime_overhead": value})


def test_bare_runtime_overhead_key_maps_to_unique_configured_key():
    config = LaplacedConfig.from_dict({
        "model_context": {"org/big": 8192},
        "model_runtime_overhead": {"big": 0.03, "unknown": 0.2},
    })
    assert config.model_runtime_overhead == {"org/big": 0.03, "unknown": 0.2}
    # Ambiguous bare key stays as written.
    ambiguous = LaplacedConfig.from_dict({
        "model_context": {"a/m": 8192, "b/m": 8192},
        "model_runtime_overhead": {"m": 0.03},
    })
    assert ambiguous.model_runtime_overhead == {"m": 0.03}


def test_bare_and_full_runtime_overhead_keys_conflict():
    with pytest.raises(ValueError, match=r"\[model_runtime_overhead\]"):
        LaplacedConfig.from_dict({
            "model_context": {"org/big": 8192},
            "model_runtime_overhead": {"big": 0.03, "org/big": 0.05},
        })
