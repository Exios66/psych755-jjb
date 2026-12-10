"""Regression tests for the security maintenance pass.

- The Posit publish script must keep OAuth tokens in a per-user cache that only
  the owner can read, not in a fixed /tmp path that other users can read or plant.
- Guided JSON decoding must use the structured-outputs API of current vLLM and
  still work with releases that only have GuidedDecodingParams.
"""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLISH_SCRIPT = REPO_ROOT / "scripts" / "publish_posit_jackjburleson.py"


def _load_publish(monkeypatch, cache_dir: Path):
    monkeypatch.setenv("POSIT_TOKEN_CACHE_DIR", str(cache_dir))
    spec = importlib.util.spec_from_file_location("publish_posit_under_test", PUBLISH_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_token_cache_is_private(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    publish = _load_publish(monkeypatch, cache)

    assert publish.TOKEN_PATH.parent == cache
    assert not str(publish.TOKEN_PATH).startswith("/tmp/posit")
    assert stat.S_IMODE(cache.stat().st_mode) == 0o700

    publish._write_private(publish.TOKEN_PATH, '{"access_token": "x"}')
    assert stat.S_IMODE(publish.TOKEN_PATH.stat().st_mode) == 0o600
    assert publish.TOKEN_PATH.read_text(encoding="utf-8") == '{"access_token": "x"}'


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="needs O_NOFOLLOW")
def test_token_cache_refuses_a_planted_symlink(tmp_path, monkeypatch):
    publish = _load_publish(monkeypatch, tmp_path / "cache")
    target = tmp_path / "elsewhere.json"
    target.write_text("untouched", encoding="utf-8")
    publish.TOKEN_PATH.symlink_to(target)

    with pytest.raises(OSError):
        publish._write_private(publish.TOKEN_PATH, "secret")
    assert target.read_text(encoding="utf-8") == "untouched"


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlinks and modes")
def test_token_cache_refuses_a_symlinked_directory(tmp_path, monkeypatch):
    real = tmp_path / "someone_elses_dir"
    real.mkdir(mode=0o755)
    link = tmp_path / "cache"
    link.symlink_to(real, target_is_directory=True)

    with pytest.raises(SystemExit, match="symlink"):
        _load_publish(monkeypatch, link)
    assert stat.S_IMODE(real.stat().st_mode) == 0o755  # not chmod-ed through the link


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlinks")
def test_token_cache_ignores_a_symlinked_token_file_on_read(tmp_path, monkeypatch):
    publish = _load_publish(monkeypatch, tmp_path / "cache")
    planted = tmp_path / "planted.json"
    planted.write_text('{"access_token": "planted"}', encoding="utf-8")
    publish.TOKEN_PATH.symlink_to(planted)
    for key in ("POSIT_CONNECT_CLOUD_ACCESS_TOKEN", "POSIT_CONNECT_CLOUD_REFRESH_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    used = []

    class DeviceFlow(Exception):
        pass

    def device_auth():
        raise DeviceFlow

    # With the planted file ignored there is no token, so load_tokens goes to
    # the device OAuth flow instead of calling the API with the planted token.
    monkeypatch.setattr(publish, "api", lambda method, path, token, *a, **k: used.append(token))
    monkeypatch.setattr(publish, "device_auth", device_auth)
    with pytest.raises(DeviceFlow):
        publish.load_tokens()
    assert used == []


def test_json_schema_follows_the_system_prompt():
    from ca_personas.personas import SYSTEM_PROMPT
    from ca_personas.transit_focus import TRANSIT_FOCUS_SYSTEM_PROMPT
    from inference.predict_vllm import (
        CA_JSON_SCHEMA,
        TRANSIT_JSON_SCHEMA,
        select_json_schema,
    )

    assert select_json_schema(SYSTEM_PROMPT) == ("ca", CA_JSON_SCHEMA)
    assert select_json_schema(TRANSIT_FOCUS_SYSTEM_PROMPT) == ("transit", TRANSIT_JSON_SCHEMA)
    assert select_json_schema("Answer in one word.") == ("none", None)
    assert select_json_schema(SYSTEM_PROMPT, "none") == ("none", None)
    assert select_json_schema("anything", "transit") == ("transit", TRANSIT_JSON_SCHEMA)
    with pytest.raises(ValueError):
        select_json_schema(SYSTEM_PROMPT, "bogus")


def test_transit_schema_matches_the_transit_prompt_and_parser():
    from ca_personas.transit_ca import Q26_ORDER
    from ca_personas.transit_focus import TRANSIT_FOCUS_SYSTEM_PROMPT
    from inference.predict_vllm import TRANSIT_JSON_SCHEMA

    props = TRANSIT_JSON_SCHEMA["properties"]
    for field in props:
        assert f'"{field}"' in TRANSIT_FOCUS_SYSTEM_PROMPT
    assert props["q26_days"]["enum"] == list(Q26_ORDER)
    for label in Q26_ORDER:
        assert f'"{label}"' in TRANSIT_FOCUS_SYSTEM_PROMPT


def _fake_vllm(monkeypatch, **classes):
    sampling = types.ModuleType("vllm.sampling_params")
    for name, cls in classes.items():
        setattr(sampling, name, cls)
    pkg = types.ModuleType("vllm")
    pkg.sampling_params = sampling
    monkeypatch.setitem(sys.modules, "vllm", pkg)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", sampling)


class _Params:
    def __init__(self, json):
        self.json = json


def test_guided_json_uses_structured_outputs_on_current_vllm(monkeypatch):
    from inference.predict_vllm import CA_JSON_SCHEMA, _structured_json_kwargs

    _fake_vllm(monkeypatch, StructuredOutputsParams=_Params)
    kwargs = _structured_json_kwargs(CA_JSON_SCHEMA)
    assert list(kwargs) == ["structured_outputs"]
    assert kwargs["structured_outputs"].json is CA_JSON_SCHEMA


def test_guided_json_falls_back_to_guided_decoding_on_older_vllm(monkeypatch):
    from inference.predict_vllm import CA_JSON_SCHEMA, _structured_json_kwargs

    _fake_vllm(monkeypatch, GuidedDecodingParams=_Params)
    kwargs = _structured_json_kwargs(CA_JSON_SCHEMA)
    assert list(kwargs) == ["guided_decoding"]


def test_guided_json_raises_import_error_without_either_api(monkeypatch):
    from inference.predict_vllm import CA_JSON_SCHEMA, _structured_json_kwargs

    _fake_vllm(monkeypatch)
    with pytest.raises(ImportError):
        _structured_json_kwargs(CA_JSON_SCHEMA)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_refresh_keeps_the_old_refresh_token_when_not_rotated(tmp_path, monkeypatch):
    publish = _load_publish(monkeypatch, tmp_path / "cache")
    for key in ("POSIT_CONNECT_CLOUD_ACCESS_TOKEN", "POSIT_CONNECT_CLOUD_REFRESH_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    publish._write_private(
        publish.TOKEN_PATH, '{"access_token": "expired", "refresh_token": "old-refresh"}'
    )

    def api(method, path, token, *a, **k):
        raise SystemExit("HTTP 401 Unauthorized")

    monkeypatch.setattr(publish, "api", api)
    monkeypatch.setattr(publish, "post_form", lambda url, data: {"access_token": "fresh"})

    access, refresh = publish.load_tokens()
    assert (access, refresh) == ("fresh", "old-refresh")
    cached = json.loads(publish.TOKEN_PATH.read_text(encoding="utf-8"))
    assert cached["refresh_token"] == "old-refresh"
