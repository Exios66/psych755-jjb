"""Regression tests for the security maintenance pass.

- The Posit publish script must keep OAuth tokens in a per-user cache that only
  the owner can read, not in a fixed /tmp path that other users can read or plant.
- Guided JSON decoding must use the structured-outputs API of current vLLM and
  still work with releases that only have GuidedDecodingParams.
"""

from __future__ import annotations

import importlib.util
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
