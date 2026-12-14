"""Provider transport tests: the HTTP boundary is faked, no network."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from epy_agent import __version__, complete, list_models
from epy_agent._config import _loader
from epy_agent._providers import base

Reply = tuple[int, dict[str, str], bytes]


def _fake_http(
    monkeypatch: pytest.MonkeyPatch, replies: list[Reply]
) -> list[dict[str, Any]]:
    """Replace the single HTTP round trip and record what was sent."""
    sent: list[dict[str, Any]] = []
    queue = list(replies)

    def fake(
        url: str,
        *,
        method: str,
        body: bytes | None,
        headers: dict[str, str],
        timeout_s: float,
        connect_timeout_s: float,
    ) -> Reply:
        sent.append(
            {
                "url": url,
                "method": method,
                "timeout_s": timeout_s,
                "connect_timeout_s": connect_timeout_s,
            }
        )
        return queue.pop(0)

    monkeypatch.setattr(base, "_http_request", fake)
    return sent


def _json(payload: dict[str, Any]) -> Reply:
    return 200, {}, json.dumps(payload).encode("utf-8")


def test_complete_reads_the_bundled_transport_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = _fake_http(
        monkeypatch, [_json({"message": {"content": "hola"}})]
    )
    answer = complete("ollama", "local-model", "system", "user")
    transport = _loader.load_settings("provider_transport")
    assert answer == "hola"
    assert sent[0]["timeout_s"] == transport["timeout_s"]
    assert sent[0]["connect_timeout_s"] == transport["connect_timeout_s"]


def test_list_models_reads_the_bundled_transport_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = _fake_http(
        monkeypatch, [_json({"models": [{"name": "m1"}, {"name": "m2"}]})]
    )
    assert list_models("ollama") == ["m1", "m2"]
    assert sent[0]["method"] == "GET"


def test_a_transient_failure_is_retried_with_the_declared_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []
    monkeypatch.setattr(base.time, "sleep", waits.append)
    attempts = _loader.load_settings("provider_transport")["retry_attempts"]
    replies: list[Reply] = [(503, {}, b"busy")] * (attempts - 1)
    replies.append(_json({"message": {"content": "ok"}}))
    sent = _fake_http(monkeypatch, replies)
    assert complete("ollama", "local-model", "s", "u") == "ok"
    assert len(sent) == attempts
    assert len(waits) == attempts - 1


def test_a_missing_transport_catalog_fails_loudly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(_loader, "get_config_dir", lambda: tmp_path)
    with pytest.raises(FileNotFoundError, match="provider_transport"):
        _loader.load_settings("provider_transport")


def test_a_transport_catalog_missing_a_key_fails_naming_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        base, "load_settings", lambda name: {"timeout_s": 5}
    )
    _fake_http(monkeypatch, [_json({"message": {"content": "x"}})])
    with pytest.raises(KeyError, match="retry_attempts"):
        complete("ollama", "local-model", "s", "u")


def test_the_version_has_a_single_source() -> None:
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    project = text.split("[project]", 1)[1].split("\n[", 1)[0]
    assert 'dynamic = ["version"]' in project
    assert "\nversion =" not in project
    assert 'version = {attr = "epy_agent.__version__"}' in text
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)


def test_no_stale_studio_connect_name_remains() -> None:
    root = Path(__file__).resolve().parents[1]
    needle = "epy_studio" + "_connect"
    hits = [
        path
        for path in [*(root / "src").rglob("*"), *(root / "tests").rglob("*")]
        if path.is_file()
        and path.suffix in {".py", ".epyson", ".md"}
        and needle in path.read_text(encoding="utf-8")
    ]
    assert hits == []
