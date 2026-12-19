"""Shared fixtures: no network, no real keys, no real keyring, no display."""

from __future__ import annotations

import json
import os
import sys
import types
from typing import Any

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

Reply = tuple[int, dict[str, str], bytes]

_KEY_VARS = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
    "OLLAMA_HOST",
    "LLAMACPP_HOST",
)


class FakeKeyring(types.ModuleType):
    """In-memory stand-in for the ``keyring`` module."""

    def __init__(self) -> None:
        """Start with an empty vault that fails nothing."""
        super().__init__("keyring")
        self.store: dict[tuple[str, str], str] = {}
        self.fail_with: Exception | None = None

    def _check(self) -> None:
        if self.fail_with is not None:
            raise self.fail_with

    def get_password(self, service: str, user: str) -> str | None:
        """Return the stored secret, or ``None``."""
        self._check()
        return self.store.get((service, user))

    def set_password(self, service: str, user: str, secret: str) -> None:
        """Store one secret."""
        self._check()
        self.store[(service, user)] = secret

    def delete_password(self, service: str, user: str) -> None:
        """Remove one secret."""
        self._check()
        del self.store[(service, user)]


@pytest.fixture(autouse=True)
def keyring(monkeypatch: pytest.MonkeyPatch) -> FakeKeyring:
    """Replace the OS keyring and clear every key variable."""
    fake = FakeKeyring()
    monkeypatch.setitem(sys.modules, "keyring", fake)
    for name in _KEY_VARS:
        monkeypatch.delenv(name, raising=False)
    return fake


class FakeHttp:
    """Queue of canned replies plus a record of what was sent."""

    def __init__(self) -> None:
        """Start with no replies queued and nothing sent."""
        self.replies: list[Reply | Exception] = []
        self.sent: list[dict[str, Any]] = []
        self.sleeps: list[float] = []

    def queue_json(self, payload: dict[str, Any], status: int = 200) -> None:
        """Queue one JSON reply."""
        self.replies.append((status, {}, json.dumps(payload).encode("utf-8")))

    def __call__(
        self,
        url: str,
        *,
        method: str,
        body: bytes | None,
        headers: dict[str, str],
        timeout_s: float,
        connect_timeout_s: float,
    ) -> Reply:
        """Record the request and pop the next reply."""
        self.sent.append(
            {
                "url": url,
                "method": method,
                "body": None if body is None else json.loads(body),
                "headers": headers,
                "timeout_s": timeout_s,
                "connect_timeout_s": connect_timeout_s,
            }
        )
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> FakeHttp:
    """Replace the single HTTP round trip; sleeping is recorded, not done."""
    from epy_agent._assistant._providers import base

    fake = FakeHttp()
    monkeypatch.setattr(base, "_http_request", fake)
    monkeypatch.setattr(
        base, "time", types.SimpleNamespace(sleep=fake.sleeps.append)
    )
    return fake


@pytest.fixture(autouse=True)
def _config_home(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep every test away from the user's real configuration overlay."""
    from epy_agent._core._loaders import _loader

    monkeypatch.setenv(
        "EPY_AGENT_CONFIG_HOME", str(tmp_path_factory.mktemp("config_home"))
    )
    _loader.clear_config_caches()
