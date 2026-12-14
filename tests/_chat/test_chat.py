"""Tests for the public chat door."""

from __future__ import annotations

import importlib
import types
from typing import TYPE_CHECKING, Any

import pytest

from epy_agent import (
    ChatUnavailableError,
    available,
    chat_completion,
    complete,
    default_model,
    list_models,
    list_providers,
    preferred_model,
    preferred_provider,
)
from epy_agent import _chat as chat

if TYPE_CHECKING:
    from tests.conftest import FakeHttp


def _break_the_provider_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.import_module

    def broken(name: str, package: str | None = None) -> Any:
        if name == chat._REGISTRY:
            raise ImportError("no provider layer")
        return real(name, package)

    monkeypatch.setattr(chat.importlib, "import_module", broken)


def test_the_provider_catalog_is_reachable() -> None:
    assert available()
    assert "deepseek" in list_providers()


def test_the_completion_is_callable() -> None:
    assert callable(chat_completion(provider="deepseek", model="x"))


def test_availability_is_false_without_the_provider_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _break_the_provider_layer(monkeypatch)
    assert available() is False


def test_using_the_door_without_the_provider_layer_fails_loudly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _break_the_provider_layer(monkeypatch)
    with pytest.raises(ChatUnavailableError, match="provider layer"):
        list_providers()


def test_list_models_asks_the_live_roster(http: FakeHttp) -> None:
    http.queue_json({"models": [{"name": "m1"}, {"name": "m2"}]})
    assert list_models("ollama") == ["m1", "m2"]
    assert http.sent[0]["method"] == "GET"


def test_default_model_is_the_first_one(http: FakeHttp) -> None:
    http.queue_json({"models": [{"name": "m1"}, {"name": "m2"}]})
    assert default_model("ollama") == "m1"


def test_default_model_is_empty_when_nothing_is_pulled(
    http: FakeHttp,
) -> None:
    http.queue_json({"models": []})
    assert default_model("ollama") == ""


def test_default_model_is_empty_when_the_provider_is_unreachable(
    http: FakeHttp,
) -> None:
    http.replies.extend([OSError("down")] * 3)
    assert default_model("ollama") == ""


def test_complete_sends_one_non_streaming_request(http: FakeHttp) -> None:
    http.queue_json({"message": {"content": "hola"}})
    answer = complete("ollama", "local", "system", "user", max_tokens=77)
    body = http.sent[0]["body"]
    assert answer == "hola"
    assert body["stream"] is False
    assert body["model"] == "local"
    assert body["options"] == {"num_predict": 77}


def test_complete_uses_the_declared_token_budget_by_default(
    http: FakeHttp,
) -> None:
    http.queue_json({"message": {"content": "x"}})
    complete("ollama", "local", "s", "u")
    assert http.sent[0]["body"]["options"] == {
        "num_predict": chat.DEFAULT_MAX_TOKENS
    }


def test_the_preference_is_the_one_studio_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from epy_export._core import _provider_prefs

    stored = types.SimpleNamespace(provider="ollama", model="llama")
    monkeypatch.setattr(_provider_prefs, "load", lambda: stored)
    assert preferred_provider() == "ollama"
    assert preferred_model() == "llama"
