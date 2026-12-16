"""Tests for the provider registry, the one call that talks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from epy_agent._assistant._providers import registry
from epy_agent._assistant._providers.base import ChatRequest
from epy_agent._assistant._providers.errors import (
    ProviderAuthError,
    ProviderError,
    ProviderUnavailableError,
)

if TYPE_CHECKING:
    from tests.conftest import FakeHttp


def _request(**changes: Any) -> ChatRequest:
    fields: dict[str, Any] = {
        "system": "SYS",
        "user": "USER",
        "model": "m",
        "max_tokens": 10,
        "stream": False,
    }
    return ChatRequest(**{**fields, **changes})


def test_providers_are_listed_in_catalog_order() -> None:
    assert registry.list_providers() == [
        "anthropic",
        "openai",
        "google",
        "deepseek",
        "openrouter",
        "ollama",
        "llamacpp",
    ]


def test_a_provider_entry_is_a_tagged_copy() -> None:
    entry = registry.get_provider("openai")
    assert entry[registry.PROVIDER_ID_FIELD] == "openai"
    entry["base_url"] = "changed"
    assert registry.get_provider("openai")["base_url"] != "changed"


def test_an_unknown_provider_lists_the_known_ones() -> None:
    with pytest.raises(KeyError, match="Configured providers"):
        registry.get_provider("ghost")


def test_the_seeded_roster_is_used_only_for_an_empty_endpoint(
    monkeypatch: pytest.MonkeyPatch, http: FakeHttp
) -> None:
    catalog = {
        "providers": {
            "seeded": {
                "title": "Seeded",
                "models_endpoint": "",
                "models": ["s1", 2],
            },
            "broken": {"title": "Broken"},
        }
    }
    monkeypatch.setattr(registry, "_catalog", lambda: catalog)
    assert registry.fetch_models("seeded") == ["s1", "2"]
    with pytest.raises(KeyError, match="models_endpoint"):
        registry.fetch_models("broken")
    assert http.sent == []


def test_a_live_roster_is_read_with_the_stored_key(
    monkeypatch: pytest.MonkeyPatch, http: FakeHttp
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live")
    http.queue_json({"data": [{"id": "gpt-a"}]})
    assert registry.fetch_models("openai") == ["gpt-a"]
    sent = http.sent[0]
    assert sent["url"] == "https://api.openai.com/v1/models"
    assert sent["headers"]["Authorization"] == "Bearer sk-live"


def test_a_failing_roster_endpoint_raises_instead_of_seeding(
    http: FakeHttp,
) -> None:
    http.replies.extend([OSError("down")] * 3)
    with pytest.raises(ProviderUnavailableError):
        registry.fetch_models("ollama")


@pytest.mark.parametrize("stream", [True])
def test_streaming_is_refused_before_a_request_is_sent(
    http: FakeHttp, stream: bool
) -> None:
    with pytest.raises(ValueError, match="cannot consume a stream"):
        registry.complete("ollama", _request(stream=stream))
    assert http.sent == []


def test_a_blank_model_is_refused_before_a_request_is_sent(
    http: FakeHttp,
) -> None:
    with pytest.raises(ValueError, match="No model was chosen"):
        registry.complete("ollama", _request(model="  "))
    assert http.sent == []


def test_a_completion_runs_through_its_dialect(
    monkeypatch: pytest.MonkeyPatch, http: FakeHttp
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    http.queue_json({"content": [{"type": "text", "text": "done"}]})
    reply = registry.complete("anthropic", _request(temperature=0.3))
    sent = http.sent[0]
    assert reply.text == "done"
    assert sent["url"] == "https://api.anthropic.com/v1/messages"
    assert sent["headers"]["x-api-key"] == "sk-ant"
    assert sent["body"]["system"][0]["text"] == "SYS"
    assert "temperature" not in sent["body"]


def test_a_completion_without_a_key_fails_before_sending(
    http: FakeHttp,
) -> None:
    with pytest.raises(ProviderAuthError):
        registry.complete("openai", _request())
    assert http.sent == []


def test_a_key_in_the_vault_is_found_and_redacted_from_errors(
    http: FakeHttp, keyring: Any
) -> None:
    keyring.store[("epy_draft", "openai")] = "sk-vault"
    http.replies.append((401, {}, b"bad key sk-vault"))
    with pytest.raises(ProviderAuthError) as caught:
        registry.complete("openai", _request())
    assert "sk-vault" not in str(caught.value)
    assert http.sent[0]["headers"]["Authorization"] == "Bearer sk-vault"


def test_the_redaction_list_is_empty_without_a_credential() -> None:
    assert registry._redactions(None) == ()
    assert registry._redactions("k") == ("k",)


def test_a_provider_error_names_its_provider(http: FakeHttp) -> None:
    http.queue_json({"unexpected": True})
    with pytest.raises(ProviderError) as caught:
        registry.complete("ollama", _request())
    assert caught.value.provider == "ollama"
