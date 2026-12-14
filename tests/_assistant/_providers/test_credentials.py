"""Tests for key lookup: environment first, then the OS keyring."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest

from epy_agent._assistant._providers import credentials
from epy_agent._assistant._providers.errors import ProviderError

if TYPE_CHECKING:
    from tests.conftest import FakeKeyring

_SERVICE = credentials.SERVICE_NAME


def test_local_providers_need_no_key() -> None:
    assert credentials.requires_key("ollama") is False
    assert credentials.requires_key("llamacpp") is False
    assert credentials.requires_key("anthropic") is True


def test_an_unknown_provider_is_a_key_error() -> None:
    with pytest.raises(KeyError, match="No provider 'ghost'"):
        credentials.requires_key("ghost")


def test_a_local_provider_never_reads_its_host_variable_as_a_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
    assert credentials.resolve_key("ollama") is None


def test_the_environment_wins_over_the_keyring(
    monkeypatch: pytest.MonkeyPatch, keyring: FakeKeyring
) -> None:
    keyring.store[(_SERVICE, "openai")] = "from-vault"
    monkeypatch.setenv("OPENAI_API_KEY", "  from-env \n")
    assert credentials.resolve_key("openai") == "from-env"


def test_a_blank_variable_falls_through_to_the_keyring(
    monkeypatch: pytest.MonkeyPatch, keyring: FakeKeyring
) -> None:
    keyring.store[(_SERVICE, "openai")] = " from-vault "
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    assert credentials.resolve_key("openai") == "from-vault"


def test_no_key_anywhere_is_none(keyring: FakeKeyring) -> None:
    assert credentials.resolve_key("openai") is None
    keyring.store[(_SERVICE, "openai")] = "   "
    assert credentials.resolve_key("openai") is None


def test_a_broken_keyring_is_reported_without_its_message(
    keyring: FakeKeyring,
) -> None:
    keyring.fail_with = RuntimeError("secret-in-backend-text")
    with pytest.raises(ProviderError) as caught:
        credentials.resolve_key("openai")
    assert "RuntimeError" in str(caught.value)
    assert "secret-in-backend-text" not in str(caught.value)
    assert caught.value.provider == "openai"


def test_a_missing_keyring_package_is_a_broken_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "keyring", None)
    with pytest.raises(ProviderError, match="not installed"):
        credentials.resolve_key("openai")


def test_store_key_saves_the_stripped_key(keyring: FakeKeyring) -> None:
    credentials.store_key("openai", "  sk-1 ")
    assert keyring.store == {(_SERVICE, "openai"): "sk-1"}


def test_store_key_refuses_an_empty_key(keyring: FakeKeyring) -> None:
    with pytest.raises(ValueError, match="empty key"):
        credentials.store_key("openai", "  ")
    assert keyring.store == {}


def test_store_key_reports_a_refusing_vault(keyring: FakeKeyring) -> None:
    keyring.fail_with = OSError("locked")
    with pytest.raises(ProviderError, match="OSError"):
        credentials.store_key("openai", "sk")


def test_delete_key_tells_removed_from_absent(keyring: FakeKeyring) -> None:
    assert credentials.delete_key("openai") is False
    keyring.store[(_SERVICE, "openai")] = "sk"
    assert credentials.delete_key("openai") is True
    assert keyring.store == {}


def test_programming_errors_are_raised_before_the_vault_is_touched(
    keyring: FakeKeyring,
) -> None:
    keyring.fail_with = RuntimeError("must not be reached")
    with pytest.raises(ValueError, match="Unknown keyring operation"):
        credentials._keyring_call("openai", "wipe")
    with pytest.raises(ValueError, match="needs a value"):
        credentials._keyring_call("openai", "set_password")
