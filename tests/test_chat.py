"""Tests for the public chat door."""

from epy_agent import available, chat_completion, list_providers


def test_the_provider_catalog_is_reachable() -> None:
    assert available()
    assert "deepseek" in list_providers()


def test_the_completion_is_callable() -> None:
    assert callable(chat_completion(provider="deepseek", model="x"))
