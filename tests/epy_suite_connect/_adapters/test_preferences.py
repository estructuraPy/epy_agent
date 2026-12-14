"""The preference is the one ePy Studio stored for the suite."""

from __future__ import annotations

import types

import pytest

from epy_agent.epy_suite_connect import preferred_model, preferred_provider


def test_the_preference_is_the_one_studio_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from epy_export.epy_suite_connect import provider_prefs

    stored = types.SimpleNamespace(provider="ollama", model="llama")
    monkeypatch.setattr(provider_prefs, "load", lambda: stored)
    assert preferred_provider() == "ollama"
    assert preferred_model() == "llama"
