"""Stored choice wins; with none, the local default applies."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from epy_agent.epy_suite_connect import preferred_model, preferred_provider
from epy_agent.epy_suite_connect._adapters import _preferences


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("EPY_SUITE_HOME", str(tmp_path))
    return tmp_path


def test_without_a_stored_choice_the_local_default_applies(home: Path) -> None:
    assert preferred_provider() == "ollama"
    assert preferred_model() == ""
    assert _preferences.default_provider() == "ollama"


def test_the_stored_choice_wins(home: Path) -> None:
    (home / "provider.json").write_text(
        json.dumps({"provider": "deepseek", "model": "deepseek-v4-flash"}),
        encoding="utf-8",
    )
    assert preferred_provider() == "deepseek"
    assert preferred_model() == "deepseek-v4-flash"
