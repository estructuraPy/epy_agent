"""The console entry point resolves and starts the local default."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

import epy_agent
from epy_agent._assistant._widgets import app


class _Workspace:
    def show(self) -> None:
        return None


def _declared_entry() -> str:
    """Read the ``epy_agent`` line of ``[project.gui-scripts]``."""
    pyproject = Path(__file__).resolve().parents[3] / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    section = text.split("[project.gui-scripts]", 1)[1].split("\n[", 1)[0]
    found = re.search(r'^epy_agent\s*=\s*"([^"]+)"', section, re.M)
    assert found is not None
    return found.group(1)


def test_the_declared_entry_point_resolves() -> None:
    module_name, _, attribute = _declared_entry().partition(":")
    module = importlib.import_module(module_name)
    assert getattr(module, attribute) is app.main


def test_the_version_is_printed(capsys: pytest.CaptureFixture[str]) -> None:
    assert app.main(["--version"]) == 0
    expected = f"epy_agent {epy_agent.__version__}"
    assert capsys.readouterr().out.strip() == expected


def test_the_local_provider_is_the_default(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("EPY_SUITE_HOME", str(tmp_path))
    opened: dict[str, object] = {}

    def _open(provider: str, model: str, **options: object) -> _Workspace:
        opened.update(provider=provider, model=model, **options)
        return _Workspace()

    monkeypatch.setattr(app, "open_agent_workspace", _open)
    monkeypatch.setattr(QApplication, "exec", lambda self: 7)
    assert app.main(["--project-root", str(tmp_path)]) == 7
    assert opened["provider"] == "ollama"
    assert opened["model"] == ""
    assert opened["project_root"] == tmp_path


def test_a_named_provider_and_model_win(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, str]] = []

    def _open(provider: str, model: str, **options: object) -> _Workspace:
        seen.append((provider, model))
        return _Workspace()

    monkeypatch.setattr(app, "open_agent_workspace", _open)
    monkeypatch.setattr(QApplication, "exec", lambda self: 0)
    argv = ["--provider", "deepseek", "--model", "deepseek-v4-pro"]
    assert app.main(argv) == 0
    assert seen == [("deepseek", "deepseek-v4-pro")]


def test_an_unknown_provider_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        app.main(["--provider", "nope"])
    assert "nope" in capsys.readouterr().err
