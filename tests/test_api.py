"""Tests for the public door of the package."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pytest

import epy_agent
from epy_agent import (
    __version__,
    chat_completion,
    create_agent_workspace,
    create_panel,
    panel_available,
)
from epy_agent import _api as api


def test_chat_completion_sends_the_transcript_to_the_chosen_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[tuple[str, str, str, str]] = []

    def fake_complete(
        provider: str, model: str, system: str, user: str
    ) -> str:
        sent.append((provider, model, system, user))
        return "answer"

    monkeypatch.setattr(api, "complete", fake_complete)
    turn = chat_completion(provider="p", model="m")
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": ""},
    ]
    assert turn(messages, "SYS") == "answer"
    assert sent == [("p", "m", "SYS", "user: hi\nassistant: ")]


def test_chat_completion_defaults_to_the_suite_preference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "preferred_provider", lambda: "pp")
    monkeypatch.setattr(api, "preferred_model", lambda: "pm")
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        api,
        "complete",
        lambda provider, model, system, user: (
            seen.append((provider, model)) or ""
        ),
    )
    chat_completion()([], "")
    assert seen == [("pp", "pm")]


def test_create_panel_forwards_every_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import epy_agent._assistant._widgets.assistant as ui

    received: dict[str, object] = {}

    class FakePanel:
        def __init__(
            self,
            *,
            app_id: str,
            profile: str,
            context_provider: object,
            apply_callback: object,
            language: str,
            parent: object,
        ) -> None:
            received.update(
                app_id=app_id,
                profile=profile,
                context_provider=context_provider,
                apply_callback=apply_callback,
                language=language,
                parent=parent,
            )

    monkeypatch.setattr(ui, "AssistantPanel", FakePanel)
    provider = dict
    panel = create_panel(
        app_id="app", profile="rules", context_provider=provider
    )
    assert isinstance(panel, FakePanel)
    assert received == {
        "app_id": "app",
        "profile": "rules",
        "context_provider": provider,
        "apply_callback": None,
        "language": "es",
        "parent": None,
    }


def test_the_panel_class_resolves_lazily() -> None:
    from epy_agent._assistant._widgets.assistant import AssistantPanel

    assert epy_agent.AssistantPanel is AssistantPanel
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        epy_agent.nothing  # noqa: B018


def test_panel_available_needs_qt_and_the_panel_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    assert panel_available() is True
    real = importlib.util.find_spec

    def without(missing: str) -> Callable[[str], object]:
        def find(name: str) -> object:
            return None if name == missing else real(name)

        return find

    monkeypatch.setattr(importlib.util, "find_spec", without("PySide6"))
    assert panel_available() is False
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        without("epy_agent._assistant._widgets.assistant"),
    )
    assert panel_available() is False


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


def test_complete_request_returns_the_full_response_with_its_tallies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from epy_agent._assistant._providers import registry
    from epy_agent._assistant._providers.base import ChatRequest

    request = ChatRequest(
        model="m", system="s", user="u", max_tokens=10, stream=False
    )
    sentinel = object()
    seen: list[tuple[str, object]] = []

    def fake_complete(provider_id: str, sent: object) -> object:
        seen.append((provider_id, sent))
        return sentinel

    monkeypatch.setattr(registry, "complete", fake_complete)
    assert api.complete_request("anthropic", request) is sentinel
    assert seen == [("anthropic", request)]


def test_create_agent_workspace_forwards_every_argument(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import epy_agent._assistant._widgets.controller as controller

    received: dict[str, object] = {}

    def fake_open(
        provider: str,
        model: str,
        *,
        project_root: Path,
        language: str | None,
        theme: str | None,
        interpreter: str | None,
    ) -> str:
        received.update(
            provider=provider,
            model=model,
            project_root=project_root,
            language=language,
            theme=theme,
            interpreter=interpreter,
        )
        return "workspace"

    monkeypatch.setattr(controller, "open_agent_workspace", fake_open)
    assert (
        create_agent_workspace("p", "m", project_root=tmp_path) == "workspace"
    )
    assert received == {
        "provider": "p",
        "model": "m",
        "project_root": tmp_path,
        "language": None,
        "theme": None,
        "interpreter": None,
    }


def test_the_door_publishes_the_image_attachment() -> None:
    from epy_agent._assistant._providers.base import ImageAttachment
    from epy_agent.epy_suite_connect import ImageAttachment as Door

    assert Door is ImageAttachment


def test_the_api_and_the_door_publish_the_configuration() -> None:
    import epy_agent
    import epy_agent.epy_suite_connect as door
    from epy_agent._core._loaders import _loader

    for name in ("list_config", "write_config", "user_config_home"):
        assert getattr(epy_agent, name) is getattr(_loader, name)
        assert getattr(door, name) is getattr(_loader, name)
    assert "_settings" in epy_agent.config_categories()
