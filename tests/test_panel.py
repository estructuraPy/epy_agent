"""Smoke test for the shared assistant panel."""

from epy_agent import create_panel


def test_the_panel_is_available() -> None:
    assert callable(create_panel)
    from epy_agent._ui.assistant import AssistantPanel

    assert AssistantPanel is not None
