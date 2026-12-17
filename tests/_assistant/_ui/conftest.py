"""Shared fixtures of the interface tests (offscreen Qt)."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from epy_agent._core._utils._board import AgentNode, TaskBoard  # noqa: E402


@pytest.fixture(scope="session")
def qapp() -> Iterator[QApplication]:
    """One offscreen application for the whole session."""
    instance = QApplication.instance() or QApplication([])
    assert isinstance(instance, QApplication)
    yield instance


@pytest.fixture
def board() -> TaskBoard:
    """A board with a main agent."""
    b = TaskBoard()
    b.add_agent(AgentNode("main", "Main", "lead", None, "running"))
    return b
