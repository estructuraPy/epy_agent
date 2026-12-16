"""The door resolves lazily and refuses what it does not publish."""

from __future__ import annotations

import subprocess
import sys

import pytest

import epy_agent.epy_suite_connect as door


def test_an_unknown_name_is_refused() -> None:
    with pytest.raises(AttributeError, match="no_such_name"):
        door.no_such_name  # noqa: B018


def test_importing_the_door_does_not_pull_qt_or_the_providers() -> None:
    code = (
        "import sys, epy_agent.epy_suite_connect as d;"
        "print('PySide6' in sys.modules,"
        " 'epy_agent._assistant._providers.registry' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        check=True,
    ).stdout.split()
    assert out == ["False", "False"]
