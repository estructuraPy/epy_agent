"""The registry adapter reports the package and its version."""

from __future__ import annotations

import epy_agent
from epy_agent.epy_suite_connect import get_suite_info


def test_suite_info_names_the_package_and_version() -> None:
    assert get_suite_info() == {
        "pkg": "epy_agent",
        "version": epy_agent.__version__,
    }
