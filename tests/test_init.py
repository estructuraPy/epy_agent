"""Tests for the package root re-exports."""

from __future__ import annotations

import re

import pytest

import epy_agent
from epy_agent import _api


def test_every_public_name_is_the_api_object() -> None:
    for name in epy_agent.__all__:
        if name in {"__version__", "AssistantPanel"}:
            continue
        assert getattr(epy_agent, name) is getattr(_api, name)


def test_version_is_semver() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", epy_agent.__version__)


def test_unknown_attribute_raises() -> None:
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        epy_agent.nope  # noqa: B018
