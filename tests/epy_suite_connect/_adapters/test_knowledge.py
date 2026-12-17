"""General guidance is read from declared prompt files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from epy_agent.epy_suite_connect._adapters import _knowledge
from epy_agent.epy_suite_connect._adapters._knowledge import (
    general_guidance,
)


def test_guidance_joins_the_declared_files() -> None:
    text = general_guidance()
    assert text.startswith("Writing Markdown:")
    assert "Asking:" in text


def test_guidance_names_no_library() -> None:
    assert "epy_" not in general_guidance()


@pytest.fixture
def prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    (tmp_path / "_prompts").mkdir()
    monkeypatch.setattr(_knowledge, "get_config_dir", lambda: tmp_path)
    return tmp_path / "_prompts"


def test_a_missing_prompt_file_is_named(prompts: Path) -> None:
    with pytest.raises(FileNotFoundError, match="markdown_writing"):
        _knowledge._read_prompt("markdown_writing")


def test_a_prompt_id_must_match_its_file(prompts: Path) -> None:
    (prompts / "a.epyson").write_text(
        json.dumps({"prompt_id": "b", "lines": ["x"]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="prompt_id"):
        _knowledge._read_prompt("a")


def test_a_prompt_without_lines_is_refused(prompts: Path) -> None:
    (prompts / "a.epyson").write_text(
        json.dumps({"prompt_id": "a"}), encoding="utf-8"
    )
    with pytest.raises(KeyError, match="lines"):
        _knowledge._read_prompt("a")
