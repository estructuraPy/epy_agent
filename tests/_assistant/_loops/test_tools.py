"""Tests for the general tools."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from epy_agent._assistant._loops._tools import (
    builtin_tools,
    lint_markdown,
    resolve_inside,
)

GOOD = (
    "# Title\n\n## Part\n\ntext\n\n```python\nx = 1\n```\n\n"
    "| a | b |\n|---|---|\n| 1 | 2 |\n"
)


def tools(root: Path, timeout: float = 20) -> dict:
    built = builtin_tools(
        root, interpreter=sys.executable, timeout_s=timeout, read_chars=20
    )
    return {t.name: t for t in built}


def test_paths_outside_the_root_are_refused(tmp_path: Path) -> None:
    assert resolve_inside(tmp_path, ".") == tmp_path.resolve()
    with pytest.raises(ValueError, match="outside"):
        resolve_inside(tmp_path, "../x")
    with pytest.raises(ValueError, match="outside"):
        tools(tmp_path)["read_file"].handler("../x")


def test_write_read_list(tmp_path: Path) -> None:
    t = tools(tmp_path)
    assert "wrote 5" in t["write_file"].handler("sub/a.txt", "hello")
    assert t["read_file"].handler("sub/a.txt") == "hello"
    long = "x" * 50
    t["write_file"].handler("b.txt", long)
    assert t["read_file"].handler("b.txt").endswith("[truncated]")
    assert t["list_dir"].handler() == "b.txt\nsub/"
    assert t["list_dir"].handler("sub") == "a.txt"
    (tmp_path / "empty").mkdir()
    assert t["list_dir"].handler("empty") == "(empty)"


def test_write_markdown_checks_conventions(tmp_path: Path) -> None:
    t = tools(tmp_path)
    assert "wrote" in t["write_markdown"].handler("d.md", GOOD)
    assert (tmp_path / "d.md").read_text(encoding="utf-8").endswith("|\n")
    with pytest.raises(ValueError, match="ends in .md"):
        t["write_markdown"].handler("d.txt", GOOD)
    refused = t["write_markdown"].handler("e.md", "no heading\n")
    assert refused.startswith("not written")
    assert not (tmp_path / "e.md").exists()


def test_lint_markdown_findings() -> None:
    assert lint_markdown(GOOD) == []
    bad = (
        "# A\n## B\n\n#### C\n\n```\ncode\n```\n\n| a | b |\n|--|--|\n| 1 |\n"
        "\n# Second\n\n```python\nopen"
    )
    text = " ".join(lint_markdown(bad))
    for fragment in (
        "blank line",
        "jumps from 2 to 4",
        "names no language",
        "different numbers of cells",
        "never closed",
        "found 2",
    ):
        assert fragment in text
    assert "last table" in " ".join(
        lint_markdown("# T\n\n| a | b |\n|--|--|\n| 1 |")
    )


def test_run_python_runs_in_the_root_with_a_timeout(tmp_path: Path) -> None:
    t = tools(tmp_path)
    out = t["run_python"].handler("import os; print(os.getcwd())")
    assert "exit code 0" in out and tmp_path.name in out
    assert t["run_python"].requires_confirmation
    import subprocess

    with pytest.raises(subprocess.TimeoutExpired):
        tools(tmp_path, timeout=0.2)["run_python"].handler(
            "import time; time.sleep(5)"
        )
