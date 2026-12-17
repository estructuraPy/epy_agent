"""General tools: files, Markdown and Python, confined to a project root.

Nothing here knows a library or a domain. Paths are resolved against the
declared root and refused when they leave it; Python runs in a child
process under a timeout and only when the user confirms it.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

from epy_agent.epy_suite_connect._adapters import ToolSpec

__all__ = ["builtin_tools", "lint_markdown", "resolve_inside"]

_HEADING = re.compile(r"^(#{1,6})\s+\S")
_FENCE = re.compile(r"^```(\S*)")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_SEPARATOR = re.compile(r"^\s*\|?[\s:\-|]+\|?\s*$")


def resolve_inside(root: Path, relative: str) -> Path:
    """Return ``relative`` under ``root``, refusing any path outside it."""
    base = root.resolve()
    target = (base / relative).resolve()
    if target != base and base not in target.parents:
        raise ValueError(f"path {relative!r} is outside the project root")
    return target


def lint_markdown(text: str) -> list[str]:
    """Return the mechanical Markdown problems of ``text`` (empty if none)."""
    problems: list[str] = []
    lines = text.splitlines()
    in_fence = False
    level = 0
    h1_count = 0
    rows: list[int] = []
    for number, line in enumerate(lines, 1):
        fence = _FENCE.match(line)
        if fence:
            if not in_fence and not fence.group(1):
                problems.append(f"line {number}: code fence names no language")
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        heading = _HEADING.match(line)
        if heading:
            depth = len(heading.group(1))
            h1_count += depth == 1
            if depth > level + 1:
                problems.append(
                    f"line {number}: heading level jumps from {level} "
                    f"to {depth}"
                )
            level = depth
            before = lines[number - 2] if number > 1 else ""
            after = lines[number] if number < len(lines) else ""
            if before.strip() or after.strip():
                problems.append(
                    f"line {number}: a heading needs a blank line "
                    f"before and after"
                )
        if _TABLE_ROW.match(line):
            if not _SEPARATOR.match(line):
                rows.append(line.strip().strip("|").count("|") + 1)
        elif rows:
            if len(set(rows)) > 1:
                problems.append(
                    f"line {number - 1}: table rows have different "
                    f"numbers of cells"
                )
            rows = []
    if rows and len(set(rows)) > 1:
        problems.append("the last table has rows with different cells")
    if in_fence:
        problems.append("a code fence is never closed")
    if h1_count != 1:
        problems.append(f"expected one level-1 heading, found {h1_count}")
    if lines and not _HEADING.match(lines[0]):
        problems.append("the first line must be the level-1 heading")
    return problems


def _object(
    properties: dict[str, Any], required: list[str] | None = None
) -> dict[str, Any]:
    """Build an object schema; every property is required by default."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
    }


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "\n[truncated]"


def builtin_tools(
    root: Path,
    *,
    interpreter: str,
    timeout_s: float,
    read_chars: int,
) -> list[ToolSpec]:
    """Build the file, Markdown and Python tools for one project root."""

    def read_file(path: str) -> str:
        """Return the text of a file under the project root."""
        return _clip(
            resolve_inside(root, path).read_text(encoding="utf-8"),
            read_chars,
        )

    def write_file(path: str, content: str) -> str:
        """Write a text file under the project root."""
        target = resolve_inside(root, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} characters to {path}"

    def list_dir(path: str = ".") -> str:
        """List a folder under the project root."""
        target = resolve_inside(root, path)
        rows = sorted(
            f"{p.name}/" if p.is_dir() else p.name for p in target.iterdir()
        )
        return "\n".join(rows) or "(empty)"

    def write_markdown(path: str, content: str) -> str:
        """Write a Markdown file after checking its conventions."""
        if not path.lower().endswith(".md"):
            raise ValueError("a Markdown file name ends in .md")
        problems = lint_markdown(content)
        if problems:
            return "not written; fix these first: " + "; ".join(problems)
        return write_file(path, content.rstrip("\n") + "\n")

    def run_python(code: str) -> str:
        """Run Python code in the project root and return its output."""
        done = subprocess.run(  # noqa: S603 - the user confirmed the call
            [interpreter, "-X", "utf8", "-c", code],
            cwd=resolve_inside(root, "."),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return (
            f"exit code {done.returncode}\n"
            f"stdout:\n{done.stdout}\nstderr:\n{done.stderr}"
        )

    text = {"type": "string"}
    return [
        ToolSpec(
            "read_file",
            "Read a text file inside the project folder.",
            _object({"path": text}),
            read_file,
        ),
        ToolSpec(
            "write_file",
            "Write a text file inside the project folder.",
            _object({"path": text, "content": text}),
            write_file,
        ),
        ToolSpec(
            "list_dir",
            "List a folder inside the project folder.",
            _object({"path": text}, required=[]),
            list_dir,
        ),
        ToolSpec(
            "write_markdown",
            "Write a Markdown document inside the project folder; it is "
            "checked for headings, code fences and tables first.",
            _object({"path": text, "content": text}),
            write_markdown,
        ),
        ToolSpec(
            "run_python",
            "Run Python code in the project folder and return its output.",
            _object({"code": text}),
            run_python,
            requires_confirmation=True,
        ),
    ]
