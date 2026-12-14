#!/usr/bin/env python3
"""Housekeeper for epy_agent (ePy suite layout guard).

Usage:
    python housekeeper.py            # dry-run: report only
    python housekeeper.py --apply    # remove caches
    python housekeeper.py --strict   # exit 1 on any violation
    python housekeeper.py --quality  # ruff + pyright + pytest (coverage gate)

Audits (all reported on every run, enforced by ``--strict``):
    root         no forbidden root files or directories
    mirror       tests/ mirrors src/epy_agent/, one test module per module
    kwargs       no ``**kwargs`` in a function signature under src/
    catalogs     every .epyson parses and its primary key equals its stem
    skips        no skipped or xfail tests
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE = "epy_agent"
SRC = ROOT / "src" / PACKAGE
TESTS = ROOT / "tests"

FORBIDDEN_ROOT = (
    "STATE.md",
    "STATE_EXPORT_PIPELINE.md",
    "STANDARDS.md",
    "CLAUDE.md",
)
FORBIDDEN_DIRS = ("tutorials", "iframe_figures", "testing", "results")
CACHE_DIRS = {
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".pyright",
}
CACHE_FILES = {".coverage", "coverage.xml"}
PRIMARY_KEYS = {"_mappings": "mapping_id", "_settings": "config_id"}
SKIP_MARKERS = ("pytest.mark.skip", "pytest.skip", "pytest.mark.xfail")


def _substantive(path: Path) -> bool:
    """Return whether a module holds code beyond a docstring."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return any(
        not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
        for node in tree.body
    )


def expected_test(module: Path) -> Path | None:
    """Return the test module that must mirror ``module``, if any."""
    relative = module.relative_to(SRC)
    if module.name == "__init__.py":
        if not _substantive(module):
            return None
        name = relative.parent.name or "init"
        return TESTS / relative.parent / f"test_{name.lstrip('_')}.py"
    return TESTS / relative.parent / f"test_{module.stem.lstrip('_')}.py"


def audit_mirror() -> list[str]:
    """Report source modules without their mirrored test module."""
    problems: list[str] = []
    for module in sorted(SRC.rglob("*.py")):
        target = expected_test(module)
        if target is not None and not target.is_file():
            problems.append(
                f"no test for {module.relative_to(ROOT)}: expected "
                f"{target.relative_to(ROOT)}"
            )
    return problems


def audit_kwargs() -> list[str]:
    """Report ``**kwargs`` parameters in the source tree."""
    problems: list[str] = []
    for module in sorted(SRC.rglob("*.py")):
        tree = ast.parse(module.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            is_function = isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            )
            if is_function and node.args.kwarg is not None:
                problems.append(
                    f"**{node.args.kwarg.arg} in "
                    f"{module.relative_to(ROOT)}:{node.lineno}"
                )
    return problems


def audit_catalogs() -> list[str]:
    """Report catalogs that do not parse or whose id differs from the stem."""
    problems: list[str] = []
    for path in sorted(SRC.rglob("*.epyson")):
        relative = path.relative_to(ROOT)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            problems.append(f"{relative}: not valid JSON ({exc})")
            continue
        key = PRIMARY_KEYS.get(path.parent.name)
        if key is None:
            problems.append(f"{relative}: not under a known catalog folder")
        elif not isinstance(data, dict) or data.get(key) != path.stem:
            problems.append(f"{relative}: {key} must equal {path.stem!r}")
    return problems


def audit_skips() -> list[str]:
    """Report skipped or expected-to-fail tests."""
    problems: list[str] = []
    for path in sorted(TESTS.rglob("test_*.py")):
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if any(marker in line for marker in SKIP_MARKERS):
                problems.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    return problems


def findings() -> list[str]:
    """Return every violation, each prefixed by its audit."""
    problems: list[str] = []
    for name in FORBIDDEN_ROOT:
        if (ROOT / name).exists():
            problems.append(f"root: forbidden file {name}")
    for name in FORBIDDEN_DIRS:
        if (ROOT / name).exists():
            problems.append(f"root: forbidden dir {name}")
    audits = (
        ("mirror", audit_mirror),
        ("kwargs", audit_kwargs),
        ("catalogs", audit_catalogs),
        ("skips", audit_skips),
    )
    for label, audit in audits:
        problems.extend(f"{label}: {item}" for item in audit())
    return problems


def clean() -> list[str]:
    """Remove caches and return the removed paths."""
    removed: list[str] = []
    for path in ROOT.rglob("*"):
        if ".git" in path.relative_to(ROOT).parts:
            continue
        if path.name in CACHE_DIRS and path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
            removed.append(str(path.relative_to(ROOT)))
        elif path.name in CACHE_FILES and path.is_file():
            path.unlink(missing_ok=True)
            removed.append(str(path.relative_to(ROOT)))
    return removed


def _run(command: list[str]) -> int:
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    """Run the requested housekeeping check."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply", action="store_true", help="Delete caches"
    )
    parser.add_argument(
        "--strict", action="store_true", help="Exit 1 on any violation"
    )
    parser.add_argument(
        "--quality",
        action="store_true",
        help="Run ruff + pyright + pytest (100 percent coverage)",
    )
    args = parser.parse_args(argv)

    problems = findings()
    for item in problems:
        print(f"VIOLATION: {item}")
    if args.apply:
        for item in clean():
            print(f"removed: {item}")
    if args.quality:
        status = _run([sys.executable, "-m", "ruff", "check", "."])
        status |= _run(
            [sys.executable, "-m", "pyright", "--pythonpath", sys.executable]
        )
        status |= _run([sys.executable, "-m", "pytest"])
        return 1 if status or (args.strict and problems) else 0
    return 1 if args.strict and problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
