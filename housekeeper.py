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
    layout       package root = __init__.py, py.typed and ONE API module;
                 exactly the four standard folders; no __main__.py
    config       _config holds only .epyson named after a declared ``*_id``
    tests        tests/ holds only mirror folders, conftest and the API test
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
API_MODULE = "_api.py"
PURPOSE_FOLDER = "_assistant"
REQUIRED_FOLDERS = frozenset(
    {"_config", "_core", PURPOSE_FOLDER, "epy_suite_connect"}
)
ROOT_FILES = frozenset({"__init__.py", "py.typed", API_MODULE})
SKIP_MARKERS = ("pytest.mark.skip", "pytest.skip", "pytest.mark.xfail")


def _substantive(path: Path) -> bool:
    """Return whether a module holds code beyond docstring and re-exports."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return any(
        not (
            isinstance(node, (ast.Import, ast.ImportFrom))
            or (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            )
            or (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "__all__"
                    for target in node.targets
                )
            )
        )
        for node in tree.body
    )


def expected_test(module: Path) -> Path | None:
    """Return the test module that must mirror ``module``, if any."""
    relative = module.relative_to(SRC)
    if module.name == "__init__.py":
        if relative.parent == Path(".") or not _substantive(module):
            return None  # the root __init__ only re-exports the API module
        name = relative.parent.name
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


def audit_layout() -> list[str]:
    """Check the package root, the four folders and the ``__main__`` ban."""
    problems: list[str] = []
    folders = {
        c.name for c in SRC.iterdir() if c.is_dir() and c.name != "__pycache__"
    }
    for missing in sorted(REQUIRED_FOLDERS - folders):
        problems.append(f"required folder {missing}/ is missing")
    for extra in sorted(folders - REQUIRED_FOLDERS):
        problems.append(f"folder {extra}/ is not one of the four standard")
    for child in sorted(SRC.iterdir()):
        if child.is_file() and child.name not in ROOT_FILES:
            problems.append(f"loose file at the package root: {child.name}")
    for name in sorted(ROOT_FILES):
        if not (SRC / name).is_file():
            problems.append(f"package root lacks {name}")
    for main in SRC.rglob("__main__.py"):
        problems.append(f"{main.relative_to(SRC).as_posix()}: forbidden")
    return problems


def audit_config() -> list[str]:
    """``_config`` holds only ``.epyson`` files named by a declared id."""
    problems: list[str] = []
    config = SRC / "_config"
    if not config.is_dir():
        return problems
    for path in sorted(config.rglob("*")):
        relative = path.relative_to(config).as_posix()
        if "__pycache__" in path.parts or path.is_dir():
            continue
        if path.suffix != ".epyson":
            problems.append(f"_config/{relative}: only .epyson allowed")
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            problems.append(f"_config/{relative}: not valid JSON ({exc})")
            continue
        ids = (
            [
                value
                for key, value in data.items()
                if key.endswith("_id") and isinstance(value, str)
            ]
            if isinstance(data, dict)
            else []
        )
        if path.stem not in ids:
            problems.append(
                f"_config/{relative}: stem is not a declared '*_id'"
            )
    return problems


def audit_tests_layout() -> list[str]:
    """``tests/`` holds only mirror folders, conftest, API and init tests."""
    problems: list[str] = []
    for child in sorted(TESTS.iterdir()):
        if child.name in {"__pycache__", ".pytest_cache"}:
            continue
        if child.is_dir():
            if child.name not in REQUIRED_FOLDERS:
                problems.append(
                    f"tests/{child.name}/ has no src/{PACKAGE}/{child.name}/"
                )
        elif child.name not in {
            f"test{API_MODULE}",
            "test_init.py",
            "conftest.py",
        }:
            problems.append(f"tests/{child.name}: loose test file")
    return problems


def audit_skips() -> list[str]:
    """Report skipped or expected-to-fail tests."""
    problems: list[str] = []
    for path in sorted(TESTS.rglob("test_*.py")):
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if any(marker in line for marker in SKIP_MARKERS):
                problems.append(
                    f"{path.relative_to(ROOT)}:{number}: {line.strip()}"
                )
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
        ("layout", audit_layout),
        ("config", audit_config),
        ("tests", audit_tests_layout),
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
    parser.add_argument("--apply", action="store_true", help="Delete caches")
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
