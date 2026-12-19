"""Tools that reach every installed suite library through its door.

A suite library publishes what other code may call on one module, its
door (``<library>.<door_module>``). The libraries are not listed here:
they are discovered by scanning the importable top-level packages whose
name starts with the declared prefix and that carry a door folder, so an
installed library appears and a removed one disappears without a code
change. Only names a door lists in ``__all__`` can be described or
called, and every call needs the user's approval.
"""

from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
from pathlib import Path
from typing import Any

from epy_agent.epy_suite_connect._adapters import ToolSpec

__all__ = ["door_tools", "find_doors"]


def find_doors(prefix: str, door_module: str) -> list[str]:
    """Return the importable libraries that publish a door, sorted.

    A library qualifies when its top-level package name starts with
    ``prefix`` and its folder holds a ``door_module`` package. Nothing is
    imported to find them.
    """
    found: set[str] = set()
    for info in pkgutil.iter_modules():
        if not info.ispkg or not info.name.startswith(prefix):
            continue
        root = getattr(info.module_finder, "path", None)
        if root is None:
            continue
        door = Path(str(root)) / info.name / door_module / "__init__.py"
        if door.is_file():
            found.add(info.name)
    return sorted(found)


def _first_line(obj: object) -> str:
    doc = inspect.getdoc(obj) or ""
    return doc.splitlines()[0] if doc else ""


def door_tools(
    *, prefix: str, door_module: str, result_chars: int
) -> list[ToolSpec]:
    """Build the ``list_doors``, ``describe_door`` and ``call_door`` tools.

    Args:
        prefix: Name prefix of the suite's packages.
        door_module: Name of the door subpackage each library publishes.
        result_chars: Longest text a tool returns before it is clipped.
    """

    def clip(text: str) -> str:
        if len(text) <= result_chars:
            return text
        return text[:result_chars] + "\n[truncated]"

    def door(library: str) -> Any:
        known = find_doors(prefix, door_module)
        if library not in known:
            raise LookupError(
                f"no installed library {library!r} publishes a "
                f"{door_module} door; installed: {', '.join(known)}"
            )
        return importlib.import_module(f"{library}.{door_module}")

    def published(library: str, name: str) -> Any:
        module = door(library)
        names = [str(n) for n in getattr(module, "__all__", ())]
        if name not in names:
            raise LookupError(
                f"{library}.{door_module} publishes no {name!r}; "
                f"describe_door lists what it publishes"
            )
        return getattr(module, name)

    def list_doors() -> str:
        """List the installed suite libraries that publish a door."""
        return "\n".join(find_doors(prefix, door_module)) or "(none)"

    def describe_door(library: str, name: str = "") -> str:
        """Describe a door, or one name it publishes."""
        if not name:
            module = door(library)
            rows = [
                f"{n}: {_first_line(getattr(module, n))}"
                for n in sorted(str(x) for x in getattr(module, "__all__", ()))
            ]
            return clip("\n".join(rows) or "(publishes nothing)")
        obj = published(library, name)
        try:
            signature = f"{name}{inspect.signature(obj)}"
        except (TypeError, ValueError):
            signature = name
        return clip(f"{signature}\n\n{inspect.getdoc(obj) or ''}".rstrip())

    def call_door(
        library: str, name: str, arguments: dict[str, Any] | None = None
    ) -> str:
        """Call one published function of a door with keyword arguments."""
        obj = published(library, name)
        if not callable(obj):
            raise TypeError(f"{library}.{door_module}.{name} is not callable")
        result = obj(**(arguments or {}))
        return clip(json.dumps(result, default=str, ensure_ascii=False))

    text = {"type": "string"}
    return [
        ToolSpec(
            "list_doors",
            "List the installed suite libraries you can reach through "
            "their door.",
            {"type": "object", "properties": {}, "required": []},
            list_doors,
        ),
        ToolSpec(
            "describe_door",
            "Describe what a library's door publishes; with a name, give "
            "that function's signature and documentation.",
            {
                "type": "object",
                "properties": {"library": text, "name": text},
                "required": ["library"],
            },
            describe_door,
        ),
        ToolSpec(
            "call_door",
            "Call one function a library's door publishes, with keyword "
            "arguments, and return its result as JSON.",
            {
                "type": "object",
                "properties": {
                    "library": text,
                    "name": text,
                    "arguments": {"type": "object"},
                },
                "required": ["library", "name"],
            },
            call_door,
            requires_confirmation=True,
        ),
    ]
