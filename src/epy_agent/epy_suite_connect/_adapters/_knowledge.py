"""General guidance the agent carries in its system prompt.

The text lives in ``_config/_prompts/<prompt_id>.epyson`` as a list of
lines; every prompt file found there is joined, in file-name order, so
adding a file adds guidance and removing one drops only that text.
Nothing here is specific to a domain: it is how to write good Markdown
and how to ask and answer well.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from epy_agent._core._loaders._loader import (
    config_file,
    config_glob,
    get_config_dir,
    read_epyson,
    require,
)

__all__ = ["general_guidance"]


def _read_prompt(prompt_id: str) -> str:
    """Return the text of one prompt file, checking its identity."""
    shipped = get_config_dir() / "_prompts" / f"{prompt_id}.epyson"
    path: Path = config_file(shipped)
    if not path.is_file():
        raise FileNotFoundError(f"prompt file not found: {path}")
    data = cast("dict[str, Any]", read_epyson(path))
    if next(iter(data), None) != "prompt_id" or data["prompt_id"] != prompt_id:
        raise ValueError(
            f"{path}: 'prompt_id' must be the first key and equal the file "
            f"name {prompt_id!r}"
        )
    lines = require(data, "lines")
    return "\n".join(str(line) for line in lines)


def general_guidance() -> str:
    """Return the general guidance for the system prompt.

    Returns:
        Every prompt file under ``_config/_prompts`` joined by a blank
        line, in file-name order.
    """
    folder = get_config_dir() / "_prompts"
    ids = sorted(path.stem for path in config_glob(folder, "*.epyson"))
    return "\n\n".join(_read_prompt(prompt_id) for prompt_id in ids)
