"""General guidance the agent carries in its system prompt.

The text lives in ``_config/_prompts/<prompt_id>.epyson`` as a list of
lines; which files are joined is declared in the ``plugins`` settings.
Nothing here is specific to a domain: it is how to write good Markdown
and how to ask and answer well.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from epy_agent._core._loaders._loader import (
    get_config_dir,
    load_settings,
    require,
)

__all__ = ["general_guidance"]


def _read_prompt(prompt_id: str) -> str:
    """Return the text of one prompt file, checking its identity."""
    path: Path = get_config_dir() / "_prompts" / f"{prompt_id}.epyson"
    if not path.is_file():
        raise FileNotFoundError(f"prompt file not found: {path}")
    data = cast(
        "dict[str, Any]", json.loads(path.read_text(encoding="utf-8"))
    )
    if data.get("prompt_id") != prompt_id:
        raise ValueError(
            f"{path}: 'prompt_id' must equal the file name {prompt_id!r}"
        )
    lines = require(data, "lines")
    return "\n".join(str(line) for line in lines)


def general_guidance() -> str:
    """Return the general guidance for the system prompt.

    Returns:
        The declared prompt files joined by a blank line, in the order
        the ``plugins`` settings list them.
    """
    settings = load_settings("plugins")
    ids = require(settings, "guidance_ids")
    return "\n\n".join(_read_prompt(str(prompt_id)) for prompt_id in ids)
