"""Labels and palette of the agent interface, read from ``ui.epyson``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from epy_agent._core._loaders._loader import load_settings, require

__all__ = ["Theme", "Texts", "format_elapsed", "load_ui"]


def load_ui() -> dict[str, Any]:
    """Return the interface policy catalog."""
    return load_settings("ui")


class Texts:
    """The labels of one language."""

    def __init__(self, language: str | None = None) -> None:
        """Pick ``language``; ``None`` takes the catalog default."""
        ui = load_ui()
        labels = require(ui, "labels")
        chosen = language or require(ui, "default_language")
        if chosen not in labels:
            raise KeyError(
                f"language {chosen!r} is not published; "
                f"available: {sorted(labels)}"
            )
        self.language: str = chosen
        self._labels: dict[str, str] = labels[chosen]

    def t(
        self, key: str, values: Mapping[str, object] | None = None
    ) -> str:
        """Return label ``key``, formatted with ``values`` if given."""
        label = self._labels[key]
        return label.format_map(values) if values else label


class Theme:
    """The palette of one theme."""

    def __init__(self, name: str | None = None) -> None:
        """Pick ``name``; ``None`` takes the catalog default."""
        ui = load_ui()
        themes = require(ui, "themes")
        chosen = name or require(ui, "default_theme")
        if chosen not in themes:
            raise KeyError(
                f"theme {chosen!r} is not published; "
                f"available: {sorted(themes)}"
            )
        self.name: str = chosen
        self.colors: dict[str, str] = themes[chosen]

    def color(self, key: str) -> str:
        """Return the hex colour of ``key``."""
        return self.colors[key]

    def stylesheet(self) -> str:
        """Return the application stylesheet of this theme."""
        c = self.colors
        return f"""
QWidget {{ background: {c['window']}; color: {c['ink']}; }}
QFrame#Card, QFrame#Prompt, QFrame#Column {{
  background: {c['surface']}; border: 1px solid {c['border']};
  border-radius: 6px; }}
QFrame#Card[flash="true"] {{ background: {c['flash']}; }}
QFrame#Prompt {{ border: 2px solid {c['accent']}; }}
QLabel#Muted {{ color: {c['ink_muted']}; background: transparent; }}
QLabel#Title {{ font-weight: 700; background: transparent; }}
QLabel#StatusLine {{ color: {c['ink_muted']}; padding: 2px 6px; }}
QPushButton {{ background: {c['surface']}; border: 1px solid {c['border']};
  border-radius: 4px; padding: 4px 10px; }}
QPushButton:checked, QPushButton#Primary {{
  background: {c['accent']}; color: {c['surface']}; }}
QTreeWidget, QTextBrowser, QPlainTextEdit, QLineEdit {{
  background: {c['surface']}; border: 1px solid {c['border']}; }}
QSplitter::handle {{ background: {c['border']}; }}
"""


def format_elapsed(seconds: float) -> str:
    """Return ``seconds`` as ``m:ss`` or ``h:mm:ss``."""
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"
