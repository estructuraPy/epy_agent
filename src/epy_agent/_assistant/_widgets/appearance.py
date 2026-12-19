"""Appearance selection by thumbnails: one preview tile per theme."""

from __future__ import annotations

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
)

from epy_agent._assistant._widgets._text import Texts, Theme, load_ui
from epy_agent._core._loaders._loader import require

__all__ = ["AppearanceDialog", "render_thumbnail", "theme_names"]

_COLUMN_KEYS = ("todo", "doing", "blocked", "done")
_AGENT_KEYS = ("running", "waiting", "done")
_MARGIN = 6
_GAP = 4


def theme_names() -> list[str]:
    """Return the theme ids the catalog publishes."""
    return list(require(load_ui(), "themes"))


def render_thumbnail(theme: Theme, width: int, height: int) -> QPixmap:
    """Draw a miniature of the workspace (chat, map, kanban)."""
    pixmap = QPixmap(width, height)
    painter = QPainter(pixmap)

    def fill(rect: QRect, key: str) -> None:
        painter.fillRect(rect, QColor(theme.color(key)))

    def frame(rect: QRect) -> None:
        fill(rect, "border")
        fill(rect.adjusted(1, 1, -1, -1), "surface")

    fill(QRect(0, 0, width, height), "window")
    inner_w = width - 2 * _MARGIN
    inner_h = height - 2 * _MARGIN
    chat_w = inner_w * 3 // 5
    side_x = _MARGIN + chat_w + _GAP
    side_w = inner_w - chat_w - _GAP
    chat = QRect(_MARGIN, _MARGIN, chat_w, inner_h)
    frame(chat)
    for row in range(3):
        bar = QRect(chat.x() + 5, chat.y() + 6 + row * 9, chat_w - 22, 4)
        fill(bar, "ink_muted")
    fill(QRect(chat.x() + 5, chat.bottom() - 12, chat_w - 10, 7), "accent")
    map_h = inner_h * 2 // 5
    map_rect = QRect(side_x, _MARGIN, side_w, map_h)
    frame(map_rect)
    for index, key in enumerate(_AGENT_KEYS):
        dot = QRect(map_rect.x() + 5, map_rect.y() + 5 + index * 8, 5, 5)
        fill(dot, key)
    board_y = _MARGIN + map_h + _GAP
    board_h = inner_h - map_h - _GAP
    column_w = (side_w - _GAP * 3) // 4
    for index, key in enumerate(_COLUMN_KEYS):
        x = side_x + index * (column_w + _GAP)
        column = QRect(x, board_y, column_w, board_h)
        frame(column)
        fill(QRect(x + 1, board_y + 1, column_w - 2, 3), key)
        fill(QRect(x + 3, board_y + 8, column_w - 6, 8), "ink_muted")
    painter.end()
    return pixmap


class AppearanceDialog(QDialog):
    """Pick a theme by looking at a preview of each one."""

    def __init__(self, texts: Texts, current: str) -> None:
        """Build one checkable thumbnail tile per theme."""
        super().__init__()
        ui = load_ui()
        size = require(ui, "thumbnail_size")
        self.setWindowTitle(texts.t("appearance_title"))
        self.chosen = current
        self.tiles: dict[str, QToolButton] = {}
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(texts.t("appearance_title")))
        row = QHBoxLayout()
        group = QButtonGroup(self)
        for name in theme_names():
            tile = QToolButton()
            tile.setCheckable(True)
            tile.setChecked(name == current)
            tile.setText(texts.t(f"theme_{name}"))
            tile.setToolButtonStyle(
                Qt.ToolButtonStyle.ToolButtonTextUnderIcon
            )
            pixmap = render_thumbnail(
                Theme(name), size["width"], size["height"]
            )
            tile.setIcon(QIcon(pixmap))
            tile.setIconSize(QSize(size["width"], size["height"]))
            tile.clicked.connect(lambda _=False, n=name: self._pick(n))
            group.addButton(tile)
            row.addWidget(tile)
            self.tiles[name] = tile
        layout.addLayout(row)
        close = QPushButton(texts.t("close"))
        close.clicked.connect(self.accept)
        layout.addWidget(close)

    def _pick(self, name: str) -> None:
        self.chosen = name
        self.accept()
