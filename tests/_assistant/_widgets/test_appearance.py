"""Tests for the thumbnail appearance selector."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QApplication

from epy_agent._assistant._widgets._text import Texts, Theme
from epy_agent._assistant._widgets.appearance import (
    AppearanceDialog,
    render_thumbnail,
    theme_names,
)
from epy_agent._assistant._widgets.workspace import AgentWorkspace
from epy_agent._core._utils._board import TaskBoard


def test_every_theme_has_a_distinct_thumbnail(qapp: QApplication) -> None:
    names = theme_names()
    assert names == ["light", "dark"]
    images = [
        render_thumbnail(Theme(n), 176, 110).toImage() for n in names
    ]
    assert images[0].width() == 176 and images[0].height() == 110
    assert images[0] != images[1]
    window = Theme("dark").color("window")
    assert images[1].pixelColor(1, 1).name() == window


def test_dialog_tiles_and_pick(qapp: QApplication) -> None:
    dialog = AppearanceDialog(Texts("es"), "light")
    assert dialog.tiles["light"].isChecked()
    assert dialog.tiles["dark"].text() == "Oscuro"
    assert not dialog.tiles["dark"].icon().isNull()
    dialog.tiles["dark"].click()
    assert dialog.chosen == "dark"


def test_workspace_choice_persists(
    qapp: QApplication, board: TaskBoard, tmp_path: Path
) -> None:
    path = str(tmp_path / "t.ini")

    def store() -> QSettings:
        return QSettings(path, QSettings.Format.IniFormat)

    ws = AgentWorkspace(board, settings=store())
    assert ws.theme.name == "light"

    def pick() -> None:
        dialog = qapp.activeModalWidget()
        assert isinstance(dialog, AppearanceDialog)
        dialog.tiles["dark"].click()

    QTimer.singleShot(0, pick)
    ws.appearance_button.click()
    assert ws.theme.name == "dark"
    assert "#171a1f" in ws.styleSheet()
    # reopening and keeping the same theme changes nothing

    def close_dialog() -> None:
        dialog = qapp.activeModalWidget()
        assert isinstance(dialog, AppearanceDialog)
        dialog.accept()

    QTimer.singleShot(0, close_dialog)
    ws.choose_theme()
    assert ws.theme.name == "dark"
    ws.close()
    again = AgentWorkspace(board, settings=store())
    assert again.theme.name == "dark"
    explicit = AgentWorkspace(board, settings=store(), theme="light")
    assert explicit.theme.name == "light"
    again.close()
    explicit.close()
