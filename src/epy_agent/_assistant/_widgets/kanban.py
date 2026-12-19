"""The live kanban: four columns of task cards with subtasks."""

from __future__ import annotations

import time
from collections.abc import Callable

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from epy_agent._assistant._widgets._text import (
    Texts,
    Theme,
    format_elapsed,
    load_ui,
)
from epy_agent._core._loaders._loader import require
from epy_agent._core._utils._board import BoardEvent, TaskCard

__all__ = ["CardWidget", "KanbanPanel"]

COLUMNS = ("todo", "doing", "blocked", "done")
_INDENT = 14


class CardWidget(QFrame):
    """One card with its progress count, elapsed time and subtasks."""

    def __init__(
        self,
        card: TaskCard,
        children: list[tuple[int, TaskCard]],
        texts: Texts,
        theme: Theme,
        *,
        expanded: bool,
        flash: bool,
        on_toggle: Callable[[str], None],
        clock: Callable[[], float],
    ) -> None:
        """Build the card from the board records."""
        super().__init__()
        self.card = card
        self._clock = clock
        self.setObjectName("Card")
        self.setProperty("flash", flash)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)

        head = QHBoxLayout()
        self.title = QLabel(card.title)
        self.title.setObjectName("Title")
        self.title.setWordWrap(True)
        head.addWidget(self.title, 1)
        self.count = QLabel("")
        self.count.setObjectName("Muted")
        direct = [c for depth, c in children if depth == 0]
        done_direct = sum(1 for c in direct if c.status == "done")
        if direct:
            self.count.setText(
                texts.t(
                    "subtasks",
                    {"done": done_direct, "total": len(direct)},
                )
            )
        head.addWidget(self.count)
        self.toggle = QToolButton()
        self.toggle.setText("-" if expanded else "+")
        self.toggle.setToolTip(
            texts.t("collapse" if expanded else "expand")
        )
        self.toggle.setVisible(bool(children))
        self.toggle.clicked.connect(lambda: on_toggle(card.id))
        head.addWidget(self.toggle)
        layout.addLayout(head)

        self.elapsed = QLabel("")
        self.elapsed.setObjectName("Muted")
        layout.addWidget(self.elapsed)
        self.refresh_elapsed()
        if card.detail:
            detail = QLabel(card.detail)
            detail.setObjectName("Muted")
            detail.setWordWrap(True)
            layout.addWidget(detail)

        self.sub_labels: list[QLabel] = []
        for depth, sub in children:
            label = QLabel(f"{sub.title}  [{texts.t('col_' + sub.status)}]")
            label.setContentsMargins(_INDENT * (depth + 1), 0, 0, 0)
            label.setObjectName("Muted")
            label.setVisible(expanded)
            layout.addWidget(label)
            self.sub_labels.append(label)

    def refresh_elapsed(self) -> None:
        """Update the elapsed-time label from the card timestamps."""
        card = self.card
        if card.started_at is None:
            self.elapsed.setText("")
            return
        end = card.finished_at if card.finished_at else self._clock()
        self.elapsed.setText(format_elapsed(end - card.started_at))


class KanbanPanel(QWidget):
    """Four columns that follow the board events."""

    def __init__(
        self,
        texts: Texts,
        theme: Theme,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Build an empty kanban."""
        super().__init__()
        ui = load_ui()
        self._texts = texts
        self._theme = theme
        self._clock = clock
        self._flash_ms = int(require(ui, "flash_ms"))
        self._cards: dict[str, TaskCard] = {}
        self._expanded: set[str] = set()
        self._flashing: set[str] = set()
        self._filter: str | None = None
        self.widgets: dict[str, CardWidget] = {}
        self.columns: dict[str, QVBoxLayout] = {}
        self.headers: dict[str, QLabel] = {}

        root = QHBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        for status in COLUMNS:
            frame = QFrame()
            frame.setObjectName("Column")
            column = QVBoxLayout(frame)
            header = QLabel()
            header.setObjectName("Title")
            column.addWidget(header)
            body = QVBoxLayout()
            body.setSpacing(6)
            column.addLayout(body)
            column.addStretch(1)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(frame)
            root.addWidget(scroll, 1)
            self.columns[status] = body
            self.headers[status] = header

        self._tick = QTimer(self)
        self._tick.setInterval(int(require(ui, "elapsed_tick_ms")))
        self._tick.timeout.connect(self.refresh_elapsed)
        self._tick.start()
        self._render()

    def set_theme(self, theme: Theme) -> None:
        """Use another palette for the cards."""
        self._theme = theme
        self._render()

    # -- data ---------------------------------------------------------
    def load(self, cards: list[TaskCard]) -> None:
        """Fill the board from a snapshot."""
        for card in cards:
            self._cards[card.id] = card
        self._render()

    def apply(self, event: BoardEvent) -> None:
        """Apply one board event."""
        card = event.card
        if card is None:
            return
        self._cards[card.id] = card
        if event.kind == "card_moved":
            self._flashing.add(card.id)
            QTimer.singleShot(
                self._flash_ms, lambda: self._unflash(card.id)
            )
        self._render()

    def set_agent_filter(self, agent_id: str | None) -> None:
        """Show only the cards of ``agent_id``; ``None`` shows all."""
        self._filter = agent_id
        self._render()

    def _unflash(self, card_id: str) -> None:
        self._flashing.discard(card_id)
        self._render()

    def _toggle(self, card_id: str) -> None:
        self._expanded ^= {card_id}
        self._render()

    # -- rendering ----------------------------------------------------
    def _descendants(self, card_id: str) -> list[tuple[int, TaskCard]]:
        found: list[tuple[int, TaskCard]] = []

        def walk(parent: str, depth: int) -> None:
            for card in self._cards.values():
                if card.parent_id == parent:
                    found.append((depth, card))
                    walk(card.id, depth + 1)

        walk(card_id, 0)
        return found

    def _render(self) -> None:
        for layout in self.columns.values():
            while layout.count():
                item = layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
        self.widgets.clear()
        counts = dict.fromkeys(COLUMNS, 0)
        for card in self._cards.values():
            if card.parent_id is not None:
                continue
            if self._filter and card.agent_id != self._filter:
                continue
            widget = CardWidget(
                card,
                self._descendants(card.id),
                self._texts,
                self._theme,
                expanded=card.id in self._expanded,
                flash=card.id in self._flashing,
                on_toggle=self._toggle,
                clock=self._clock,
            )
            self.columns[card.status].addWidget(widget)
            self.widgets[card.id] = widget
            counts[card.status] += 1
        for status in COLUMNS:
            self.headers[status].setText(
                f"{self._texts.t('col_' + status)} ({counts[status]})"
            )

    def refresh_elapsed(self) -> None:
        """Refresh the elapsed time of every visible card."""
        for widget in self.widgets.values():
            widget.refresh_elapsed()

    def column_of(self, card_id: str) -> str | None:
        """Return the column holding the top-level card, if shown."""
        widget = self.widgets.get(card_id)
        return None if widget is None else widget.card.status
