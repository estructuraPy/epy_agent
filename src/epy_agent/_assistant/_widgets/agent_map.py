"""The agent map: the main agent and its sub-agents as a status tree."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QHeaderView,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from epy_agent._assistant._widgets._text import Texts, Theme
from epy_agent._core._utils._board import AgentNode, BoardEvent, TaskCard

__all__ = ["AgentMapPanel"]

_ID_ROLE = 0x0100
_COLUMNS = 3


class AgentMapPanel(QWidget):
    """A tree of agents with a status badge and the card each one runs."""

    agent_selected = Signal(object)

    def __init__(self, texts: Texts, theme: Theme) -> None:
        """Build an empty map."""
        super().__init__()
        self._texts = texts
        self._theme = theme
        self._items: dict[str, QTreeWidgetItem] = {}
        self._agents: dict[str, AgentNode] = {}
        self._current: dict[str, TaskCard] = {}
        self._filter: str | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(_COLUMNS)
        self.tree.setHeaderLabels(
            [
                texts.t("map_agent"),
                texts.t("map_status"),
                texts.t("map_task"),
            ]
        )
        self.tree.setRootIsDecorated(True)
        for column in range(_COLUMNS - 1):
            self.tree.header().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        self.tree.itemClicked.connect(self._clicked)
        layout.addWidget(self.tree, 1)
        self.all_button = QPushButton(texts.t("all_agents"))
        self.all_button.clicked.connect(self.clear_filter)
        layout.addWidget(self.all_button)

    def set_theme(self, theme: Theme) -> None:
        """Repaint the badges with another palette."""
        self._theme = theme
        self._paint_all()

    # -- data ---------------------------------------------------------
    def load(
        self, agents: list[AgentNode], cards: list[TaskCard]
    ) -> None:
        """Fill the map from a board snapshot."""
        for agent in agents:
            self._upsert(agent)
        for card in cards:
            self._track(card)
        self._paint_all()

    def apply(self, event: BoardEvent) -> None:
        """Apply one board event."""
        if event.agent is not None:
            self._upsert(event.agent)
        if event.card is not None:
            self._track(event.card)
        self._paint_all()

    def _upsert(self, agent: AgentNode) -> None:
        self._agents[agent.id] = agent
        if agent.id in self._items:
            return
        item = QTreeWidgetItem()
        item.setData(0, _ID_ROLE, agent.id)
        parent = self._items.get(agent.parent_id or "")
        if parent is None:
            self.tree.addTopLevelItem(item)
        else:
            parent.addChild(item)
            parent.setExpanded(True)
        self._items[agent.id] = item

    def _track(self, card: TaskCard) -> None:
        current = self._current.get(card.agent_id)
        if card.status == "doing":
            self._current[card.agent_id] = card
        elif current is not None and current.id == card.id:
            del self._current[card.agent_id]

    def _paint_all(self) -> None:
        for agent_id, item in self._items.items():
            agent = self._agents[agent_id]
            card = self._current.get(agent_id)
            item.setText(0, f"{agent.name} ({agent.role})")
            item.setText(1, self._texts.t(f"st_{agent.status}"))
            item.setText(2, card.title if card else "")
            colour = QColor(self._theme.color(agent.status))
            item.setForeground(1, QBrush(colour))
            row = (
                QBrush(QColor(self._theme.color("waiting_row")))
                if agent.status == "waiting"
                else QBrush()
            )
            for column in range(_COLUMNS):
                item.setBackground(column, row)

    # -- queries ------------------------------------------------------
    def waiting_agents(self) -> list[str]:
        """Return the ids of the agents waiting for the user."""
        return [a.id for a in self._agents.values() if a.status == "waiting"]

    def current_title(self, agent_id: str) -> str:
        """Return the title of the card the agent is running."""
        return self._items[agent_id].text(2)

    def status_text(self, agent_id: str) -> str:
        """Return the badge text of one agent."""
        return self._items[agent_id].text(1)

    def item_of(self, agent_id: str) -> QTreeWidgetItem:
        """Return the tree item of one agent."""
        return self._items[agent_id]

    # -- filter -------------------------------------------------------
    def _clicked(self, item: QTreeWidgetItem, column: int) -> None:
        agent_id = str(item.data(0, _ID_ROLE))
        if agent_id == self._filter:
            self.clear_filter()
            return
        self._filter = agent_id
        self.agent_selected.emit(agent_id)

    def clear_filter(self) -> None:
        """Show the cards of every agent again."""
        self._filter = None
        self.tree.clearSelection()
        self.agent_selected.emit(None)
