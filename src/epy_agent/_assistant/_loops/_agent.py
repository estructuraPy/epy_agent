"""The agent loop: plan, call tools, ask once, delegate, answer.

The loop is domain-neutral. Tools and skills arrive as ``ToolSpec``
objects from the plugin mechanism; the loop only knows how to offer them
to a model, validate what comes back and report progress on a
``TaskBoard``.

Two tool protocols, declared per provider in the catalog:

* ``native``: tool schemas travel in the request and the model answers
  with tool calls;
* ``structured_text``: the model answers one strict JSON action. An
  invalid action gets ``repair_turns`` repair turns with the validation
  error; after that its card is marked blocked and the run stops.

Every step sends a bounded context: the task, a short progress block,
the current plan step and only the newest tool exchanges that fit the
declared character budget.
"""

from __future__ import annotations

import itertools
import json
import re
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

from epy_agent._assistant._loops._dialogue import CancelledError, Dialogue
from epy_agent._assistant._loops._schema import validate
from epy_agent._assistant._providers import _tooling
from epy_agent._assistant._providers.base import ChatRequest, ChatResponse
from epy_agent._assistant._sessions.guide import (
    Stage,
    Step,
    render_workflow,
)
from epy_agent._core._loaders._loader import load_settings, require
from epy_agent._core._utils._board import AgentNode, TaskBoard, TaskCard
from epy_agent.epy_suite_connect._adapters import (
    LOAD_SKILL,
    ToolSpec,
    general_guidance,
    narrow_tools,
    skills_prompt,
)

__all__ = ["Agent", "Complete", "Confirm", "Tool", "ToolAction"]

Complete = Callable[[ChatRequest], ChatResponse]
"""One model call: a request in, a response out."""

Confirm = Callable[[str, dict[str, Any]], bool]
"""Ask the user to approve ``(tool_name, arguments)``."""

Tool = ToolSpec

PLAN = "plan_tasks"
ASK = "ask_user"
DELEGATE = "delegate"
_AD_HOC = frozenset({PLAN, ASK, LOAD_SKILL})
_FENCE_OPEN = re.compile(r"^```[a-zA-Z]*\n?")
_FENCE_CLOSE = re.compile(r"\n?```$")

TOOL_ERRORS = (
    OSError,
    ValueError,
    LookupError,
    TypeError,
    RuntimeError,
    AttributeError,
    ArithmeticError,
    ImportError,
)
"""What a tool handler may raise and the loop reports to the model."""


@dataclass(frozen=True)
class ToolAction:
    """A request from the model to run one tool."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str = ""
    error: str = ""


@dataclass(frozen=True)
class _Outcome:
    """What one step of the loop concluded."""

    final: str | None = None
    actions: tuple[ToolAction, ...] = ()
    text: str = ""
    error: str = ""


def _short(text: str, limit: int) -> str:
    one = " ".join(text.split())
    return one if len(one) <= limit else one[: limit - 1] + "…"


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "\n[truncated]"


class Agent:
    """Resolve a task with the tools it is given, reporting on a board."""

    _ids = itertools.count(1)

    def __init__(
        self,
        complete: Complete,
        entry: dict[str, Any],
        model: str,
        *,
        board: TaskBoard | None = None,
        tools: Sequence[ToolSpec] = (),
        confirm: Confirm | None = None,
        dialogue: Dialogue | None = None,
        name: str = "agent",
        role: str = "main",
        parent_id: str | None = None,
        parent_card_id: str | None = None,
        depth: int = 0,
        max_steps: int | None = None,
        output_rules: Sequence[str] = (),
    ) -> None:
        """Build an agent for one provider entry and model.

        Raises:
            ProviderError: If the entry declares no tool protocol.
        """
        self._complete = complete
        self._entry = entry
        self._model = model
        self._protocol = _tooling.tool_protocol(entry)
        self._constrained = _tooling.constrained_output(entry)
        self._decoding = _tooling.decoding(entry)
        self._web = (
            self._protocol == _tooling.NATIVE
            and _tooling.web_search_tool(entry) is not None
        )
        self._cfg = load_settings("agent")
        self._output_rules = tuple(output_rules)
        self._max_steps = max_steps or int(require(self._cfg, "max_steps"))
        self.board = board or TaskBoard()
        self._dialogue = dialogue or Dialogue()
        self._confirm = confirm
        self._depth = depth
        self._parent_card_id = parent_card_id
        self._external: dict[str, ToolSpec] = {}
        for tool in tools:
            self._external[tool.name] = tool
        self.id = f"a{next(Agent._ids)}"
        self.board.add_agent(AgentNode(self.id, name, role, parent_id, "idle"))
        self._memory: list[tuple[str, str]] = []
        self._steps: tuple[Step, ...] = ()
        self._stages: tuple[Stage, ...] = ()
        self._current = 0
        self._root: TaskCard | None = None
        self._leaves: list[str] = []
        self._progress: list[str] = []
        self._local = threading.local()

    # -- public surface -------------------------------------------------

    def set_workflow(
        self,
        steps: Sequence[Step],
        stages: Sequence[Stage] = (),
        current: int = 0,
    ) -> None:
        """Receive the steps an application declares and guide along them."""
        render_workflow(steps, stages, current)
        self._steps = tuple(steps)
        self._stages = tuple(stages)
        self._current = current

    def go_to_step(self, current: int) -> None:
        """Move the guidance to another declared step."""
        render_workflow(self._steps, self._stages, current)
        self._current = current

    def current_step(self) -> int:
        """Return the zero-based index of the step being guided."""
        return self._current

    def register_tool(self, tool: ToolSpec) -> None:
        """Make one more tool available to the agent."""
        self._external[tool.name] = tool

    def tools(self) -> list[ToolSpec]:
        """Return the tools registered from outside the loop."""
        return list(self._external.values())

    def memory(self) -> list[tuple[str, str]]:
        """Return the finished ``(task, answer)`` turns."""
        return list(self._memory)

    def provide_answer(self, text: str) -> None:
        """Answer the oldest question the agents are waiting on."""
        self._dialogue.answer(text)

    def pending_questions(self) -> list[tuple[str, str]]:
        """Return the ``(agent_id, question)`` pairs still unanswered."""
        return self._dialogue.pending()

    def cancel(self) -> None:
        """Stop the run at its next step and release any waiting question."""
        self._dialogue.cancel()

    def run(self, task: str) -> str:
        """Resolve ``task`` and return the final answer.

        Blocks until done; call it on a worker thread from a user
        interface and follow progress through ``board.subscribe``.
        """
        self.board.set_agent_status(self.id, "running")
        root = self.board.add_card(
            _short(task, 80), self.id, self._parent_card_id
        )
        self._root = root
        self._leaves = []
        self._progress = []
        self.board.move(root.id, "doing")
        ok = False
        text = ""
        try:
            text, ok = self._loop(task)
        except CancelledError:
            text = "Cancelled."
        finally:
            self._finish(root, ok, text)
        if ok:
            self._memory.append((task, text))
            keep = int(require(self._cfg, "memory_turns"))
            del self._memory[: max(0, len(self._memory) - keep)]
        return text

    # -- the loop -------------------------------------------------------

    def _finish(self, root: TaskCard, ok: bool, text: str) -> None:
        for cid in self._leaves:
            card = self._card(cid)
            if card.status in {"todo", "doing"}:
                self.board.update(cid, "not executed")
                self.board.move(cid, "blocked")
        self._leaves = []
        self.board.update(root.id, _short(text, 200))
        self.board.move(root.id, "done" if ok else "blocked")
        self.board.set_agent_status(self.id, "done" if ok else "failed")

    def _loop(self, task: str) -> tuple[str, bool]:
        exchanges: list[list[dict[str, Any]]] = []
        checks = int(require(self._cfg, "self_check_turns"))
        for _ in range(self._max_steps):
            if self._dialogue.cancelled:
                raise CancelledError("the run was cancelled")
            focus = self._next_title() or task
            visible = self._visible(focus)
            outcome = self._decide(task, exchanges, visible)
            if outcome.error:
                self._block_invalid(outcome.error)
                return outcome.error, False
            if outcome.final is not None:
                if checks <= 0:
                    return outcome.final, True
                checks -= 1
                exchanges.append(
                    [
                        {
                            "role": "assistant",
                            "text": outcome.text,
                            "calls": [],
                        },
                        {
                            "role": "user",
                            "text": str(require(self._cfg, "self_check")),
                        },
                    ]
                )
                continue
            results = self._run_actions(outcome.actions)
            exchanges.append(self._exchange(outcome, results))
        limit = f"Stopped: the step limit ({self._max_steps}) was reached."
        return limit, False

    def _decide(
        self,
        task: str,
        exchanges: list[list[dict[str, Any]]],
        visible: list[ToolSpec],
    ) -> _Outcome:
        request = self._request(task, exchanges, visible)
        response = self._complete(request)
        if self._protocol == _tooling.NATIVE:
            if not response.calls:
                return self._text_action(response.text, visible)
            actions = tuple(
                ToolAction(
                    c["name"], c["arguments"], c["id"], c.get("error", "")
                )
                for c in response.calls
            )
            return _Outcome(actions=actions, text=response.text)
        names = {t.name for t in visible}
        schemas = {t.name: t.input_schema for t in visible}
        repairs = int(require(self._cfg, "repair_turns"))
        text = response.text
        for attempt in range(repairs + 1):
            outcome, problem = self._read_action(text, names, schemas)
            if outcome is not None:
                return outcome
            if attempt == repairs:
                return _Outcome(error=f"Invalid action: {problem}")
            request = replace(
                request,
                messages=(
                    *request.messages,
                    {"role": "assistant", "text": text, "calls": []},
                    {
                        "role": "user",
                        "text": (
                            f"INVALID: {problem}. Reply again with ONE "
                            f"valid JSON object."
                        ),
                    },
                ),
            )
            text = self._complete(request).text
        raise AssertionError("unreachable")  # pragma: no cover

    def _text_action(self, text: str, visible: list[ToolSpec]) -> _Outcome:
        """Read a JSON action a native model wrote as plain text.

        Small models offered native tools often answer with the action
        as text instead of a tool call. A reply that is exactly one valid
        action for a visible tool runs as that call; anything else is the
        final answer, unchanged.
        """
        if text.lstrip().startswith(("{", "```")):
            names = {t.name for t in visible}
            schemas = {t.name: t.input_schema for t in visible}
            outcome, _ = self._read_action(text, names, schemas)
            if outcome is not None and outcome.final is not None:
                return _Outcome(final=outcome.final, text=text)
            if outcome is not None:
                actions = tuple(
                    replace(a, call_id="text-call") for a in outcome.actions
                )
                return replace(outcome, actions=actions)
        return _Outcome(final=text, text=text)

    def _read_action(
        self,
        raw: str,
        names: set[str],
        schemas: dict[str, dict[str, Any]],
    ) -> tuple[_Outcome | None, str]:
        """Parse and validate one structured action."""
        text = _FENCE_CLOSE.sub("", _FENCE_OPEN.sub("", raw.strip())).strip()
        try:
            data = json.loads(text)
        except ValueError:
            return None, "the reply is not valid JSON"
        if not isinstance(data, dict) or not isinstance(data.get("tool"), str):
            return None, 'the reply must be an object with a "tool" field'
        tool = data["tool"]
        if tool == self._final:
            answer = data.get("answer")
            if not isinstance(answer, str) or not answer.strip():
                return None, 'a final reply needs a non-empty "answer"'
            return _Outcome(final=answer, text=text), ""
        if tool not in names:
            known = ", ".join(sorted(names | {self._final}))
            return None, f"unknown tool {tool!r}; use one of: {known}"
        arguments = data.get("arguments", {})
        problem = validate(schemas[tool], arguments)
        if problem:
            return None, problem
        return _Outcome(actions=(ToolAction(tool, arguments),), text=text), ""

    @property
    def _final(self) -> str:
        return str(require(self._cfg, "final_tool"))

    # -- requests -------------------------------------------------------

    def _internal(self) -> dict[str, ToolSpec]:
        tools = {
            PLAN: ToolSpec(
                PLAN,
                "Split a non-trivial request into small steps, each "
                "needing one tool. Optional substeps are subtasks.",
                {
                    "type": "object",
                    "properties": {
                        "steps": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "title": {"type": "string"},
                                    "substeps": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                },
                                "required": ["title"],
                            },
                        }
                    },
                    "required": ["steps"],
                },
                self._plan,
            ),
            ASK: ToolSpec(
                ASK,
                "Ask the user exactly ONE question and wait for the answer.",
                {
                    "type": "object",
                    "properties": {"question": {"type": "string"}},
                    "required": ["question"],
                },
                self._ask,
            ),
        }
        max_depth = int(require(self._cfg, "max_delegate_depth"))
        if self._depth < max_depth:
            tools[DELEGATE] = ToolSpec(
                DELEGATE,
                "Give a separate, self-contained sub-task to a helper "
                "agent and receive its answer.",
                {
                    "type": "object",
                    "properties": {
                        "task": {"type": "string"},
                        "role": {"type": "string"},
                    },
                    "required": ["task"],
                },
                self._delegate,
            )
        return tools

    def _catalog(self) -> dict[str, ToolSpec]:
        return {**self._external, **self._internal()}

    def _visible(self, focus: str) -> list[ToolSpec]:
        narrowed = narrow_tools(list(self._external.values()), focus)
        return [*narrowed, *self._internal().values()]

    def _system(self, visible: list[ToolSpec]) -> str:
        lines = [*map(str, require(self._cfg, "rules"))]
        if self._web:
            lines.append("You may search the web when the answer needs it.")
        lines.extend(self._output_rules)
        lines.append(general_guidance())
        lines.append(skills_prompt())
        if self._protocol == _tooling.STRUCTURED_TEXT:
            lines.extend(map(str, require(self._cfg, "structured_protocol")))
            lines.extend(self._describe(t) for t in visible)
        return "\n".join(line for line in lines if line)

    @staticmethod
    def _describe(tool: ToolSpec) -> str:
        props = tool.input_schema.get("properties", {})
        required = set(tool.input_schema.get("required", ()))
        args = ", ".join(
            f"{n}{'' if n in required else '?'}: {p.get('type', 'any')}"
            for n, p in props.items()
        )
        return f"- {tool.name}({args}): {tool.description}"

    def _action_schema(self, visible: list[ToolSpec]) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "tool": {
                    "type": "string",
                    "enum": [*(t.name for t in visible), self._final],
                },
                "arguments": {"type": "object"},
                "answer": {"type": "string"},
            },
            "required": ["tool"],
        }

    def _head(self, task: str) -> str:
        cfg = self._cfg
        blocks = [f"TASK: {task}"]
        if self._memory:
            turn_chars = int(require(cfg, "memory_turn_chars"))
            rows = [
                f"- {_short(q, turn_chars)} -> {_short(a, turn_chars)}"
                for q, a in self._memory
            ]
            blocks.append("EARLIER:\n" + "\n".join(rows))
        if self._progress:
            lines = int(require(cfg, "progress_lines"))
            blocks.append("PROGRESS:\n" + "\n".join(self._progress[-lines:]))
        step = self._next_title()
        if step:
            blocks.append(f"CURRENT STEP: {step}")
        if self._steps:
            blocks.append(
                render_workflow(self._steps, self._stages, self._current)
            )
        return "\n\n".join(blocks)

    def _request(
        self,
        task: str,
        exchanges: list[list[dict[str, Any]]],
        visible: list[ToolSpec],
    ) -> ChatRequest:
        budget = int(require(self._cfg, "context_budget_chars"))
        kept: list[list[dict[str, Any]]] = []
        used = 0
        for exchange in reversed(exchanges):
            size = sum(len(turn["text"]) for turn in exchange)
            if kept and used + size > budget:
                break
            kept.append(exchange)
            used += size
        window = [turn for ex in reversed(kept) for turn in ex]
        native = self._protocol == _tooling.NATIVE
        return ChatRequest(
            system=self._system(visible),
            user="",
            model=self._model,
            max_tokens=int(require(self._cfg, "max_tokens")),
            stream=False,
            temperature=self._decoding.get("temperature"),
            seed=self._decoding.get("seed"),
            messages=({"role": "user", "text": self._head(task)}, *window),
            tools=tuple(
                {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                }
                for t in visible
            )
            if native
            else (),
            schema=None if native else self._action_schema(visible),
            web_search=self._web,
        )

    def _exchange(
        self, outcome: _Outcome, results: list[tuple[ToolAction, str]]
    ) -> list[dict[str, Any]]:
        if self._protocol == _tooling.NATIVE:
            calls = [
                {"id": a.call_id, "name": a.name, "arguments": a.arguments}
                for a, _ in results
            ]
            turns: list[dict[str, Any]] = [
                {"role": "assistant", "text": outcome.text, "calls": calls}
            ]
            turns.extend(
                {"role": "tool", "id": a.call_id, "name": a.name, "text": r}
                for a, r in results
            )
            return turns
        action, result = results[0]
        return [
            {"role": "assistant", "text": outcome.text, "calls": []},
            {"role": "user", "text": f"RESULT of {action.name}:\n{result}"},
        ]

    # -- cards and execution ---------------------------------------------

    def _card(self, card_id: str) -> TaskCard:
        return next(c for c in self.board.snapshot()[1] if c.id == card_id)

    def _next_title(self) -> str:
        for cid in self._leaves:
            card = self._card(cid)
            if card.status == "todo":
                return card.title
        return ""

    def _block_invalid(self, problem: str) -> None:
        assert self._root is not None
        card = self.board.add_card("invalid action", self.id, self._root.id)
        self.board.update(card.id, problem)
        self.board.move(card.id, "blocked")

    def _card_for(self, action: ToolAction) -> TaskCard:
        assert self._root is not None
        card: TaskCard | None = None
        if action.name not in _AD_HOC:
            while self._leaves and card is None:
                candidate = self._card(self._leaves.pop(0))
                if candidate.status == "todo":
                    card = candidate
        if card is None:
            card = self.board.add_card(
                _short(f"{action.name} {json.dumps(action.arguments)}", 80),
                self.id,
                self._root.id,
            )
        card = self.board.move(card.id, "doing")
        self._sync_parent(card)
        return card

    def _sync_parent(self, card: TaskCard) -> None:
        if card.parent_id is None or card.parent_id == (
            self._root.id if self._root else None
        ):
            return
        siblings = self.board.children(card.parent_id)
        if all(c.status == "done" for c in siblings):
            self.board.move(card.parent_id, "done")
        else:
            self.board.move(card.parent_id, "doing")

    def _run_actions(
        self, actions: tuple[ToolAction, ...]
    ) -> list[tuple[ToolAction, str]]:
        parallel = len(actions) > 1 and all(
            a.name == DELEGATE for a in actions
        )
        if parallel:
            with ThreadPoolExecutor(max_workers=len(actions)) as pool:
                texts = list(pool.map(self._run_one, actions))
        else:
            texts = [self._run_one(a) for a in actions]
        return list(zip(actions, texts, strict=True))

    def _run_one(self, action: ToolAction) -> str:
        card = self._card_for(action)
        result, ok = self._execute(action, card)
        limit = int(require(self._cfg, "max_result_chars"))
        result = _clip(result, limit)
        self.board.update(card.id, result)
        card = self.board.move(card.id, "done" if ok else "blocked")
        self._sync_parent(card)
        line = _short(result, int(require(self._cfg, "progress_line_chars")))
        self._progress.append(f"- {card.title}: {line}")
        return result

    def _execute(self, action: ToolAction, card: TaskCard) -> tuple[str, bool]:
        tool = self._catalog().get(action.name)
        if tool is None:
            known = ", ".join(sorted(self._catalog()))
            return (
                f"unknown tool {action.name!r}; use one of: {known}",
                False,
            )
        if action.error:
            return f"invalid arguments: {action.error}", False
        problem = validate(tool.input_schema, action.arguments)
        if problem:
            return f"invalid arguments: {problem}", False
        if tool.requires_confirmation and not (
            self._confirm and self._confirm(tool.name, action.arguments)
        ):
            return "refused: the user did not confirm this call", False
        self._local.card = card
        try:
            return str(tool.handler(**action.arguments)), True
        except TOOL_ERRORS as exc:
            return f"tool failed: {exc}", False

    # -- internal tools --------------------------------------------------

    def _plan(self, steps: list[dict[str, Any]]) -> str:
        assert self._root is not None
        total = 0
        for step in steps:
            card = self.board.add_card(
                str(step["title"]), self.id, self._root.id
            )
            subs = [str(s) for s in step.get("substeps", ())]
            if subs:
                for sub in subs:
                    leaf = self.board.add_card(sub, self.id, card.id)
                    self._leaves.append(leaf.id)
            else:
                self._leaves.append(card.id)
            total += max(1, len(subs))
        return f"plan created with {total} step(s); do them in order"

    def _ask(self, question: str) -> str:
        if question.count("?") > 1:
            raise ValueError("ask exactly one question")
        card: TaskCard = self._local.card
        self.board.move(card.id, "blocked")
        self.board.set_agent_status(self.id, "waiting")
        try:
            answer = self._dialogue.ask(self.id, question)
        finally:
            self.board.set_agent_status(self.id, "running")
        self.board.move(card.id, "doing")
        return answer

    def _delegate(self, task: str, role: str = "helper") -> str:
        card: TaskCard = self._local.card
        child = Agent(
            self._complete,
            self._entry,
            self._model,
            board=self.board,
            tools=list(self._external.values()),
            confirm=self._confirm,
            dialogue=self._dialogue,
            name=role,
            role=role,
            parent_id=self.id,
            parent_card_id=card.id,
            depth=self._depth + 1,
            max_steps=int(require(self._cfg, "child_max_steps")),
            output_rules=self._output_rules,
        )
        box: dict[str, Any] = {}

        def work() -> None:
            try:
                box["text"] = child.run(task)
            except (RuntimeError, ValueError, OSError, LookupError) as exc:
                box["error"] = exc

        worker = threading.Thread(target=work, name=f"agent-{child.id}")
        worker.start()
        worker.join()
        if "error" in box:
            raise box["error"]
        if self._failed(child.id):
            raise RuntimeError(f"sub-agent failed: {box['text']}")
        return str(box["text"])

    def _failed(self, agent_id: str) -> bool:
        agents = self.board.snapshot()[0]
        return any(a.id == agent_id and a.status == "failed" for a in agents)
