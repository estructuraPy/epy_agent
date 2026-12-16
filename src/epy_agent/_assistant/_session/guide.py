"""Step-by-step guidance from the steps an application declares.

Every ePy application publishes its own workflow (the steps and stages
its ``WorkflowGuide`` panel shows). This module holds none of them: the
caller passes the declared steps, the stages and the index of the
current step, and gets back one bounded prompt block that names the
current step and the next action. The assistant then guides the user
along the application's own sequence instead of inventing one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["Stage", "Step", "read_declared", "render_workflow"]

Step = tuple[str, str]
"""``(title, instruction)`` of one declared step."""

Stage = tuple[int, str]
"""``(first step index, title)`` of one declared stage."""


def _stage_of(stages: Sequence[Stage], index: int) -> str:
    """Return the title of the stage that contains step ``index``."""
    title = ""
    for first, name in sorted(stages):
        if first <= index:
            title = name
    return title


def render_workflow(
    steps: Sequence[Step],
    stages: Sequence[Stage],
    current: int,
) -> str:
    """Return the prompt block that places the user in the workflow.

    Only the current and the next step carry their instruction; the
    finished steps appear as titles and the later ones are left out, so
    the block stays small however long the workflow is.

    Args:
        steps: Declared ``(title, instruction)`` pairs, in order.
        stages: Declared ``(first step index, title)`` pairs.
        current: Zero-based index of the step the user is on.

    Returns:
        The text block for the assistant prompt.

    Raises:
        ValueError: If no step is declared, a step has no title, or
            ``current`` is outside the declared steps.
    """
    if not steps:
        raise ValueError(
            "the workflow declares no steps; the application must pass "
            "its own steps to guide the user."
        )
    for number, (title, _) in enumerate(steps, start=1):
        if not title.strip():
            raise ValueError(f"workflow step {number} has no title.")
    if not 0 <= current < len(steps):
        raise ValueError(
            f"current step {current} is outside the {len(steps)} declared "
            "steps."
        )
    total = len(steps)
    title, instruction = steps[current]
    lines = ["WORKFLOW GUIDE (steps declared by the application):"]
    stage = _stage_of(stages, current)
    if stage:
        lines.append(f"STAGE: {stage}")
    lines.append(f"CURRENT STEP {current + 1} of {total}: {title}")
    if instruction:
        lines.append(f"INSTRUCTION: {instruction}")
    if current + 1 < total:
        next_title, next_instruction = steps[current + 1]
        action = f"step {current + 2} of {total}, {next_title}"
        if next_instruction:
            action += f": {next_instruction}"
        lines.append(f"NEXT ACTION: when this step is done, go to {action}")
    else:
        lines.append("NEXT ACTION: none, this is the last step.")
    if current:
        done = "; ".join(name for name, _ in steps[:current])
        lines.append(f"DONE: {done}")
    return "\n".join(lines)


def read_declared(
    raw: Mapping[str, Any],
) -> tuple[tuple[Step, ...], tuple[Stage, ...], int]:
    """Read the workflow an application declares in its context mapping.

    The application publishes ``steps`` (``(title, instruction)`` pairs),
    optional ``stages`` (``(first step index, title)`` pairs) and
    ``current_step`` (zero-based). Nothing declared means no guidance.

    Args:
        raw: The mapping the application's context provider returned.

    Returns:
        The steps, the stages and the current step index.

    Raises:
        ValueError: If a step or a stage is not a pair of the declared
            shape.
    """
    try:
        steps = tuple((str(a), str(b)) for a, b in raw.get("steps") or ())
        stages = tuple((int(a), str(b)) for a, b in raw.get("stages") or ())
        current = int(raw.get("current_step") or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "the declared workflow is malformed: steps must be (title, "
            "instruction) pairs, stages (first index, title) pairs and "
            f"current_step an integer ({exc})."
        ) from exc
    return steps, stages, current
