"""Tests for the step-by-step guide read from declared steps."""

from __future__ import annotations

import pytest

from epy_agent._assistant._sessions.guide import (
    read_declared,
    render_workflow,
)

# A declared workflow, as an application publishes it for its
# WorkflowGuide panel: nothing here belongs to epy_agent.
STEPS = (
    ("Receive", "Read the client message."),
    ("Quote", "Price the scope."),
    ("Project", "Open the project."),
)
STAGES = ((0, "Outreach"), (1, "Quoting"), (2, "Project"))


def test_the_first_step_names_itself_and_the_next_action() -> None:
    text = render_workflow(STEPS, STAGES, 0)
    assert "STAGE: Outreach" in text
    assert "CURRENT STEP 1 of 3: Receive" in text
    assert "INSTRUCTION: Read the client message." in text
    assert (
        "NEXT ACTION: when this step is done, go to step 2 of 3, Quote: "
        "Price the scope." in text
    )
    assert "DONE" not in text


def test_a_middle_step_lists_the_finished_titles_only() -> None:
    text = render_workflow(STEPS, STAGES, 1)
    assert "STAGE: Quoting" in text
    assert "DONE: Receive" in text
    assert "Read the client message" not in text
    assert "Open the project." in text


def test_the_last_step_has_no_next_action() -> None:
    text = render_workflow(STEPS, STAGES, 2)
    assert "NEXT ACTION: none, this is the last step." in text
    assert "DONE: Receive; Quote" in text


def test_steps_without_stages_or_instructions_still_render() -> None:
    text = render_workflow((("One", ""), ("Two", "")), (), 0)
    assert "STAGE" not in text
    assert "INSTRUCTION" not in text
    assert text.endswith("go to step 2 of 2, Two")


def test_the_block_does_not_grow_with_the_workflow_length() -> None:
    long = tuple((f"S{i}", "x" * 50) for i in range(200))
    assert len(render_workflow(long, (), 100)) < 1500


@pytest.mark.parametrize(
    ("steps", "current", "message"),
    [
        ((), 0, "declares no steps"),
        ((("", "x"),), 0, "step 1 has no title"),
        (STEPS, 3, "outside the 3 declared"),
        (STEPS, -1, "outside the 3 declared"),
    ],
)
def test_an_undeclared_or_invalid_workflow_is_refused_by_name(
    steps: tuple[tuple[str, str], ...], current: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        render_workflow(steps, (), current)


def test_the_declared_mapping_is_read_into_typed_values() -> None:
    raw = {
        "steps": [["A", "a"], ("B", "b")],
        "stages": [[0, "S"]],
        "current_step": 1,
    }
    assert read_declared(raw) == ((("A", "a"), ("B", "b")), ((0, "S"),), 1)


def test_nothing_declared_means_no_guidance() -> None:
    assert read_declared({}) == ((), (), 0)


@pytest.mark.parametrize(
    "raw",
    [
        {"steps": ["x"]},
        {"steps": 3},
        {"stages": [("a", "b")]},
        {"current_step": "two"},
    ],
)
def test_a_malformed_declaration_is_refused(raw: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="malformed"):
        read_declared(raw)
