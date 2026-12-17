# Publishing tools and skills to epy_agent

epy_agent is a general agent. It knows no library by name: any installed
package can give it tools and skills. This page is the contract.

## Tools

A tool is a `ToolSpec` (import it from `epy_agent.epy_suite_connect`):

| Field | Meaning |
| --- | --- |
| `name` | Unique, stable name. |
| `description` | One or two sentences saying what the tool does. Small models choose by this text; keep it concrete. |
| `input_schema` | JSON Schema of the arguments. Must be `{"type": "object", ...}`. |
| `handler` | Callable invoked with the arguments as keywords. Returns text or JSON-serializable data. |
| `requires_confirmation` | `True` when the user must approve each call (writes, deletions, long runs). |

```python
from epy_agent.epy_suite_connect import ToolSpec

def word_count(text: str) -> int:
    return len(text.split())

WORD_COUNT = ToolSpec(
    name="word_count",
    description="Count the words of a text.",
    input_schema={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
    handler=word_count,
)
```

## Skills

A skill is a `SkillSpec`: a `name`, a one-line `trigger` saying when to use it,
and a Markdown `body` (a string, or a function returning one). Only the name and
trigger enter the prompt; the model fetches the body with the `load_skill` tool
when the task calls for it. Keep triggers short and the body complete: a skill
is the place for procedures, conventions and examples.

```python
from importlib.resources import files
from epy_agent.epy_suite_connect import SkillSpec

REPORT_SKILL = SkillSpec(
    name="write_report",
    trigger="Use when asked to draft or restructure a report.",
    body=lambda: files("my_pkg").joinpath("skills/write_report.md").read_text("utf-8"),
)
```

## Discovery

Declare the objects as entry points; epy_agent reads them with
`importlib.metadata.entry_points`. An entry point may name a spec, an iterable of
specs, or a function that returns either (the function runs lazily, so import
heavy modules inside the handlers, not at module level).

```toml
[project.entry-points."epy_agent.tools"]
my_pkg = "my_pkg.epy_suite_connect:agent_tools"

[project.entry-points."epy_agent.skills"]
my_pkg = "my_pkg.epy_suite_connect:agent_skills"
```

Recommended form for a library (learned from the epy_structure pilot):

- **Point the entry point at a function, not at a module-level list.** The
  function imports `epy_agent.epy_suite_connect` inside its body and returns the
  specs. A module-level `TOOLS` list would force an eager `import epy_agent`, and
  the library must import without epy_agent installed. Publish the function on
  the library's own `epy_suite_connect` door.
- **Specs must be `ToolSpec` / `SkillSpec` instances.** Plain dicts are refused.
- **The handler's signature is its schema.** `**kwargs` is not allowed, so the
  keyword names must match the schema properties exactly. Keep arguments to
  paths, ids and numbers, and let the library's own door do the work.
- **Set `requires_confirmation`** on every tool that writes files or runs for a
  long time, and say in the description when a tool is slow.
- **Refuse unknown standard ids by name** in the handler. The description must
  tell the model not to substitute another edition.
- **Entry points need an installed package.** An editable install must be
  reinstalled after adding them, and `PYTHONPATH` alone does not expose them.
  Test by calling the function and through `register_tools` / `register_skills`.
- **Tests require epy_agent** through the `dev` extra. Do not use skip or
  `importorskip` marks. On Python 3.10 there is no `tomllib`, so check the
  entry-point strings by resolving them, not by parsing `pyproject.toml`.

An application that embeds the agent can register directly instead:

```python
from epy_agent.epy_suite_connect import register_skills, register_tools

register_tools([WORD_COUNT])
register_skills([REPORT_SKILL])
```

Names must be unique across everything installed and registered; a clash raises
`PluginError`. The name `load_skill` is reserved.

## What the agent does with them

- `available_tools()` returns the catalogue (with `load_skill` when any skill
  exists); `available_skills()` and `skills_prompt()` give the skill list.
- When the catalogue is larger than `tool_budget` (declared in
  `_config/_settings/plugins.epyson`), `narrow_tools(tools, request)` keeps the
  tools whose name and description share the most words with the request, so a
  small local model sees a short list. Write descriptions that use the words a
  user would use.
- `general_guidance()` returns the general prompt text (Markdown writing,
  asking and answering), declared in `_config/_prompts/`.

## Result contract (what a handler returns)

The agent cites what tools return and never invents a value, so a handler
must make that possible:

- Return short text or JSON, at most `max_result_chars` characters (longer
  results are cut with a `[truncated]` mark). Put the answer first.
- End every result that carries a computed or looked-up value with a line
  `source: <document, clause or trace>`. The agent copies it into its answer.
  A value without a source is reported as "not on file".
- Raise `ValueError`, `LookupError` or `OSError` with a message naming the
  missing or wrong input; the agent shows it to the model, which then asks the
  user one question or corrects the call. Never return a guessed default.
- A handler runs on the agent's worker thread. A host that needs the call on
  its own thread (for example a GUI main thread) wraps it inside the handler.

## Integration recipes

Each library publishes its own functions on its `epy_suite_connect` door and
names them in the two entry-point groups. epy_agent depends on none of them.

- **Writing Markdown.** Tools `read_markdown(path)`, `write_markdown(path,
  text)` (confirmation required) and `list_markdown(folder)`. The agent's
  general guidance already carries the Markdown style rules.
- **Driving a structure library (for example epy_structure).** Tools take a
  project path and ids, never geometry blobs: `list_members(project)`,
  `describe_member(project, member_id)`, `run_check(project, member_id,
  standard_id)`. A check refuses an unknown `standard_id` by name and lists
  the known ones in the error text.
- **Working in Blender.** The add-on registers tools with `register_tools`
  (`list_objects`, `select_object(name)`, `set_property(name, key, value)`,
  `render_view(path)`), marks writes and renders as `requires_confirmation`,
  and runs the loop on a worker thread; each handler schedules its Blender
  call on the main thread and returns when it has finished. The model
  provider stays the user's choice (local by default).
