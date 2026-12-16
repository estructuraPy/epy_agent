# epy_agent

Autonomous agent for the ePy suite: chat, registered tools and short-term
memory. Public library; every `epy_*` app uses it instead of owning an
assistant.

```python
from epy_agent import Agent

agent = Agent(complete)
agent.register_tool("add", lambda a, b: a + b, "suma dos enteros")
agent.run("cuanto es 2+3")
```

## Step-by-step guidance

An application declares its own steps (the same pairs its
`WorkflowGuide` panel shows) and the agent guides along them; nothing is
built in.

```python
agent.set_workflow(
    [("Receive", "Read the message."), ("Quote", "Price the scope.")],
    stages=[(0, "Outreach"), (1, "Quoting")],
)
agent.go_to_step(1)  # the system prompt names the step and the next action
```

For the assistant panel, the context provider may return `steps`,
`stages` and `current_step` next to `document` and `selection`.

## Cost

The system prompt is identical on every turn and the document travels
as a stable prefix (`context`). Providers whose catalog entry declares
`prompt_cache` (Anthropic) mark both cacheable; the others receive the
same text joined. History, tool results and the document are bounded.
