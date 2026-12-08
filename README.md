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
