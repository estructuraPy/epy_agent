"""The only channel between epy_agent and the other ePy Suite libraries."""

from epy_agent.epy_suite_connect._adapters import (
    get_suite_info,
    preferred_model,
    preferred_provider,
)

__all__ = ["get_suite_info", "preferred_model", "preferred_provider"]
