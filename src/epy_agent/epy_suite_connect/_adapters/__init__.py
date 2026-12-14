"""Adapters to other ePy Suite libraries."""

from epy_agent.epy_suite_connect._adapters._preferences import (
    preferred_model,
    preferred_provider,
)
from epy_agent.epy_suite_connect._adapters._registry import get_suite_info

__all__ = ["get_suite_info", "preferred_model", "preferred_provider"]
