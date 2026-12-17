"""Adapters to other ePy Suite libraries."""

from epy_agent.epy_suite_connect._adapters._knowledge import (
    general_guidance,
)
from epy_agent.epy_suite_connect._adapters._plugins import (
    LOAD_SKILL,
    SKILLS_GROUP,
    TOOLS_GROUP,
    PluginError,
    SkillSpec,
    ToolSpec,
    available_skills,
    available_tools,
    narrow_tools,
    register_skills,
    register_tools,
    skills_prompt,
    unregister_all,
)
from epy_agent.epy_suite_connect._adapters._preferences import (
    preferred_model,
    preferred_provider,
)
from epy_agent.epy_suite_connect._adapters._registry import get_suite_info

__all__ = [
    "LOAD_SKILL",
    "SKILLS_GROUP",
    "TOOLS_GROUP",
    "PluginError",
    "SkillSpec",
    "ToolSpec",
    "available_skills",
    "available_tools",
    "general_guidance",
    "get_suite_info",
    "narrow_tools",
    "preferred_model",
    "preferred_provider",
    "register_skills",
    "register_tools",
    "skills_prompt",
    "unregister_all",
]
