"""The provider and model preference that ePy Studio stores for the suite."""

from __future__ import annotations

__all__ = ["preferred_model", "preferred_provider"]


def preferred_provider() -> str:
    """Return the provider Studio chose for the whole suite."""
    from epy_export.epy_suite_connect import provider_prefs

    return provider_prefs.load().provider


def preferred_model() -> str:
    """Return the model Studio chose for the whole suite."""
    from epy_export.epy_suite_connect import provider_prefs

    return provider_prefs.load().model
