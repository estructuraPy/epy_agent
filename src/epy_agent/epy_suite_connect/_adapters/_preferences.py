"""The provider and model the suite prefers, local first.

A choice stored by ePy Studio wins. With none stored, the agent's own
default applies: the local provider declared in ``_config``. A hosted
provider is never chosen on the user's behalf.
"""

from __future__ import annotations

from epy_agent._core._loaders._loader import load_settings, require

_STORED = "provider.json"


def _stored() -> bool:
    """Return whether Studio stored a provider choice for the suite."""
    from epy_export.epy_suite_connect import provider_prefs

    return (provider_prefs.config_home() / _STORED).is_file()


def default_provider() -> str:
    """Return the local provider the agent starts with."""
    return str(require(load_settings("app"), "default_provider"))


def preferred_provider() -> str:
    """Return the stored provider, or the local default when none is."""
    if not _stored():
        return default_provider()
    from epy_export.epy_suite_connect import provider_prefs

    return provider_prefs.load().provider


def preferred_model() -> str:
    """Return the stored model, or an empty string when none is stored.

    An empty model means "resolve the provider's first model", which
    ``default_model`` does for a local server with whatever is pulled.
    """
    if not _stored():
        return ""
    from epy_export.epy_suite_connect import provider_prefs

    return provider_prefs.load().model
