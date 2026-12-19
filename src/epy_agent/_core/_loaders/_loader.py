"""Canonical configuration loader for epy_agent.

This module is the only door to the ``.epyson`` data under ``_config/``.
No other module builds a ``Path(__file__).parent`` and calls
``json.load`` or ``read_text`` for these files: a renamed catalog, an
absent file, or a missing key fails here, once, with a message that
names what is missing.

Layout and primary keys
-----------------------
Every catalog declares, as its FIRST key, the singular of its folder plus
``_id``, and its value must equal the filename stem, so a mis-copied or
renamed file cannot silently resolve as another::

    _config/_settings/<id>.epyson   -> "setting_id"  == stem
    _config/_mappings/<id>.epyson   -> "mapping_id"  == stem
    _config/_prompts/<id>.epyson    -> "prompt_id"   == stem

Mapping catalogs also carry ``version``, ``description`` and
``audit_status``; :func:`_validate_header` enforces all three.

User edits
----------
The files are read through the suite's ``ConfigStore`` (the
``epy_kepygit`` door): a user may add, remove or edit an entry, and the
edit lives in a key-level overlay under :func:`user_config_home`, never in
the shipped package. The store's functions are published unchanged on the
door and the public API.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, cast

from epy_kepygit.epy_suite_connect import ConfigEntryError, ConfigStore

#: Identity keys that frame a settings catalog without being policy.
_SETTINGS_FRAME_KEYS = (
    "setting_id",
    "version",
    "audit_status",
    "audit_notes",
    "description",
    "references",
)

_SEMVER = re.compile(r"^\d+\.\d+\.\d+$")

_MIN_DESCRIPTION_CHARS = 20

VALID_AUDIT_STATUS = frozenset(
    {"verified", "partial", "needs_source_verification", "n_a"}
)
"""The suite's closed set of audit states."""


def get_config_dir() -> Path:
    """Return the ``_config`` package directory hosting the epyson data."""
    return Path(__file__).resolve().parents[2] / "_config"


_STORE = ConfigStore("epy_agent", get_config_dir())

config_file = _STORE.file
config_glob = _STORE.glob
read_epyson = _STORE.read_file
config_categories = _STORE.categories
config_catalogue = _STORE.catalogue
list_config = _STORE.list_config
read_config = _STORE.read_config
write_config = _STORE.write_config
set_config_value = _STORE.set_config_value
reset_config = _STORE.reset_config
remove_config = _STORE.remove_config
config_schema = _STORE.config_schema
user_config_home = _STORE.user_home
clear_config_caches = _STORE.clear_caches

__all__ = [
    "ConfigEntryError",
    "clear_config_caches",
    "config_catalogue",
    "config_file",
    "config_glob",
    "config_categories",
    "config_schema",
    "default_mapping_id",
    "get_config_dir",
    "list_config",
    "load_mapping",
    "load_settings",
    "read_config",
    "read_epyson",
    "remove_config",
    "require",
    "reset_config",
    "set_config_value",
    "user_config_home",
    "write_config",
]


def _read(path: Path) -> dict[str, Any]:
    """Parse one epyson file (with the user's overlay), or raise naming it."""
    path = _STORE.file(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"epyson catalog not found: {path}. Every value epy_agent "
            f"reads comes from _config/; there is no built-in fallback. "
            f"A missing bundled catalog means a broken install -- "
            f"reinstall the application."
        )
    data: object = _STORE.read_file(path)
    if not isinstance(data, dict):
        raise ValueError(
            f"epyson {path} must contain a JSON object at the top level, "
            f"got {type(data).__name__}."
        )
    # A JSON object always yields str keys; cast states that
    # invariant across the dynamic boundary the JSON reader sits on.
    return cast("dict[str, Any]", data)


def _validate_id(
    data: dict[str, Any], key: str, stem: str, path: Path
) -> None:
    """Check the catalog's primary key: first, and equal to the stem."""
    first = next(iter(data), None)
    if first != key:
        raise ValueError(
            f"epyson id key in {path}: the first key must be {key!r}, "
            f"found {first!r}."
        )
    value = data[key]
    if value != stem:
        raise ValueError(
            f"epyson id mismatch in {path}: expected {key!r} == {stem!r}, "
            f"got {value!r}. The primary key must match the filename."
        )


def _validate_header(data: dict[str, Any], path: Path) -> None:
    """Check the identity header every mapping catalog must carry.

    Args:
        data: The parsed catalog.
        path: Its source path, for the error message.

    Raises:
        ValueError: If ``version`` is not semver, ``description`` is
            missing or too short to say anything, or ``audit_status`` is
            outside the suite's closed set.
    """
    version = data.get("version")
    if not isinstance(version, str) or not _SEMVER.match(version):
        raise ValueError(
            f"epyson {path} declares version {version!r}; a "
            f"MAJOR.MINOR.PATCH string is required."
        )
    description = data.get("description")
    if (
        not isinstance(description, str)
        or len(description.strip()) < _MIN_DESCRIPTION_CHARS
    ):
        raise ValueError(
            f"epyson {path} needs a 'description' of at least "
            f"{_MIN_DESCRIPTION_CHARS} characters saying what the "
            f"catalog is for."
        )
    status = data.get("audit_status")
    if status not in VALID_AUDIT_STATUS:
        raise ValueError(
            f"epyson {path} declares audit_status {status!r}; allowed "
            f"values are {sorted(VALID_AUDIT_STATUS)}."
        )


def load_settings(name: str) -> dict[str, Any]:
    """Load one application-policy catalog.

    It is read from ``_config/_settings/<name>.epyson``.

    Policy is what is NOT a choice among catalog entries: timeouts,
    retries, error-body bounds. Which mapping catalog to use is a
    preselection, and lives in ``_mappings/defaults.epyson``.

    Args:
        name: Filename stem, which must equal the file's ``setting_id``.

    Returns:
        The policy keys, without the identity frame or the ``_`` prose.
    """
    path = get_config_dir() / "_settings" / f"{name}.epyson"
    data = _read(path)
    _validate_id(data, "setting_id", name, path)
    # The policy, not the document: identity metadata and the prose
    # siblings are the file's frame, and a caller that iterates the
    # policy must not walk over them.
    return {
        k: v
        for k, v in data.items()
        if not k.startswith("_") and k not in _SETTINGS_FRAME_KEYS
    }


def load_mapping(mapping_id: str) -> dict[str, Any]:
    """Load ``_config/_mappings/<mapping_id>.epyson``.

    Args:
        mapping_id: Filename stem, which must equal the file's
            ``mapping_id`` field.

    Returns:
        The parsed mapping catalog.
    """
    path = get_config_dir() / "_mappings" / f"{mapping_id}.epyson"
    data = _read(path)
    _validate_id(data, "mapping_id", mapping_id, path)
    _validate_header(data, path)
    return data


def require(data: dict[str, Any], *keys: str) -> Any:
    """Read a nested catalog value, or raise naming the missing key.

    The single sanctioned way for code to reach a configured value.
    ``data.get(key, <literal>)`` is banned: a magic literal standing in
    for an absent catalog entry is a hardcoded value wearing a disguise.

    Args:
        data: A catalog loaded through this module.
        *keys: One key per nesting level.

    Returns:
        The configured value.

    Raises:
        KeyError: If any level of the path is absent.
    """
    if not keys:
        raise KeyError("require() needs at least one key")
    current: Any = data
    walked: list[str] = []
    for key in keys:
        level = (
            cast("dict[str, Any]", current)
            if isinstance(current, dict)
            else {}
        )
        if key not in level:
            path = ".".join([*walked, key])
            raise KeyError(
                f"Configuration key {path!r} is not published by this "
                f"catalog. Add it to the matching _config/*.epyson -- "
                f"there is no default for it."
            )
        walked.append(key)
        current = level[key]
    return current


def default_mapping_id(role: str) -> str:
    """Resolve a catalog role to its id via ``_mappings/defaults.epyson``.

    Args:
        role: Role declared by ``_mappings/defaults.epyson``
            (for example ``"providers_mapping"``).

    Returns:
        The catalog id the defaults file points at.

    Raises:
        KeyError: When the file is absent, or names no such role --
            listing the roles it does declare.
        ValueError: When the file does not carry the expected
            ``mapping_id``, or has no ``recommended`` map.
    """
    path = _STORE.file(get_config_dir() / "_mappings" / "defaults.epyson")
    if not path.is_file():
        raise KeyError(
            f"no preselection catalog at {path}. Every value this "
            f"application reads comes from _config/; a missing bundled "
            f"catalog means a broken install."
        )
    data = _STORE.read_file(path)
    if data.get("mapping_id") != "defaults":
        raise ValueError(
            f"{path} must carry 'mapping_id': 'defaults' -- a "
            f"preselection is keyed by the family of the space it "
            f"belongs to (got {data.get('mapping_id')!r})."
        )
    raw = data.get("recommended")
    if not isinstance(raw, dict):
        raise ValueError(
            f"{path} must carry a 'recommended' map of role -> id "
            f"(got {type(raw).__name__})."
        )
    # A JSON object always yields str keys; cast states that
    # invariant across the dynamic boundary json.loads sits on.
    recommended = cast("dict[str, Any]", raw)
    if role not in recommended:
        known = ", ".join(sorted(recommended))
        raise KeyError(
            f"{path} declares no role {role!r}; it declares: {known}."
        )
    return str(recommended[role])
