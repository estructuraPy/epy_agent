"""Canonical configuration loader for epy_draft.

This module is the only door to the ``.epyson`` data under ``_config/``
and to the bundled prompt assets under ``_config/_assets/``. No other
module builds a ``Path(__file__).parent`` and calls ``json.load`` or
``read_text`` for these files: a renamed catalog, an absent file, or a
missing key fails here, once, with a message that names what is missing.

Layout and primary keys
-----------------------
Every catalog declares a primary key whose value must equal its filename
stem, so a mis-copied or renamed file cannot silently resolve as
another::

    _config/<id>.epyson             -> "config_id"   == stem
    _config/defaults/<id>.epyson    -> "config_id"   == stem
    _config/_mappings/<id>.epyson   -> "mapping_id"  == stem

Identity header
---------------
Beyond the primary key, every catalog carries ``version``,
``description`` and ``audit_status``. :func:`_validate_header` enforces
all three. This is a deliberate strengthening over ``epy_ifc``, whose
own catalogs carry the primary key alone -- do not "align" epy_draft
down to it, and do not retrofit this check onto epy_ifc as a side
effect of touching this file.

Serialization
-------------
:func:`write_epyson` emits the suite's compact leaf layout: any dict or
list whose values are all scalars is written on one line, and only
containers holding further containers are indented. ``json.dump`` with
``indent=2`` expands every level and is never used for data a human
reads.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, cast

_SCALARS = (str, int, float, bool)

#: Identity keys that frame a settings catalog without being policy.
_SETTINGS_FRAME_KEYS = (
    "config_id",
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
"""The suite's closed set of audit states.

``unverified`` is **not** a member: ``housekeeper.py`` rejects it and no
catalog in the suite uses it. Authoring guidance -- which is what
epy_draft's own catalogs carry -- is ``n_a``; claiming ``verified`` for
it would be a false verification claim.
"""


def get_config_dir() -> Path:
    """Return the ``_config`` package directory hosting the epyson data."""
    return Path(__file__).resolve().parent


def _read(path: Path) -> dict[str, Any]:
    """Parse one epyson file, or raise naming the path that is missing."""
    if not path.is_file():
        raise FileNotFoundError(
            f"epyson catalog not found: {path}. Every value epy_draft "
            f"reads comes from _config/; there is no built-in fallback. "
            f"A missing bundled catalog means a broken install -- "
            f"reinstall the application."
        )
    with path.open(encoding="utf-8") as handle:
        data: object = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(
            f"epyson {path} must contain a JSON object at the top level, "
            f"got {type(data).__name__}."
        )
    # A JSON object always yields str keys; cast states that
    # invariant across the dynamic boundary json.load sits on.
    return cast('dict[str, Any]', data)


def _validate_id(
    data: dict[str, Any], key: str, stem: str, path: Path
) -> None:
    """Check the catalog's primary key against its own filename stem."""
    value = data.get(key)
    if value != stem:
        raise ValueError(
            f"epyson id mismatch in {path}: expected {key!r} == {stem!r}, "
            f"got {value!r}. The primary key must match the filename."
        )


def _validate_header(data: dict[str, Any], path: Path) -> None:
    """Check the identity header every epy_draft catalog must carry.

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


def load_config(config_id: str) -> dict[str, Any]:
    """Load ``_config/<config_id>.epyson``.

    Args:
        config_id: Filename stem, which must equal the file's
            ``config_id`` field.

    Returns:
        The parsed catalog.

    Raises:
        FileNotFoundError: If no such catalog exists.
        ValueError: If the identity header is wrong.
    """
    path = get_config_dir() / f"{config_id}.epyson"
    data = _read(path)
    _validate_id(data, "config_id", config_id, path)
    _validate_header(data, path)
    return data


def load_settings(name: str) -> dict[str, Any]:
    """Load one application-policy catalog.

    It is read from ``_config/_settings/<name>.epyson``.

    Policy is what is NOT a choice among catalog entries: token budgets,
    retrieval depth, rendering engines, the content floor. Which mapping
    CATALOG to use is a preselection, and lives in
    ``_mappings/defaults.epyson``.
    """
    path = get_config_dir() / "_settings" / f"{name}.epyson"
    data = _read(path)
    _validate_id(data, "config_id", name, path)
    # The policy, not the document: identity metadata (config_id/version/
    # audit_status/audit_notes/description/references) and the prose
    # siblings are the file's frame, and a caller that iterates the policy
    # must not walk over them.
    return {k: v for k, v in data.items()
            if not k.startswith("_") and k not in _SETTINGS_FRAME_KEYS}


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


def load_user_mapping(path: Path) -> dict[str, Any]:
    """Load a user-supplied overlay catalog from outside the package.

    The asymmetry against :func:`load_mapping` is deliberate and matches
    ``epy_slides._config._loader``: a missing **bundled** asset is a
    broken install and raises, while a malformed **user** artifact is
    reported to the caller so the UI can surface it and carry on.

    Args:
        path: The user's ``.epyson`` file.

    Returns:
        The parsed mapping.

    Raises:
        ValueError: If the file is unreadable, is not a JSON object, or
            fails the identity header. The caller is expected to show
            the message, not to substitute a default.
    """
    try:
        data = _read(path)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read user catalog {path}: {exc}") from exc
    _validate_id(data, "mapping_id", path.stem, path)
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
        if not isinstance(current, dict):
            path = ".".join([*walked, key])
            raise KeyError(
                f"Configuration key {path!r} is not published by this "
                f"catalog. Add it to the matching _config/*.epyson -- "
                f"there is no default for it."
            )
        level = cast('dict[str, Any]', current)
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

    Read here rather than delegated, and that is the point of the
    function. The canonical reader lives in ``epy_analysis``, and
    importing it costs this application the entire structural analysis
    engine: numpy, pandas and matplotlib arrive behind it. In a source
    checkout nobody notices. In the frozen bundle -- where those three
    are excluded, because a document suite that ships them grew to
    6.7 GB -- the window could not be built at all, and the application
    died on start with "No module named 'numpy'".

    The file being read is THIS package's own, in THIS package's
    ``_config``. Reaching into a sibling to read it was the odd part.

    The refusals are kept, because they are what makes a typo in a
    catalog surface here instead of much later:

    Args:
        role: Role declared by ``_mappings/defaults.epyson``
            (for example ``"prompt_parts_mapping"``).

    Returns:
        The catalog id the defaults file points at.

    Raises:
        KeyError: When the file is absent, or names no such role --
            listing the roles it does declare.
        ValueError: When the file does not carry the expected
            ``mapping_id``, which means something else was read.
    """
    path = get_config_dir() / "_mappings" / "defaults.epyson"
    if not path.is_file():
        raise KeyError(
            f"no preselection catalog at {path}. Every value this "
            f"application reads comes from _config/; a missing bundled "
            f"catalog means a broken install."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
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
    recommended = cast('dict[str, Any]', raw)
    if role not in recommended:
        known = ", ".join(sorted(recommended))
        raise KeyError(
            f"{path} declares no role {role!r}; it declares: {known}."
        )
    return str(recommended[role])


def get_assets_dir() -> Path:
    """Return the bundled ``_config/_assets`` directory."""
    return get_config_dir() / "_assets"


def user_config_home() -> Path:
    """Return the writable, per-user directory for overlays.

    ``EPY_DRAFT_CONFIG_HOME`` overrides the platform CONFIGURATION ROOT,
    exactly as ``_core._prompts.library._config_home`` reads it, so an
    overlay and the user's own prompts share one root. The application
    directory (``epy_draft``) is appended here. The directory is not
    created; :func:`write_epyson` creates it on demand.
    """
    override = os.environ.get("EPY_DRAFT_CONFIG_HOME")
    if override:
        root = Path(override)
    elif sys.platform.startswith("win"):
        appdata = os.environ.get("APPDATA")
        root = (
            Path(appdata) if appdata
            else Path.home() / "AppData" / "Roaming"
        )
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Preferences"
    else:
        root = Path(
            os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))
        )
    return root / "epy_draft"


_OVERLAY_DIRS: dict[str, str] = {
    "mapping": "_mappings",
    "settings": "_settings",
    "preset": "_presets",
}


def user_overlay_path(family: str, catalog_id: str) -> Path:
    """Return where a user overlay for one catalog would live.

    Mirrors the bundled layout under :func:`user_config_home`, so a user
    overlay for ``_mappings/products.epyson`` sits at
    ``<config home>/_mappings/products.epyson``.

    Args:
        family: ``mapping``, ``settings`` or ``preset``.
        catalog_id: The filename stem.

    Returns:
        The path an overlay for this catalog would sit at, whether or
        not anything is written there yet.

    Raises:
        ValueError: If the family is unknown.
    """
    if family not in _OVERLAY_DIRS:
        raise ValueError(
            f"unknown catalog family {family!r}; use one of "
            f"{tuple(_OVERLAY_DIRS)}."
        )
    return user_config_home() / _OVERLAY_DIRS[family] / f"{catalog_id}.epyson"


def read_asset_text(*parts: str) -> str:
    """Read one bundled asset as UTF-8 text.

    Args:
        *parts: Path components below ``_config/_assets``.

    Returns:
        The file's text.

    Raises:
        FileNotFoundError: If the asset is absent, which means a broken
            install rather than a recoverable condition.
    """
    path = get_assets_dir().joinpath(*parts)
    if not path.is_file():
        raise FileNotFoundError(
            f"Bundled asset not found: {path}. This is a broken install "
            f"-- reinstall the application."
        )
    return path.read_text(encoding="utf-8")


def list_bundled_prompts() -> list[Path]:
    """List the prompt Markdown files shipped inside the package.

    Returns:
        Every ``.md`` under ``_config/_assets/prompts``, sorted by stem.
        Never empty in a sound install; an empty result is reported by
        the caller rather than silently accepted.
    """
    prompts_dir = get_assets_dir() / "prompts"
    if not prompts_dir.is_dir():
        raise FileNotFoundError(
            f"Bundled prompt directory not found: {prompts_dir}. This is "
            f"a broken install -- reinstall the application."
        )
    return sorted(prompts_dir.glob("*.md"), key=lambda p: p.stem)


def list_bundled_rubrics() -> list[Path]:
    """List the rubric files shipped inside the package.

    Returns:
        Every rubric under ``_config/_assets/rubrics``, sorted by stem.
        Unlike prompts, a sound install may ship none -- a user may run
        with their own rubrics only -- so an empty or absent directory is
        a valid answer, not a broken install.
    """
    rubrics_dir = get_assets_dir() / "rubrics"
    if not rubrics_dir.is_dir():
        return []
    return sorted(rubrics_dir.glob("*.md"), key=lambda p: p.stem)


def list_bundled_pipelines() -> list[Path]:
    """List the example pipelines shipped inside the package.

    Returns:
        Every ``.epyaml`` under ``_config/_assets/pipelines``, sorted by
        stem. Two ship: the course and the offer, which are the two
        real processes this vocabulary was measured against.

    Raises:
        FileNotFoundError: If the directory is absent, which means a
            broken install -- the same answer :func:`list_bundled_prompts`
            gives, and for the same reason.
    """
    pipelines_dir = get_assets_dir() / "pipelines"
    if not pipelines_dir.is_dir():
        raise FileNotFoundError(
            f"Bundled pipeline directory not found: {pipelines_dir}. "
            f"This is a broken install -- reinstall the application."
        )
    return sorted(pipelines_dir.glob("*.epyaml"), key=lambda p: p.stem)


def _is_scalar(value: Any) -> bool:
    """Report whether ``value`` is a scalar that may sit on a leaf line."""
    return value is None or isinstance(value, _SCALARS)


def _is_flat_list(value: Any) -> bool:
    """Report whether ``value`` is a list that holds only scalars."""
    if not isinstance(value, (list, tuple)):
        return False
    return all(_is_scalar(item) for item in cast("list[Any]", value))


def _is_leaf(value: Any) -> bool:
    """Report whether a container is written on one line.

    A dict is a leaf when every value is a scalar or a flat list of
    scalars; a list is a leaf when every item is. A container holding a
    further dict, or a list nested two deep, is expanded.
    """
    if isinstance(value, dict):
        mapping = cast("dict[str, Any]", value)
        return all(
            _is_scalar(item) or _is_flat_list(item)
            for item in mapping.values()
        )
    if isinstance(value, (list, tuple)):
        sequence = cast("list[Any]", value)
        return all(
            _is_scalar(item) or _is_flat_list(item) for item in sequence
        )
    return False


def _dump(value: Any, level: int) -> str:
    """Render one node of the compact leaf layout at nesting ``level``."""
    pad = "  " * level
    inner_pad = "  " * (level + 1)
    if _is_scalar(value):
        return json.dumps(value, ensure_ascii=False)
    if _is_leaf(value):
        return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))
    if isinstance(value, dict):
        mapping = cast("dict[str, Any]", value)
        items = [
            f"{inner_pad}{json.dumps(str(key), ensure_ascii=False)}: "
            f"{_dump(item, level + 1)}"
            for key, item in mapping.items()
        ]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if isinstance(value, (list, tuple)):
        sequence = cast("list[Any]", value)
        items = [
            f"{inner_pad}{_dump(item, level + 1)}" for item in sequence
        ]
        return "[\n" + ",\n".join(items) + f"\n{pad}]"
    raise TypeError(
        f"{type(value).__name__} is not epyson-serializable; convert it "
        f"to a scalar, dict or list before writing."
    )


def dumps_epyson(data: dict[str, Any]) -> str:
    """Serialize ``data`` in the suite's compact leaf layout.

    A nested dict whose values are all scalars or flat lists of scalars,
    and a nested list whose items are, is emitted on one line; only
    containers holding further containers are indented two spaces. The
    top-level object is always expanded -- it is the outer container
    that holds the leaves, never a leaf itself. ``null`` is a scalar,
    non-ASCII text is written as is, and the text ends with exactly one
    newline. This body is kept identical in epy_analysis, epy_draft and
    epy_quoting; each repository pins it with the same inlined fixtures.

    Args:
        data: The mapping to serialize.

    Returns:
        The epyson text, newline-terminated.
    """
    if not data:
        return "{}\n"
    items = [
        f"  {json.dumps(str(key), ensure_ascii=False)}: {_dump(value, 1)}"
        for key, value in data.items()
    ]
    return "{\n" + ",\n".join(items) + "\n}\n"


def write_epyson(data: dict[str, Any], path: Path) -> Path:
    """Write ``data`` to ``path`` in the compact leaf layout.

    Parent directories are created. This is the only sanctioned way for
    epy_draft to emit an epyson file.

    Args:
        data: The mapping to serialize.
        path: Destination file.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_epyson(data), encoding="utf-8")
    return path


def read_epyson(path: Path) -> dict[str, Any]:
    """Parse an epyson file written by :func:`write_epyson`.

    Args:
        path: File to read.

    Returns:
        The parsed mapping.
    """
    return _read(path)
