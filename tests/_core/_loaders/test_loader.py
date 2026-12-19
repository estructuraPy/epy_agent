"""Tests for the epyson configuration loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from epy_agent._core._loaders import _loader

_GOOD_HEADER: dict[str, Any] = {
    "version": "1.2.3",
    "description": "A catalog that says what it is for.",
    "audit_status": "n_a",
}


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the loader at an empty temporary ``_config`` tree."""
    monkeypatch.setattr(_loader, "get_config_dir", lambda: tmp_path)
    return tmp_path


def _write(root: Path, relative: str, data: object) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_the_config_dir_holds_the_bundled_catalogs() -> None:
    root = _loader.get_config_dir()
    assert (root / "_mappings" / "providers.epyson").is_file()
    assert (root / "_settings" / "provider_transport.epyson").is_file()


def test_bundled_settings_drop_the_frame_and_the_prose() -> None:
    policy = _loader.load_settings("provider_transport")
    assert {"timeout_s", "retry_attempts"} <= set(policy)
    assert "setting_id" not in policy
    assert "_note" not in policy
    assert "description" not in policy


def test_bundled_mapping_carries_its_header() -> None:
    mapping = _loader.load_mapping("providers")
    assert mapping["mapping_id"] == "providers"
    assert "anthropic" in mapping["providers"]


def test_a_missing_catalog_fails_naming_the_path(config: Path) -> None:
    with pytest.raises(FileNotFoundError, match="provider_transport"):
        _loader.load_settings("provider_transport")
    with pytest.raises(FileNotFoundError, match="nothing"):
        _loader.load_mapping("nothing")


def test_a_catalog_that_is_not_an_object_is_refused(config: Path) -> None:
    _write(config, "_settings/list.epyson", [1, 2])
    with pytest.raises(ValueError, match="JSON object"):
        _loader.load_settings("list")


def test_a_renamed_catalog_does_not_resolve_as_another(
    config: Path,
) -> None:
    _write(config, "_settings/copy.epyson", {"setting_id": "original"})
    with pytest.raises(ValueError, match="id mismatch"):
        _loader.load_settings("copy")
    _write(config, "_mappings/copy.epyson", {**_GOOD_HEADER})
    with pytest.raises(ValueError, match="mapping_id"):
        _loader.load_mapping("copy")


def test_the_id_key_must_come_first(config: Path) -> None:
    _write(config, "_settings/late.epyson", {"limit": 3, "setting_id": "late"})
    with pytest.raises(ValueError, match="first key must be 'setting_id'"):
        _loader.load_settings("late")


def test_a_settings_catalog_keeps_only_the_policy(config: Path) -> None:
    _write(
        config,
        "_settings/s.epyson",
        {"setting_id": "s", "version": "1.0.0", "_c": "prose", "limit": 3},
    )
    assert _loader.load_settings("s") == {"limit": 3}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"version": "1.2"}, "version"),
        ({"version": 1}, "version"),
        ({"description": "short"}, "description"),
        ({"description": None}, "description"),
        ({"audit_status": "unverified"}, "audit_status"),
    ],
)
def test_a_mapping_with_a_bad_header_is_refused(
    config: Path, change: dict[str, Any], message: str
) -> None:
    _write(
        config,
        "_mappings/m.epyson",
        {"mapping_id": "m", **_GOOD_HEADER, **change},
    )
    with pytest.raises(ValueError, match=message):
        _loader.load_mapping("m")


def test_a_mapping_with_a_good_header_loads(config: Path) -> None:
    _write(config, "_mappings/m.epyson", {"mapping_id": "m", **_GOOD_HEADER})
    assert _loader.load_mapping("m")["mapping_id"] == "m"


def test_require_walks_nested_keys() -> None:
    data = {"a": {"b": {"c": 5}}}
    assert _loader.require(data, "a", "b", "c") == 5
    assert _loader.require(data, "a") == {"b": {"c": 5}}


@pytest.mark.parametrize(
    ("keys", "named"),
    [
        (("x",), "'x'"),
        (("a", "x"), "'a.x'"),
        (("a", "n", "deeper"), "'a.n.deeper'"),
    ],
)
def test_require_names_the_missing_key(
    keys: tuple[str, ...], named: str
) -> None:
    with pytest.raises(KeyError, match=named):
        _loader.require({"a": {"n": 1}}, *keys)


def test_require_needs_a_key() -> None:
    with pytest.raises(KeyError, match="at least one key"):
        _loader.require({"a": 1})


def test_the_default_mapping_resolves_a_role() -> None:
    assert _loader.default_mapping_id("providers_mapping") == "providers"


def test_the_defaults_file_must_exist(config: Path) -> None:
    with pytest.raises(KeyError, match="no preselection catalog"):
        _loader.default_mapping_id("providers_mapping")


def test_the_defaults_file_must_be_the_defaults(config: Path) -> None:
    _write(config, "_mappings/defaults.epyson", {"mapping_id": "other"})
    with pytest.raises(ValueError, match="'mapping_id': 'defaults'"):
        _loader.default_mapping_id("x")


def test_the_defaults_file_needs_a_recommended_map(config: Path) -> None:
    _write(
        config,
        "_mappings/defaults.epyson",
        {"mapping_id": "defaults", "recommended": ["x"]},
    )
    with pytest.raises(ValueError, match="'recommended' map"):
        _loader.default_mapping_id("x")


def test_an_unknown_role_lists_the_declared_ones(config: Path) -> None:
    _write(
        config,
        "_mappings/defaults.epyson",
        {"mapping_id": "defaults", "recommended": {"b": "1", "a": "2"}},
    )
    with pytest.raises(KeyError, match="declares: a, b"):
        _loader.default_mapping_id("zzz")


def test_an_overlay_edit_wins_and_leaves_the_shipped_file() -> None:
    shipped = _loader.get_config_dir() / "_settings" / "agent.epyson"
    before = shipped.read_bytes()
    _loader.set_config_value("_settings", "agent", "max_steps", 3)
    assert _loader.load_settings("agent")["max_steps"] == 3
    assert shipped.read_bytes() == before
    assert _loader.reset_config("_settings", "agent")
    assert _loader.load_settings("agent")["max_steps"] != 3


def test_an_added_entry_loads_and_a_removed_one_alone_is_refused() -> None:
    _loader.write_config(
        "_settings", "extra", {"setting_id": "extra", "limit": 2}
    )
    assert "extra" in _loader.list_config("_settings")
    assert _loader.load_settings("extra") == {"limit": 2}
    _loader.remove_config("_settings", "ui")
    with pytest.raises(FileNotFoundError, match="ui"):
        _loader.load_settings("ui")
    assert _loader.load_settings("agent")["max_steps"] > 0
