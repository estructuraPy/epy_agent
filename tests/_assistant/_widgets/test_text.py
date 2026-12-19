"""Tests for the interface labels and palette."""

from __future__ import annotations

import pytest

from epy_agent._assistant._widgets._text import Texts, Theme, format_elapsed


def test_texts_default_and_format() -> None:
    assert Texts().language == "es"
    assert Texts("es").t("col_blocked") == "Bloqueada"
    assert Texts("en").t("subtasks", {"done": 2, "total": 5}) == "2/5"


def test_texts_unknown_language() -> None:
    with pytest.raises(KeyError, match="not published"):
        Texts("xx")


def test_theme() -> None:
    assert Theme().name == "light"
    dark = Theme("dark")
    assert dark.color("accent").startswith("#")
    assert "QFrame#Card" in dark.stylesheet()
    with pytest.raises(KeyError, match="not published"):
        Theme("neon")


def test_format_elapsed() -> None:
    assert format_elapsed(-3) == "0:00"
    assert format_elapsed(65) == "1:05"
    assert format_elapsed(3725) == "1:02:05"


def test_catalog_accents_are_spelled() -> None:
    labels = Texts("es")
    assert labels.t("st_running") == "En ejecución"
    assert labels.t("confirm_title") == "Confirmación requerida"
    assert "Configuracion" not in labels.t("guide_title")
