"""Offline checks for the vendor-page parsers that ``tests/test_drift.py`` runs against live pages.

The parsers live in ``test_drift`` because only the network tests use them. These pins read a captured page instead,
so a change in the vendor's page shape fails here without network access.
"""

from __future__ import annotations

from pathlib import Path

from tests.test_drift import _go_privacy_rows, _go_retention_days

_FIXTURES = Path(__file__).parent / "fixtures"


def test_go_privacy_parser_reads_the_two_column_table_and_notes() -> None:
    """Pins the 2026-11-24 page shape: a Model and Data retention table, with data use stated in the notes."""
    lines = (_FIXTURES / "go-privacy-2026-11-24.txt").read_text(encoding="utf-8").splitlines()
    rows = _go_privacy_rows(lines)
    assert rows["Muse Spark 1.3 Contributor"] == (True, "Not ZDR")
    assert rows["Muse Spark 1.2 Contributor"] == (True, "Not ZDR")
    assert rows["Iceman Contributor Free"] == (True, "Not ZDR")
    assert rows["Gemini 4 Argon"] == (False, "55 days")
    assert rows["Grok 4.7"] == (False, "30 days")
    assert rows["DeepSeek V4.1 Flash"] == (False, "0 days*")
    assert rows["Hy4 flash Free"] == (False, "0 days")
    assert "HungerG Free" not in rows
    assert len(rows) == 30


def test_go_retention_days_reads_a_figure_only_when_the_row_states_one() -> None:
    """A day figure is read as a count, and a row without one returns None rather than zero."""
    assert _go_retention_days("30 days") == 30
    assert _go_retention_days("55 days") == 55
    assert _go_retention_days("0 days*") == 0
    assert _go_retention_days("Not ZDR") is None
