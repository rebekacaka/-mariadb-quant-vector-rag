"""Unit tests for ``quantrag.db.load_env``: reading ``.env`` without a database.

``load_env`` must not overwrite a variable the shell already set, must skip comments and blank
lines, must keep an ``=`` inside a value, and must accept a missing file (CI has no ``.env``).

Usage: .venv/bin/python -m pytest tests/test_db_env.py -v
"""

import os
from pathlib import Path

import pytest

from quantrag.db import load_env


def test_reads_values_and_skips_comments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text("# comment\n\nQR_TEST_A=1\nQR_TEST_B=x=y\n", encoding="utf-8")
    monkeypatch.delenv("QR_TEST_A", raising=False)
    monkeypatch.delenv("QR_TEST_B", raising=False)
    load_env(str(env))
    assert os.environ["QR_TEST_A"] == "1"
    assert os.environ["QR_TEST_B"] == "x=y"          # split at the first "=" only
    monkeypatch.delenv("QR_TEST_A")
    monkeypatch.delenv("QR_TEST_B")


def test_shell_value_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text("QR_TEST_C=from_file\n", encoding="utf-8")
    monkeypatch.setenv("QR_TEST_C", "from_shell")
    load_env(str(env))
    assert os.environ["QR_TEST_C"] == "from_shell"


def test_missing_file_is_not_an_error(tmp_path: Path) -> None:
    load_env(str(tmp_path / "no_such.env"))
