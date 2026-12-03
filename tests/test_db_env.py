"""Unit tests for ``quantrag.db``: reading ``.env`` and choosing the user, without a database.

``load_env`` must not overwrite a variable the shell already set, must skip comments and blank
lines, must keep an ``=`` inside a value, and must accept a missing file (CI has no ``.env``).

``credentials`` must pick the application user unless root is asked for, and name a missing
password.

Usage: .venv/bin/python -m pytest tests/test_db_env.py -v
"""

import os
from pathlib import Path

import pytest

from quantrag.db import credentials, load_env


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


def test_application_user_is_the_default() -> None:
    env = {"MARIADB_PASSWORD": "app", "MARIADB_ROOT_PASSWORD": "root-secret"}
    assert credentials(False, env) == ("quantrag", "app")
    assert credentials(False, {**env, "MARIADB_USER": "other"}) == ("other", "app")


def test_admin_connects_as_root() -> None:
    assert credentials(True, {"MARIADB_ROOT_PASSWORD": "r"}) == ("root", "r")


def test_missing_application_password_names_the_variable() -> None:
    with pytest.raises(KeyError, match="MARIADB_PASSWORD"):
        credentials(False, {"MARIADB_ROOT_PASSWORD": "r"})
