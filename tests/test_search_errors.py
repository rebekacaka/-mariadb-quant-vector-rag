"""Unit tests for the error messages of ``python -m quantrag.search`` that need no database.

A setting missing from both ``.env`` and the shell must end in one line that names it and says how
to create it, not in a Python traceback.

Usage: .venv/bin/python -m pytest tests/test_search_errors.py -v
"""

import pytest

import quantrag.db
from quantrag import search


def test_a_missing_setting_is_named(monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(quantrag.db, "load_env", lambda path=".env": None)   # ignore the real .env
    for name in ("MARIADB_PASSWORD", "MARIADB_USER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("sys.argv", ["quantrag.search", "what is value at risk"])
    with pytest.raises(SystemExit) as exit_info:
        search.main()
    assert exit_info.value.code == 1
    message = capsys.readouterr().err
    assert message.startswith("MARIADB_PASSWORD is not set.")
    assert "make db" in message
