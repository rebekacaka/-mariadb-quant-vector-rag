"""A command-line tool that cannot connect says what to do and exits with 1, without a traceback."""

import pymysql
import pytest

from quantrag import db


@pytest.mark.parametrize("error", [KeyError("DB_PASSWORD"), pymysql.err.OperationalError(2003, "refused")])
def test_connection_errors_become_a_message(monkeypatch: pytest.MonkeyPatch,
                                            capsys: pytest.CaptureFixture[str],
                                            error: Exception) -> None:
    def fail() -> None:
        raise error

    monkeypatch.setattr(db, "connect", fail)
    with pytest.raises(SystemExit) as stopped:
        db.connect_or_exit()
    assert stopped.value.code == 1
    assert "make db" in capsys.readouterr().err
