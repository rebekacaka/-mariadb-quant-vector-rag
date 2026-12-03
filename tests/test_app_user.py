"""Unit tests for ``quantrag.app_user``: the statements that create the application user.

They check, without a database, that the user name and the password are always bound values, that
the statements run in a safe order (create, set the password, revoke, grant), and that the user is
granted rights on the two project databases only, with no server-wide privilege.

Usage: .venv/bin/python -m pytest tests/test_app_user.py -v
"""

from quantrag.app_user import GRANT_DATA_SQL, GRANT_TEST_SQL, PRIVILEGES, statements

SERVER_WIDE = ["SUPER", "PROCESS", "FILE", "SHUTDOWN", "RELOAD", "ALL", "WITH GRANT OPTION",
               "CREATE USER", "*.*"]


def test_values_are_bound_never_written_into_the_sql() -> None:
    for sql, params in statements("quantrag", "s3cret'; DROP TABLE x; --"):
        assert "quantrag" not in sql.replace("quantrag.*", "").replace("quantrag_test.*", "")
        assert "s3cret" not in sql
        assert sql.count("%s") == len(params)


def test_revoke_comes_before_the_grants() -> None:
    order = [sql.split()[0] for sql, _ in statements("u", "p")]
    assert order == ["CREATE", "ALTER", "REVOKE", "GRANT", "GRANT"]


def test_grants_cover_the_project_databases_only() -> None:
    for sql in (GRANT_DATA_SQL, GRANT_TEST_SQL):
        assert PRIVILEGES in sql
        assert all(word not in sql for word in SERVER_WIDE)
    assert " ON quantrag.* " in GRANT_DATA_SQL
    assert " ON quantrag_test.* " in GRANT_TEST_SQL


def test_both_grants_hold_exactly_the_same_privileges() -> None:
    def granted(sql: str) -> str:
        return sql.removeprefix("GRANT ").split(" ON ")[0]
    assert granted(GRANT_TEST_SQL) == granted(GRANT_DATA_SQL) == PRIVILEGES
    assert PRIVILEGES.startswith("SELECT, ") and PRIVILEGES.endswith(", REFERENCES")
