"""Create the application user that every module connects as, with rights on the project only.

MariaDB's ``root`` can do anything on the server: change global settings, read every database,
create users. The search, ingest and evaluation code needs much less, so it connects as a
dedicated user (``quantrag`` by default, ``MARIADB_USER`` in ``.env``) that holds:

- on ``quantrag.*`` (the project's data) and ``quantrag_test.*`` (the scratch database of the
  integration tests): ``SELECT, INSERT, UPDATE, DELETE`` for the data, and ``CREATE, DROP, ALTER,
  INDEX, REFERENCES`` for the experiments' scratch tables (``chunks_build``, ``cost_idx``) and the
  test schema;
- nothing server-wide: no ``SUPER``, ``PROCESS``, ``FILE`` or ``GRANT OPTION``.

The script connects as root (``quantrag.db.connect(admin=True)``), creates the user if it does not
exist, sets its password to ``MARIADB_PASSWORD`` (so changing the password in ``.env`` and running
``make user`` again keeps the two in step), revokes everything it held and grants the list above.
Running it again gives the same result, so ``make setup`` runs it every time.

The user is ``'quantrag'@'%'``, any host, because Docker forwards the connection from its bridge
network rather than from 127.0.0.1; the port itself is published on 127.0.0.1 only
(``docker-compose.yml``), so the server is not reachable from other machines.

Why it matters: a bug or an injected value in the search or ingest code then cannot reach beyond
the project's own tables, and the integration tests check that the user cannot change a server
setting (``tests/test_db.py``).

Reads ``.env``; changes users and privileges on the server, no table data.

Usage: .venv/bin/python -m quantrag.app_user   (or: make user)
"""

import os
import sys
from typing import List, Tuple

from quantrag.db import DEFAULT_APP_USER, connect, load_env

# the databases are fixed names, not values from the environment, because a GRANT names its
# database as an identifier, which cannot be a bound parameter
APP_DATABASE = "quantrag"
CREATE_USER_SQL = "CREATE USER IF NOT EXISTS %s@'%%' IDENTIFIED BY %s"
SET_PASSWORD_SQL = "ALTER USER %s@'%%' IDENTIFIED BY %s"
REVOKE_ALL_SQL = "REVOKE ALL PRIVILEGES, GRANT OPTION FROM %s@'%%'"
GRANT_DATA_SQL = ("GRANT SELECT, INSERT, UPDATE, DELETE, CREATE, DROP, ALTER, INDEX, REFERENCES "
                  "ON quantrag.* TO %s@'%%'")
GRANT_TEST_SQL = ("GRANT SELECT, INSERT, UPDATE, DELETE, CREATE, DROP, ALTER, INDEX, REFERENCES "
                  "ON quantrag_test.* TO %s@'%%'")
# the privilege list, read from the first statement; tests/test_app_user.py checks the second grants
# exactly the same list (the statements stay fixed strings: SQL is never built by concatenation)
PRIVILEGES = GRANT_DATA_SQL.removeprefix("GRANT ").split(" ON ")[0]


def statements(user: str, password: str) -> List[Tuple[str, Tuple[str, ...]]]:
    """The statements, in order, with their bound values (the user name and the password)."""
    return [
        (CREATE_USER_SQL, (user, password)),
        (SET_PASSWORD_SQL, (user, password)),
        (REVOKE_ALL_SQL, (user,)),
        (GRANT_DATA_SQL, (user,)),
        (GRANT_TEST_SQL, (user,)),
    ]


def main() -> None:
    load_env()
    database = os.environ["MARIADB_DATABASE"]
    if database != APP_DATABASE:
        print(f"MARIADB_DATABASE is {database!r}; the grants are written for {APP_DATABASE!r}",
              file=sys.stderr)
        sys.exit(2)
    user = os.environ.get("MARIADB_USER", DEFAULT_APP_USER)
    conn = connect(admin=True)
    with conn.cursor() as cursor:
        for sql, params in statements(user, os.environ["MARIADB_PASSWORD"]):
            cursor.execute(sql, params)
    conn.commit()
    conn.close()
    print(f"user {user!r}: {PRIVILEGES} on {APP_DATABASE}.* and {APP_DATABASE}_test.*")


if __name__ == "__main__":
    main()
