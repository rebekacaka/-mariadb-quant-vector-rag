"""Open a connection to the project's MariaDB database.

``load_env()`` reads ``.env`` (KEY=VALUE lines; blank lines and ``#`` comments skipped) into the
process environment without overwriting variables that are already set, so a value exported in
the shell wins over the file. A missing ``.env`` is not an error: in CI the same variables come
from the environment of the job instead (``.github/workflows/tests.yml``). Locally ``make``
creates ``.env`` from ``.env.example``.

``connect()`` then opens a PyMySQL connection to the MariaDB container on 127.0.0.1 with:

- ``MARIADB_PORT``: 3307 by default, so it does not clash with a MariaDB already on 3306;
- the application user ``MARIADB_USER`` (``quantrag`` by default) and ``MARIADB_PASSWORD``, and the
  database ``MARIADB_DATABASE`` (``quantrag``);
- the ``utf8mb4`` character set, so every character in the articles (Greek letters, the
  mathematical minus sign) is stored as written.

The application user has rights on the ``quantrag`` and ``quantrag_test`` databases only
(``quantrag.app_user`` creates it during ``make setup``): it can read and write the tables and
create the scratch tables of the experiments, but cannot change server settings or read other
databases. ``connect(admin=True)`` connects as ``root`` instead (``MARIADB_ROOT_PASSWORD``); only
the setup (``quantrag.app_user``) and eight experiments need it, each for a server-wide statement
and each saying why: the size of the hidden HNSW tablespace (``quantrag.builds``,
``quantrag.native_cost``, ``quantrag.scale``, which read ``INNODB_SYS_TABLESPACES``, a server-wide
view), ``SET GLOBAL mhnsw_max_cache_size`` (``quantrag.restart_effect``, ``quantrag.scale``,
``quantrag.scale_ef``, ``quantrag.scale_real``) and ``FLUSH TABLES``, which needs the ``RELOAD`` privilege
(``quantrag.concurrency``, ``quantrag.concurrency_size``). We chose
a separate user over connecting as root everywhere because a bug in the search or ingest code then
cannot reach beyond the project's own tables, at the cost of one more password in ``.env``.

Every other module gets its connection from here, so the credentials exist in exactly one place,
``.env``, which git never sees.

Usage: .venv/bin/python -m quantrag.db   (lists the tables: a quick check that the database is up)
"""

import os
import sys
from typing import Mapping, Tuple

import pymysql
from pymysql.connections import Connection

DEFAULT_APP_USER = "quantrag"


def load_env(path: str = ".env") -> None:
    # we chose to skip a missing file over raising, because CI sets the variables directly, at the
    # cost of a later KeyError in connect() (naming the variable) when neither source sets them
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line == "" or line.startswith("#"):
                continue
            key, value = line.split("=", 1)   # split only at the first "="
            os.environ.setdefault(key, value)


def credentials(admin: bool, environ: Mapping[str, str]) -> Tuple[str, str]:
    """(user, password) for the application user, or for root when ``admin`` is true.

    A missing password raises ``KeyError`` naming the variable, so the error says what to set.
    """
    if admin:
        return "root", environ["MARIADB_ROOT_PASSWORD"]
    return environ.get("MARIADB_USER", DEFAULT_APP_USER), environ["MARIADB_PASSWORD"]


def connect(admin: bool = False) -> Connection:
    load_env()
    user, password = credentials(admin, os.environ)
    return pymysql.connect(
        host="127.0.0.1",
        port=int(os.environ["MARIADB_PORT"]),
        user=user,
        password=password,
        database=os.environ["MARIADB_DATABASE"],
        charset="utf8mb4",
    )


if __name__ == "__main__":
    conn = connect()
    with conn.cursor() as cursor:
        cursor.execute("SHOW TABLES")                # SQL that lists the tables
        for row in cursor.fetchall():
            print(row)
    conn.close()

def connect_or_exit() -> pymysql.connections.Connection:
    """``connect()`` for command-line entry points: say what to do instead of printing a traceback."""
    try:
        return connect()
    except KeyError as exc:
        print(f"{exc.args[0]} is not set. Run `make db`, or set it in the shell.", file=sys.stderr)
        sys.exit(1)
    except (pymysql.err.OperationalError, FileNotFoundError) as exc:
        print(f"cannot reach MariaDB ({exc}). Start it with `make db`.", file=sys.stderr)
        sys.exit(1)
