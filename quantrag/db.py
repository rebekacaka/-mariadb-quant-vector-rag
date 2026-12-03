"""Open a connection to the project's MariaDB database.

``load_env()`` reads ``.env`` (KEY=VALUE lines; blank lines and ``#`` comments skipped) into the
process environment without overwriting variables that are already set, so a value exported in
the shell wins over the file. A missing ``.env`` is not an error: in CI the same variables come
from the environment of the job instead (``.github/workflows/tests.yml``). Locally ``make``
creates ``.env`` from ``.env.example``.

``connect()`` then opens a PyMySQL connection to the MariaDB container on 127.0.0.1 with:

- ``MARIADB_PORT``: 3307 by default, so it does not clash with a MariaDB already on 3306;
- ``MARIADB_ROOT_PASSWORD`` and ``MARIADB_DATABASE`` (``quantrag``);
- the ``utf8mb4`` character set, so every character in the articles (Greek letters, the
  mathematical minus sign) is stored as written.

Every other module gets its connection from here, so the credentials exist in exactly one place,
``.env``, which git never sees.

Usage: .venv/bin/python -m quantrag.db   (lists the tables: a quick check that the database is up)
"""

import os

import pymysql
from pymysql.connections import Connection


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


def connect() -> Connection:
    load_env()
    return pymysql.connect(
        host="127.0.0.1",
        port=int(os.environ["MARIADB_PORT"]),
        user="root",
        password=os.environ["MARIADB_ROOT_PASSWORD"],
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