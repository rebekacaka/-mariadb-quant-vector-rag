import os

import pymysql
from pymysql.connections import Connection


def load_env(path: str = ".env") -> None:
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