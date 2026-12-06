"""Integration tests against a real MariaDB server: the schema's rules and the search statements.

Unit tests check the Python around the database; these check what only the database can show:
that the statements in ``quantrag.queries`` use the HNSW vector index (or, for the known trap, do
not), that the foreign keys protect the ground truth, that a rollback leaves nothing behind, and
that MariaDB enforces the vector dimension and stores a vector bound as raw bytes unchanged. Two
extra connections check what one session's vector search sees of another's work: never its
uncommitted passages or deletes, and under REPEATABLE READ not even passages committed after its
snapshot began. An article that still has passages cannot be deleted (no cascade past the
vector index, see ``sql/01_schema.sql``). Two more check that the application user the project
connects as (``quantrag.app_user``) cannot change a server setting or read the server's user table.

Plans are chosen by cost, and some depend on the size of the tables: on these 30 rows a join of
``chunks`` with ``articles`` starts from the 3 articles instead of the vector index, while on the full
corpus it reads the index (``results/examples.txt`` step 4, ``results/filters_plans.csv``). So only
plans that do not depend on size are asserted here: the ``chunks``-only searches in derived tables
use the index, ``IGNORE INDEX`` and a rounded sort key do not.

How they run, and why they cannot damage the real data: a session fixture connects with
``quantrag.db.connect()`` (``.env`` locally, environment variables in CI), creates a separate
database ``quantrag_test``, loads ``sql/01_schema.sql`` and ``sql/02_word_count_index.sql`` into it,
and inserts the 30 real passages of ``tests/fixtures/mini_corpus.json`` (3 articles, stored
embeddings, written by ``scripts/make_test_fixture.py``). The ``quantrag`` database and its index
are never touched. Each test that changes rows runs in a transaction that is rolled back; the test
database is dropped at the end.

If no server is reachable the tests are skipped, so ``make test-db`` on a laptop without Docker says
why instead of failing. In CI, ``QUANTRAG_REQUIRE_DB=1`` turns that skip into a failure, so a broken
service cannot pass as green.

Usage: make test-db
       .venv/bin/python -m pytest tests/test_db.py -m db -v
"""

import json
import os
import re
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import pymysql
import pytest
from pymysql.connections import Connection
from pymysql.cursors import Cursor

from quantrag.db import connect
from quantrag.ingest import INSERT_CHUNKS_BINARY_SQL
from quantrag.metrics import one_per_article
from quantrag.queries import (DIVERSE_SQL, TITLE_EXISTS_SQL, FILTERED_EXACT_SQL, FILTERED_INDEX_SQL,
                              FILTERED_OVERSAMPLE_SQL, HYBRID_SEARCH_SQL, VECTOR_SQL,
                              diverse_params, filtered_params, hybrid_params, oversample_params,
                              plan_rows, uses_vector_index, vector_params)

pytestmark = pytest.mark.db

SCHEMA_FILES = ["sql/01_schema.sql", "sql/02_word_count_index.sql"]
FIXTURE = "tests/fixtures/mini_corpus.json"

# the test database has a fixed name: identifiers cannot be bound parameters, and a fixed name
# means no value is ever pasted into the SQL text
DROP_TEST_DB_SQL = "DROP DATABASE IF EXISTS quantrag_test"
CREATE_TEST_DB_SQL = "CREATE DATABASE quantrag_test CHARACTER SET utf8mb4"
INSERT_ARTICLE_SQL = "INSERT INTO articles (article_id, title, category, url) VALUES (%s, %s, %s, %s)"
INSERT_CHUNK_SQL = """
INSERT INTO chunks (article_id, section, word_count, chunk_text, chunk_index, embedding)
VALUES (%s, %s, %s, %s, %s, VEC_FromText(%s))
"""
INSERT_QUESTION_SQL = """
INSERT INTO questions (question_text, category, correct_article_id, rival_article_id)
VALUES (%s, %s, %s, %s)
"""
STORED_VECTOR_SQL = """
SELECT c.embedding, c.chunk_id
FROM chunks c JOIN articles a ON a.article_id = c.article_id
WHERE a.title = %s AND c.chunk_index = 0
"""
COUNT_CHUNKS_OF_SQL = "SELECT COUNT(*) FROM chunks WHERE article_id = %s"
# passages are deleted directly, never by a cascade, which would bypass the vector index (schema)
DELETE_PASSAGES_OF_SQL = "DELETE FROM chunks WHERE article_id = %s"
COUNT_ROWS_SQL = "SELECT (SELECT COUNT(*) FROM articles), (SELECT COUNT(*) FROM chunks)"
RIVAL_OF_SQL = "SELECT rival_article_id FROM questions WHERE question_text = %s"
DELETE_ARTICLE_SQL = "DELETE FROM articles WHERE article_id = %s"
INSERT_LINK_SQL = "INSERT INTO article_links (from_article_id, to_article_id) VALUES (%s, %s)"
TITLE_CATEGORY_SQL = "SELECT title, category FROM articles"
CHUNK_TITLE_SQL = "SELECT c.chunk_id, a.title FROM chunks c JOIN articles a ON a.article_id = c.article_id"
SET_EF_SQL = "SET SESSION mhnsw_ef_search = %s"
# the trap in FINDINGS.md "Query traps": the same search with the distance rounded in the sort key
ROUNDED_SORT_SQL = """
SELECT chunk_id, ROUND(VEC_DISTANCE_COSINE(embedding, %s), 3) AS distance
FROM chunks ORDER BY distance LIMIT %s
"""

Rows = Sequence[Tuple[Any, ...]]


def sql_statements(path: str) -> List[str]:
    """The statements of a committed schema file: ``--`` comments removed, split at ``;``."""
    with open(path, encoding="utf-8") as f:
        text = "\n".join(re.sub(r"--.*$", "", line) for line in f)
    return [s.strip() for s in text.split(";") if s.strip()]


@pytest.fixture(scope="session")
def conn() -> Iterator[Connection]:
    try:
        connection = connect()
    except (pymysql.err.OperationalError, KeyError) as exc:
        reason = f"no MariaDB server reachable ({exc}); start it with `make db`"
        if os.environ.get("QUANTRAG_REQUIRE_DB") == "1":
            pytest.fail(reason)
        pytest.skip(reason)
    with open(FIXTURE, encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)
    with connection.cursor() as cursor:
        cursor.execute(DROP_TEST_DB_SQL)
        cursor.execute(CREATE_TEST_DB_SQL)
        connection.select_db("quantrag_test")
        for path in SCHEMA_FILES:
            for statement in sql_statements(path):
                cursor.execute(statement)
        for a in data["articles"]:
            cursor.execute(INSERT_ARTICLE_SQL, (a["article_id"], a["title"], a["category"], a["url"]))
        for c in data["chunks"]:
            cursor.execute(INSERT_CHUNK_SQL, (c["article_id"], c["section"], c["word_count"],
                                              c["chunk_text"], c["chunk_index"], c["embedding"]))
    connection.commit()
    yield connection
    with connection.cursor() as cursor:
        cursor.execute(DROP_TEST_DB_SQL)
    connection.close()


@pytest.fixture()
def cursor(conn: Connection) -> Iterator[Cursor]:
    """A cursor whose changes are rolled back after the test."""
    conn.begin()
    cur = conn.cursor()
    try:
        yield cur
    finally:
        cur.close()
        conn.rollback()


def stored_vector(cursor: Cursor, title: str) -> Tuple[bytes, int]:
    cursor.execute(STORED_VECTOR_SQL, (title,))
    row = cursor.fetchone()
    assert row is not None
    return row[0], row[1]


def plan(cursor: Cursor, sql: str, params: Tuple[Any, ...]) -> List[Dict[str, Any]]:
    cursor.execute("EXPLAIN " + sql, params)
    columns = [d[0] for d in cursor.description or []]
    return plan_rows(columns, cursor.fetchall())


def categories(cursor: Cursor) -> Dict[str, str]:
    cursor.execute(TITLE_CATEGORY_SQL)
    return {title: category for title, category in cursor.fetchall()}


# --- the statements use the vector index (and the known trap does not) ---------------------------

def test_vector_search_uses_the_index(cursor: Cursor) -> None:
    vector, _ = stored_vector(cursor, "Value at risk")
    assert uses_vector_index(plan(cursor, VECTOR_SQL, vector_params(vector, 5)))


def test_ignore_index_switches_it_off(cursor: Cursor) -> None:
    vector, _ = stored_vector(cursor, "Value at risk")
    assert not uses_vector_index(plan(cursor, FILTERED_EXACT_SQL, filtered_params(vector, None, None, 5)))


def test_rounded_sort_key_does_not_use_the_index(cursor: Cursor) -> None:
    vector, _ = stored_vector(cursor, "Value at risk")
    assert not uses_vector_index(plan(cursor, ROUNDED_SORT_SQL, (vector, 5)))


def test_diverse_search_uses_the_index(cursor: Cursor) -> None:
    vector, _ = stored_vector(cursor, "Value at risk")
    assert uses_vector_index(plan(cursor, DIVERSE_SQL, diverse_params(vector, 3)))


# --- the statements return what they promise ------------------------------------------------------

def test_a_passage_is_its_own_nearest_neighbour(cursor: Cursor) -> None:
    vector, chunk_id = stored_vector(cursor, "Yield curve")
    cursor.execute(VECTOR_SQL, vector_params(vector, 5))
    rows: Rows = cursor.fetchall()
    assert len(rows) == 5
    assert rows[0][4] == chunk_id
    assert rows[0][2] == pytest.approx(0.0, abs=1e-6)
    assert [r[2] for r in rows] == sorted(r[2] for r in rows)


def test_filtered_search_returns_only_admitted_rows(cursor: Cursor) -> None:
    vector, _ = stored_vector(cursor, "Implied volatility")         # nearest rows are not risk
    theme = categories(cursor)
    cursor.execute(FILTERED_INDEX_SQL, filtered_params(vector, "risk", 100, 5))
    rows: Rows = cursor.fetchall()
    assert len(rows) == 5
    assert all(theme[r[0]] == "risk" for r in rows)
    cursor.execute(FILTERED_EXACT_SQL, filtered_params(vector, "risk", 100, 5))
    assert [r[4] for r in cursor.fetchall()] == [r[4] for r in rows]   # same rows as the exact scan


def test_linked_from_keeps_only_linked_articles(cursor: Cursor) -> None:
    cursor.execute(INSERT_LINK_SQL, (2, 3))                         # Value at risk -> Yield curve
    vector, _ = stored_vector(cursor, "Implied volatility")
    for sql in (FILTERED_INDEX_SQL, FILTERED_EXACT_SQL):
        cursor.execute(sql, filtered_params(vector, None, None, 5, "Value at risk"))
        assert {r[0] for r in cursor.fetchall()} == {"Yield curve"}
    cursor.execute(FILTERED_INDEX_SQL, filtered_params(vector, None, None, 5, "Yield curve"))
    assert cursor.fetchall() == ()                                  # it links to nothing here
    cursor.execute(TITLE_EXISTS_SQL, ("value at risk",))            # case-insensitive collation
    assert cursor.fetchone() == (1,)


def test_oversampling_can_return_fewer_rows(cursor: Cursor) -> None:
    vector, _ = stored_vector(cursor, "Implied volatility")
    theme = categories(cursor)
    cursor.execute(FILTERED_OVERSAMPLE_SQL, oversample_params(vector, 5, "risk", None, 5))
    rows: Rows = cursor.fetchall()
    assert len(rows) < 5                      # the 5 nearest are about volatility, not risk
    assert all(theme[r[0]] == "risk" for r in rows)


def test_diverse_search_names_each_article_once(cursor: Cursor) -> None:
    vector, _ = stored_vector(cursor, "Implied volatility")
    cursor.execute(SET_EF_SQL, (50,))         # 30 rows: make the index search exhaustive
    cursor.execute(CHUNK_TITLE_SQL)
    title_of = {chunk_id: title for chunk_id, title in cursor.fetchall()}
    cursor.execute(VECTOR_SQL, vector_params(vector, 30))
    expected = one_per_article([title_of[r[4]] for r in cursor.fetchall()])
    cursor.execute(DIVERSE_SQL, diverse_params(vector, 3, candidates=30))
    titles = [r[0] for r in cursor.fetchall()]
    cursor.execute("SET SESSION mhnsw_ef_search = DEFAULT")
    assert titles == expected[:3]
    assert len(set(titles)) == 3


def test_hybrid_search_ranks_the_keyword_match_first(cursor: Cursor) -> None:
    vector, _ = stored_vector(cursor, "Yield curve")
    cursor.execute(HYBRID_SEARCH_SQL, hybrid_params(vector, "yield curve", 3))
    rows: Rows = cursor.fetchall()
    assert rows and rows[0][0] == "Yield curve"
    assert [r[2] for r in rows] == sorted((r[2] for r in rows), reverse=True)


# --- the schema protects the data -----------------------------------------------------------------

def test_an_article_with_passages_cannot_be_deleted(cursor: Cursor) -> None:
    with pytest.raises(pymysql.err.IntegrityError) as error:
        cursor.execute(DELETE_ARTICLE_SQL, (2,))                    # Value at risk
    assert error.value.args[0] == 1451        # ON DELETE RESTRICT: no cascade past the vector index


def test_deleting_passages_directly_keeps_the_index_answering(cursor: Cursor) -> None:
    vector, _ = stored_vector(cursor, "Value at risk")
    cursor.execute(DELETE_PASSAGES_OF_SQL, (2,))
    cursor.execute(DELETE_ARTICLE_SQL, (2,))
    cursor.execute(COUNT_CHUNKS_OF_SQL, (2,))
    assert cursor.fetchone() == (0,)
    cursor.execute(VECTOR_SQL, vector_params(vector, 10))
    titles = [r[0] for r in cursor.fetchall()]
    assert len(titles) == 10                  # the 20 passages of the other articles still answer
    assert "Value at risk" not in titles


def test_rollback_leaves_nothing_behind(conn: Connection) -> None:
    with conn.cursor() as cur:
        cur.execute(COUNT_ROWS_SQL)
        before = cur.fetchone()
        conn.begin()
        cur.execute(INSERT_ARTICLE_SQL, (99, "Scratch article", "risk", "https://example.org"))
        cur.execute(INSERT_CHUNK_SQL, (99, "Introduction", 2, "Scratch text", 0,
                                       "[" + ",".join(["0.05"] * 384) + "]"))
        conn.rollback()
        cur.execute(COUNT_ROWS_SQL)
        assert cur.fetchone() == before


def test_an_article_used_as_ground_truth_cannot_be_deleted(cursor: Cursor) -> None:
    cursor.execute(INSERT_QUESTION_SQL, ("What is VaR?", "acronym", 2, None))
    with pytest.raises(pymysql.err.IntegrityError) as error:
        cursor.execute(DELETE_ARTICLE_SQL, (2,))
    assert error.value.args[0] == 1451        # ER_ROW_IS_REFERENCED_2: ON DELETE RESTRICT


def test_deleting_a_rival_keeps_the_question(cursor: Cursor) -> None:
    cursor.execute(INSERT_QUESTION_SQL, ("Why is the curve inverted?", "polysemy", 3, 1))
    cursor.execute(DELETE_PASSAGES_OF_SQL, (1,))
    cursor.execute(DELETE_ARTICLE_SQL, (1,))
    cursor.execute(RIVAL_OF_SQL, ("Why is the curve inverted?",))
    assert cursor.fetchone() == (None,)       # ON DELETE SET NULL


def test_a_snapshot_vector_bound_as_bytes_is_stored_unchanged(cursor: Cursor) -> None:
    # `make setup-sql` binds the committed vectors as MariaDB's binary VECTOR value, no conversion
    cursor.execute("SELECT embedding, VEC_ToText(embedding) FROM chunks ORDER BY chunk_id LIMIT 1")
    row = cursor.fetchone()
    assert row is not None
    stored, as_text = row
    cursor.execute(INSERT_CHUNKS_BINARY_SQL, (1, "Copy", 1, "A copy of the first passage", 99, stored))
    cursor.execute("SELECT embedding, VEC_ToText(embedding) FROM chunks WHERE chunk_index = 99")
    assert cursor.fetchone() == (stored, as_text)


def test_a_vector_of_the_wrong_dimension_is_refused(cursor: Cursor) -> None:
    with pytest.raises(pymysql.err.MySQLError):
        cursor.execute(INSERT_CHUNK_SQL, (1, "Introduction", 3, "Too short", 99, "[1.0,2.0,3.0]"))


# the application user (quantrag/app_user.py) holds no server-wide privilege
SET_GLOBAL_SQL = "SET GLOBAL mhnsw_max_cache_size = DEFAULT"
SERVER_USERS_SQL = "SELECT COUNT(*) FROM mysql.user"


def test_the_application_user_cannot_change_server_settings(cursor: Cursor) -> None:
    with pytest.raises(pymysql.err.MySQLError) as error:
        cursor.execute(SET_GLOBAL_SQL)
    assert error.value.args[0] == 1227        # access denied; you need SUPER or a similar privilege


def test_the_application_user_cannot_read_the_server_user_table(cursor: Cursor) -> None:
    with pytest.raises(pymysql.err.MySQLError) as error:
        cursor.execute(SERVER_USERS_SQL)
    assert error.value.args[0] == 1142        # SELECT command denied for table user


# --- two sessions: what one session's vector search sees of another's uncommitted work ------------
# The vector index is shared by every session, but its rows are InnoDB rows, so a search should see
# exactly what the session's isolation level allows: never another session's uncommitted passages,
# and under REPEATABLE READ (InnoDB's default) not even passages committed after its snapshot began.

SET_ISOLATION_SQL = {"REPEATABLE READ": "SET SESSION TRANSACTION ISOLATION LEVEL REPEATABLE READ",
                     "READ COMMITTED": "SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED",
                     "READ UNCOMMITTED": "SET SESSION TRANSACTION ISOLATION LEVEL READ UNCOMMITTED"}
LOCK_WAIT_SQL = "SET SESSION innodb_lock_wait_timeout = 3"     # a blocked read fails, never hangs
NEW_ARTICLE_ID = 98


@pytest.fixture()
def sessions(conn: Connection) -> Iterator[Tuple[Connection, Connection]]:
    """A writer and a reader, two more connections to the test database; the writer's work is
    removed afterwards whatever the test did."""
    pair = (connect(), connect())
    for session in pair:
        session.select_db("quantrag_test")
        with session.cursor() as cur:
            cur.execute(LOCK_WAIT_SQL)
    try:
        yield pair
    finally:
        for session in pair:
            session.rollback()
        writer = pair[0]
        with writer.cursor() as cur:
            cur.execute(DELETE_PASSAGES_OF_SQL, (NEW_ARTICLE_ID,))
            cur.execute(DELETE_ARTICLE_SQL, (NEW_ARTICLE_ID,))
        writer.commit()
        for session in pair:
            session.close()


def insert_copy(writer: Connection, vector: bytes) -> None:
    """In the writer's open transaction: a new article with one passage whose vector is ``vector``."""
    writer.begin()
    with writer.cursor() as cur:
        cur.execute(INSERT_ARTICLE_SQL, (NEW_ARTICLE_ID, "Uncommitted article", "risk",
                                         "https://example.org"))
        cur.execute(INSERT_CHUNKS_BINARY_SQL, (NEW_ARTICLE_ID, "Introduction", 3, "Uncommitted copy",
                                               0, vector))


def found_titles(reader: Connection, vector: bytes) -> List[str]:
    with reader.cursor() as cur:
        assert uses_vector_index(plan(cur, VECTOR_SQL, vector_params(vector, 5)))
        cur.execute(VECTOR_SQL, vector_params(vector, 5))
        titles = [r[0] for r in cur.fetchall()]
    assert len(titles) == 5                   # an empty answer must not pass as "not found"
    return titles


def query_vector(conn: Connection) -> bytes:
    with conn.cursor() as cur:
        vector, _ = stored_vector(cur, "Value at risk")
    return vector


@pytest.mark.parametrize("level", ["REPEATABLE READ", "READ COMMITTED"])
def test_another_sessions_uncommitted_passage_is_not_found(
        conn: Connection, sessions: Tuple[Connection, Connection], level: str) -> None:
    writer, reader = sessions
    vector = query_vector(conn)
    with reader.cursor() as cur:
        cur.execute(SET_ISOLATION_SQL[level])
    insert_copy(writer, vector)                       # the nearest possible passage, not committed
    assert "Uncommitted article" not in found_titles(reader, vector)
    reader.commit()
    writer.commit()
    assert found_titles(reader, vector)[:2].count("Uncommitted article") == 1


def test_a_repeatable_read_snapshot_hides_a_passage_committed_later(
        conn: Connection, sessions: Tuple[Connection, Connection]) -> None:
    writer, reader = sessions
    vector = query_vector(conn)
    with reader.cursor() as cur:
        cur.execute(SET_ISOLATION_SQL["REPEATABLE READ"])
    reader.begin()
    before = found_titles(reader, vector)             # the snapshot starts at this first read
    insert_copy(writer, vector)
    writer.commit()
    assert found_titles(reader, vector) == before     # same transaction: same answer
    reader.commit()
    # a new snapshot sees the row. Checked by a count, not the index: on this 31-row table, a
    # passage committed while a REPEATABLE READ reader had the graph open can stay missing from
    # index searches until FLUSH TABLES; on the full corpus every one was found
    # (make concurrency, results/concurrency.csv)
    with reader.cursor() as cur:
        cur.execute(COUNT_CHUNKS_OF_SQL, (NEW_ARTICLE_ID,))
        assert cur.fetchone() == (1,)


def test_another_sessions_uncommitted_delete_still_finds_the_passages(
        conn: Connection, sessions: Tuple[Connection, Connection]) -> None:
    writer, reader = sessions
    vector = query_vector(conn)
    writer.begin()
    with writer.cursor() as cur:
        cur.execute(DELETE_PASSAGES_OF_SQL, (2,))     # Value at risk: its passages, then itself
        cur.execute(DELETE_ARTICLE_SQL, (2,))
    assert "Value at risk" in found_titles(reader, vector)
    writer.rollback()
