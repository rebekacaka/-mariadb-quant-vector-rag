# Learn vector search in MariaDB

Thirteen worked steps in plain SQL, from one stored vector to a table of your own, and a checklist
(step 14). Run them after
[Setup](README.md#setup) in the README; `make setup-sql` is enough. They need only the database, no Python. All the steps are in
[sql/examples.sql](sql/examples.sql): `make examples` runs them and saves the output to
[results/examples.txt](results/examples.txt), which is where every table below comes from. To try
them one at a time, open the SQL client:

```bash
docker compose exec db sh -c 'mariadb -u"$MARIADB_USER" -p"$MARIADB_PASSWORD" --default-character-set=utf8mb4 quantrag'
```

The plans and row counts below come from our database. Yours should show the same plans and return
the same rows; the `rows` column of `EXPLAIN` is an estimate and can differ a little, and a search
through the approximate index can occasionally return a different last row. If step 4
shows `a` read first, see the end of step 4.

Three ideas first:

- An **embedding** is a list of numbers that a model computes from a text. Texts with similar meaning
  tend to get nearby lists. Here each passage has 384 numbers.
- **Cosine distance** compares the direction of two lists. Smaller means closer, and 0 means the same
  direction.
- A **vector index** finds close vectors without comparing every row. Its answer is approximate, so
  it can miss some true neighbours.

## 1. Look at a stored vector

```sql
SELECT chunk_id, LEFT(VEC_ToText(embedding), 60) AS first_numbers
FROM chunks ORDER BY chunk_id LIMIT 1;
```

| chunk_id | first_numbers |
|---|---|
| 1 | [-0.0295707,-0.0140064,-0.0596667,0.0463206,-0.0273069,-0.01 |

The column stores 384 four-byte numbers in MariaDB's binary `VECTOR` format; `VEC_ToText` turns
them into text, cut here to the first 60 characters.

## 2. Find the nearest passages

We use the vector of a stored passage (the introduction of *Implied volatility*) as the question:

```sql
SET @q = (SELECT c.embedding FROM chunks c
          JOIN articles a ON a.article_id = c.article_id
          WHERE a.title = 'Implied volatility' AND c.chunk_index = 0);

SELECT a.title, n.section, ROUND(n.distance, 3) AS distance
FROM (SELECT article_id, section, VEC_DISTANCE_COSINE(embedding, @q) AS distance
      FROM chunks ORDER BY distance LIMIT 5) AS n
JOIN articles a ON a.article_id = n.article_id
ORDER BY n.distance;
```

| title | section | distance |
|---|---|---|
| Implied volatility | Introduction | 0.000 |
| Implied volatility | Definition | 0.137 |
| Implied volatility | As a measure of relative value | 0.142 |
| Volatility smile | Implied volatility and historical volatility | 0.144 |
| Implied volatility | As a price | 0.147 |

The first row is the passage we started from, so its distance is 0.

## 3. Check that the index is used

`EXPLAIN` shows the query plan without running the search.

```sql
EXPLAIN SELECT chunk_id, VEC_DISTANCE_COSINE(embedding, @q) AS distance
FROM chunks ORDER BY distance LIMIT 5;
```

```text
+------+-------------+--------+-------+---------------+-----------+---------+------+------+-------+
| id   | select_type | table  | type  | possible_keys | key       | key_len | ref  | rows | Extra |
+------+-------------+--------+-------+---------------+-----------+---------+------+------+-------+
|    1 | SIMPLE      | chunks | index | NULL          | embedding | 1538    | NULL | 5    |       |
+------+-------------+--------+-------+---------------+-----------+---------+------+------+-------+
```

`key` is `embedding`, the vector index, and `rows` is 5: MariaDB expects to read only the 5
passages it returns, instead of all 5,103. Compare step 7, where `IGNORE INDEX (embedding)` turns
the index off: MariaDB then reads every row the filter admits, computes each distance and sorts
them (`Using filesort`).

## 4. A join can keep the index; rounding the sort key does not

A join to show titles can still use the vector index:

```sql
EXPLAIN SELECT a.title, VEC_DISTANCE_COSINE(c.embedding, @q) AS distance
FROM chunks c JOIN articles a ON a.article_id = c.article_id
ORDER BY distance LIMIT 5;
```

`key` is `embedding` for `c`. That is the optimizer's choice, and it rests on the table
statistics. Straight after a load, InnoDB's statistics of `chunks` can still be those of an almost
empty table, about one passage per article. The optimizer then reads `articles` first and
computes the distance of every passage of each article, for this statement, the next one and the
`ANALYZE` in step 5. That is an exact search, so the rows are the same, but the index is not used.
A fresh clone of this repository got that plan ([fresh-clone check](checks/fresh-clone-2026-12-06.md)),
and waiting 30 seconds did not fix it; `ANALYZE TABLE` did
([query traps](FINDINGS.md#5-query-traps), `make plan-stats`). Setup now ends with it. If your
database was loaded before that change, run:

```sql
ANALYZE TABLE articles, chunks;
```

Now round the distance in the alias the query sorts by:

```sql
EXPLAIN SELECT a.title, ROUND(VEC_DISTANCE_COSINE(c.embedding, @q), 3) AS distance
FROM chunks c JOIN articles a ON a.article_id = c.article_id
ORDER BY distance LIMIT 5;
```

`type` becomes `ALL` and `Extra` says `Using filesort`: the sort key is now an expression the index
cannot deliver in order, so every row is compared and sorted. Round in the select list under another
name, and sort by the bare distance function, as in step 5.

## 5. Combine meaning with an ordinary filter

Search only the articles in the `risk` theme:

```sql
SELECT a.title, c.section, ROUND(VEC_DISTANCE_COSINE(c.embedding, @q), 3) AS dist
FROM chunks c JOIN articles a ON a.article_id = c.article_id
WHERE a.category = 'risk'
ORDER BY VEC_DISTANCE_COSINE(c.embedding, @q) LIMIT 5;
```

| title | section | dist |
|---|---|---|
| Financial risk | Market risk | 0.294 |
| Copula (statistics) | Quantitative finance | 0.295 |
| Market risk | Measuring the potential loss amount due to market risk | 0.300 |
| Beta (finance) | Special cases | 0.300 |
| Financial risk | Hedging | 0.301 |

Put `ANALYZE` in front of it to run it and see what was actually read. In our run `c` was read
through `key = embedding` with `r_rows = 168`, and `r_filtered` for `a` was 2.98%: MariaDB walked
the index from the nearest passage outwards and kept going until 5 passages from the `risk` theme
had passed. That is why the filter lost no recall here ([filtered search](FINDINGS.md#2-filtered-search-in-one-statement)).
This was measured at 5,103 passages with the index in cache, on a joined query; the exact match
with a full scan comes from the join, and a filter on `chunks` alone was approximate (recall@5
0.967 to 0.990).
(With the statistics of a just-loaded table, `a` is read first instead: see the end of step 4.)

## 6. Filter after the search, and lose everything

A vector store that cannot filter forces the workaround: take the N nearest passages, then filter.

```sql
SELECT COUNT(*) AS rows_left_of_5
FROM (SELECT a.title, n.distance
      FROM (SELECT article_id, VEC_DISTANCE_COSINE(embedding, @q) AS distance
            FROM chunks ORDER BY distance LIMIT 20) AS n
      JOIN articles a ON a.article_id = n.article_id
      WHERE a.category = 'risk'
      ORDER BY n.distance LIMIT 5) AS oversampled;
```

The answer is **0**: all 20 nearest passages are about volatility, none from the `risk` theme. Step 5
returned 5 with the filter in the statement.

## 7. Two indexes, one choice

With a length filter the optimizer can use the vector index or the B-tree index on `word_count`:

```sql
EXPLAIN SELECT c.chunk_id, VEC_DISTANCE_COSINE(c.embedding, @q) AS distance
FROM chunks c WHERE c.word_count >= 200
ORDER BY distance LIMIT 5;
```

It picks `key = embedding` with `Using where`. Add `IGNORE INDEX (embedding)` after `chunks c` and
the plan becomes `type = range`, `key = word_count`, 601 rows: only the long passages are compared.
For this 12% filter that exact plan was the faster one ([filtered search](FINDINGS.md#2-filtered-search-in-one-statement)).

## 8. Meaning and keywords in one statement

Fuse the 50 nearest passages with the 50 best `FULLTEXT` matches by reciprocal rank fusion: a
passage scores 1 / (60 + its rank) in each list it appears in, and the scores are added. Window
functions and CTEs do it in one statement, with no extra service (`1e0` forces floating-point
division). The same statement, with bound parameters, is `HYBRID_SEARCH_SQL` in
[quantrag/queries.py](quantrag/queries.py), used by `--mode hybrid`:

```sql
SET @text = 'implied volatility';

WITH vec AS (
  SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY distance) AS pos
  FROM (SELECT chunk_id, VEC_DISTANCE_COSINE(embedding, @q) AS distance
        FROM chunks ORDER BY distance LIMIT 50) AS v
),
kw AS (
  SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY score DESC, chunk_id) AS pos
  FROM (SELECT chunk_id, MATCH(chunk_text) AGAINST (@text) AS score
        FROM chunks WHERE MATCH(chunk_text) AGAINST (@text)
        ORDER BY score DESC, chunk_id LIMIT 50) AS k
),
fused AS (
  SELECT chunk_id, SUM(1e0 / (60 + pos)) AS rrf
  FROM (SELECT chunk_id, pos FROM vec
        UNION ALL
        SELECT chunk_id, pos FROM kw) AS both_lists
  GROUP BY chunk_id
)
SELECT a.title, c.section, ROUND(fused.rrf, 4) AS rrf
FROM fused
JOIN chunks c ON c.chunk_id = fused.chunk_id
JOIN articles a ON a.article_id = c.article_id
ORDER BY fused.rrf DESC, fused.chunk_id
LIMIT 5;
```


| title | section | rrf |
|---|---|---|
| Implied volatility | Introduction | 0.0323 |
| Volatility smile | Implied volatility and historical volatility | 0.0310 |
| Black–Scholes model | The volatility smile | 0.0306 |
| Volatility (finance) | Volatility terminology | 0.0303 |
| Volatility smile | Implied volatility surface | 0.0297 |

## 9. A limit of the keyword side

`FULLTEXT` ignores words shorter than `innodb_ft_min_token_size` (3 by default). So the acronym
"IV" (implied volatility) cannot be found by `MATCH`, although a passage contains it, and the
keyword half of step 8 cannot help with two-letter acronyms.

```sql
SELECT @@innodb_ft_min_token_size AS min_token_size,
       (SELECT COUNT(*) FROM chunks WHERE MATCH(chunk_text) AGAINST ('IV')) AS match_finds,
       (SELECT COUNT(*) FROM chunks WHERE chunk_text LIKE BINARY '% IV %') AS text_contains;
```

| min_token_size | match_finds | text_contains |
|---|---|---|
| 3 | 0 | 1 |

## 10. One passage per article

Step 2 listed three passages of one article. To list five different articles, take the 50 nearest
passages from the index in a derived table, number each article's passages by distance with
`ROW_NUMBER()`, and keep only each article's best. This is `DIVERSE_SQL` in
[quantrag/queries.py](quantrag/queries.py), used by `--mode diverse`.

```sql
SELECT a.title, ranked.section, ROUND(ranked.distance, 3) AS distance
FROM (
    SELECT n.*, ROW_NUMBER() OVER (PARTITION BY n.article_id ORDER BY n.distance, n.chunk_id) AS rn
    FROM (SELECT chunk_id, article_id, section, VEC_DISTANCE_COSINE(embedding, @q) AS distance
          FROM chunks ORDER BY distance LIMIT 50) AS n
) AS ranked
JOIN articles a ON a.article_id = ranked.article_id
WHERE ranked.rn = 1
ORDER BY ranked.distance, ranked.chunk_id
LIMIT 5;
```

| title | section | distance |
|---|---|---|
| Implied volatility | Introduction | 0.000 |
| Volatility smile | Implied volatility and historical volatility | 0.144 |
| Volatility (finance) | Volatility terminology | 0.153 |
| Black–Scholes model | The volatility smile | 0.165 |
| Option (finance) | Stochastic volatility models | 0.211 |

Whether one passage per article finds more correct answers is measured in
[FINDINGS.md, section 6](FINDINGS.md#6-one-passage-per-article-finds-two-more-answers-not-significantly).

## 11. Let the index choose the distance

Every search above names its metric: `VEC_DISTANCE_COSINE`. The index was built for cosine
(`DISTANCE=COSINE` in [sql/01_schema.sql](sql/01_schema.sql)), and a query with another metric
cannot use it ([query traps](FINDINGS.md#5-query-traps)). The generic `VEC_DISTANCE()` computes
whichever distance the column's vector index was built with, so it keeps the index and cannot pick
the wrong one. An index declared without `DISTANCE` or `M` takes the server's defaults:

```sql
SELECT @@mhnsw_default_distance AS default_distance, @@mhnsw_default_m AS default_m;
```

| default_distance | default_m |
|---|---|
| euclidean | 6 |

So a plain `VECTOR INDEX (embedding)` would have been euclidean, and every cosine search in this
tutorial would have skipped it. With `VEC_DISTANCE()` the plan reads the index:

```sql
EXPLAIN
SELECT chunk_id, VEC_DISTANCE(embedding, @q) AS distance
FROM chunks ORDER BY distance LIMIT 5;
```

| table | type | key | rows |
|---|---|---|---|
| chunks | index | embedding | 5 |

and the distances are the cosine ones:

```sql
SELECT chunk_id, ROUND(VEC_DISTANCE(embedding, @q), 3) AS distance,
       ROUND(VEC_DISTANCE_COSINE(embedding, @q), 3) AS cosine
FROM chunks ORDER BY VEC_DISTANCE(embedding, @q) LIMIT 3;
```

| chunk_id | distance | cosine |
|---|---|---|
| 162 | 0.000 | 0.000 |
| 163 | 0.137 | 0.137 |
| 173 | 0.142 | 0.142 |

The project's own statements name `VEC_DISTANCE_COSINE` all the same: it says in the query what
the ranking means, and a test ([tests/test_db.py](tests/test_db.py)) checks that the plans use
the index.

## 12. Only passages close enough

"Give me everything closer than 0.15" looks like a `WHERE` clause. Written that way the index is
not used: MariaDB's vector index answers `ORDER BY distance LIMIT k`, not a bare threshold.

```sql
EXPLAIN
SELECT chunk_id FROM chunks WHERE VEC_DISTANCE_COSINE(embedding, @q) < 0.15;
```

| table | type | key | Extra |
|---|---|---|---|
| chunks | ALL | NULL | Using where |

Take the nearest K through the index in a derived table, then apply the cut-off to them:

```sql
SELECT n.chunk_id, ROUND(n.distance, 3) AS distance
FROM (SELECT chunk_id, VEC_DISTANCE_COSINE(embedding, @q) AS distance
      FROM chunks ORDER BY distance LIMIT 20) AS n
WHERE n.distance < 0.15
ORDER BY n.distance;
```

| chunk_id | distance |
|---|---|
| 162 | 0.000 |
| 163 | 0.137 |
| 173 | 0.142 |
| 199 | 0.144 |
| 175 | 0.147 |

`EXPLAIN` on it shows `key = embedding` for the derived table. K is an upper bound on the answer:
if all 20 rows pass, there may be more, so ask again with a larger K.

## 13. Build it yourself

Everything above used our loaded tables. To start your own, this is all it takes; four numbers per
vector instead of 384, so you can type them.

```sql
CREATE TABLE tutorial_toy (
  id        INT AUTO_INCREMENT PRIMARY KEY,
  label     VARCHAR(40) NOT NULL,
  embedding VECTOR(4) NOT NULL,            -- your model's dimension: 384 for our passages
  VECTOR INDEX (embedding) M=6 DISTANCE=COSINE
);
INSERT INTO tutorial_toy (label, embedding) VALUES
  ('interest rates', VEC_FromText('[0.9, 0.1, 0.0, 0.1]')),
  ('bond prices',    VEC_FromText('[0.8, 0.3, 0.1, 0.0]')),
  ('stock options',  VEC_FromText('[0.1, 0.9, 0.2, 0.1]')),
  ('order books',    VEC_FromText('[0.0, 0.1, 0.9, 0.3]'));

SET SESSION mhnsw_ef_search = 40;          -- candidates kept per search; default 20
SELECT label, ROUND(VEC_DISTANCE_COSINE(embedding, VEC_FromText('[1, 0.2, 0, 0]')), 3) AS distance
FROM tutorial_toy
ORDER BY VEC_DISTANCE_COSINE(embedding, VEC_FromText('[1, 0.2, 0, 0]'))
LIMIT 2;
```

| label | distance |
|---|---|
| interest rates | 0.010 |
| bond prices | 0.020 |

`M` is set when the index is built (larger: better recall, slower inserts); `mhnsw_ef_search` can
be changed at any time.

Real searches usually filter by something kept in another table. Add one, and keep the vector
search and the filter in the same statement (step 5):

```sql
CREATE TABLE tutorial_topic (
  id   INT PRIMARY KEY,
  name VARCHAR(20) NOT NULL
);
INSERT INTO tutorial_topic VALUES (1, 'rates'), (2, 'markets');
ALTER TABLE tutorial_toy ADD COLUMN topic_id INT NOT NULL DEFAULT 1;
UPDATE tutorial_toy SET topic_id = 2 WHERE label IN ('stock options', 'order books');

SELECT t.label, ROUND(VEC_DISTANCE_COSINE(t.embedding, VEC_FromText('[1, 0.2, 0, 0]')), 3) AS distance
FROM tutorial_toy t JOIN tutorial_topic p ON p.id = t.topic_id
WHERE p.name = 'markets'
ORDER BY VEC_DISTANCE_COSINE(t.embedding, VEC_FromText('[1, 0.2, 0, 0]'))
LIMIT 2;
```

| label | distance |
|---|---|
| stock options | 0.706 |
| order books | 0.979 |

On four rows the optimizer may well scan instead of using the index; `EXPLAIN` (step 3) shows
which. `DROP TABLE tutorial_toy, tutorial_topic;` removes both.

## 14. Three things that fail without an error

These have no output to compare; they are the settings and habits to copy with the table.
The measurements behind them are in [FINDINGS.md](FINDINGS.md#summary).

```sql
-- 1. The index should fit its cache (default 16 MiB). Needs an administrator.
SET GLOBAL mhnsw_max_cache_size = 1024 * 1024 * 1024;   -- lost at restart: put it in the server config

-- 2. Delete vector rows directly, never through ON DELETE CASCADE.
SET @article_id = NULL;                                 -- NULL deletes nothing
START TRANSACTION;
DELETE FROM chunks WHERE article_id = @article_id;
DELETE FROM articles WHERE article_id = @article_id;
COMMIT;

-- 3. In a session that searches while others write.
SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED;
```

Check each one:

```sql
SELECT @@GLOBAL.mhnsw_max_cache_size;                   -- 1073741824 after setting 1
SELECT TABLE_NAME, DELETE_RULE FROM information_schema.REFERENTIAL_CONSTRAINTS
WHERE CONSTRAINT_SCHEMA = DATABASE() AND TABLE_NAME = 'chunks';  -- must not say CASCADE
SELECT @@SESSION.transaction_isolation;                 -- READ-COMMITTED after setting 3
```

We built this project's index with `M=6`; for a new table we would start with `M=16`
([DESIGN.md](DESIGN.md) shows the comparison).

## Further reading

MariaDB's own documentation of what these steps use:

- [CREATE TABLE with Vectors](https://mariadb.com/docs/server/reference/sql-structure/vectors/create-table-with-vectors): the `VECTOR(384)` column and the
  `VECTOR INDEX ... M=6 DISTANCE=COSINE` of [sql/01_schema.sql](sql/01_schema.sql).
- [Vector Functions](https://mariadb.com/docs/server/reference/sql-structure/vectors/vector-functions): `VEC_ToText` (step 1), `VEC_DISTANCE_COSINE`
  (every search), `VEC_DISTANCE` (step 11), and `VEC_FromText`, which the project's Python code uses to turn a question's
  vector into MariaDB's format.
- [Vector System Variables](https://mariadb.com/docs/server/reference/sql-structure/vectors/vector-system-variables): `mhnsw_ef_search`, which trades recall
  for time ([README, Design decisions](README.md#design-decisions)), `mhnsw_max_cache_size`, and
  `mhnsw_default_distance` and `mhnsw_default_m` (step 11).
- [Vectors](https://mariadb.com/docs/server/reference/sql-structure/vectors): the overview these pages belong to.
