A project for area 4, "Vector search and RAG, natively" for the [MariaDB student database projects, 2026-09](https://mariadb.org/bachelor_hackathon_2026-09/).

# QuantRAG: semantic search for quantitative finance, inside MariaDB

A study companion for quantitative finance. A student types a question in their own words and the
system searches a Wikipedia corpus of finance and economics articles for the closest passages, using
MariaDB's native `VECTOR` type and `VECTOR INDEX`. Finance language is full of near-synonyms and
double meanings (VaR vs expected shortfall, implied vs realised volatility, "swap", "margin"), so
the project sets out to measure where this kind of search gets confused, and which fixes help.

Developed against **MariaDB 11.8.9** (Docker image `mariadb:11.8`), Python 3.12, embedding model
`BAAI/bge-small-en-v1.5` (384 dimensions).

## Start here

Three ways in, the lightest first. Requirements are in [Setup](#setup).

| You want to | Run | Then read |
|---|---|---|
| Learn vector search in plain SQL, without Python models | `make setup-sql`, then `make examples` | [Learn vector search in MariaDB](#learn-vector-search-in-mariadb): each step is one statement and its output |
| Ask your own questions | `make setup`, then `make search Q="..."`; or, after `make setup-sql`, `make search-light Q="..."` (no PyTorch) | [Ask one question](#ask-one-question), for the flags |
| Check our findings | `make reproduce` on a loaded database | [What we found](#what-we-found) and [Method](#method) |

## Contents

- [Headline results](#headline-results)
- [Ask one question](#ask-one-question)
- [Setup](#setup)
- [Learn vector search in MariaDB](#learn-vector-search-in-mariadb): [Look at a stored vector](#1-look-at-a-stored-vector); [Find the nearest passages](#2-find-the-nearest-passages); [Check that the index is used](#3-check-that-the-index-is-used); [A join can keep the index; rounding the sort key does not](#4-a-join-can-keep-the-index-rounding-the-sort-key-does-not); [Combine meaning with an ordinary filter](#5-combine-meaning-with-an-ordinary-filter); [Filter after the search, and lose everything](#6-filter-after-the-search-and-lose-everything); [Two indexes, one choice](#7-two-indexes-one-choice); [Meaning and keywords in one statement](#8-meaning-and-keywords-in-one-statement)
- [How it works](#how-it-works)
- [Data model](#data-model)
- [Design decisions](#design-decisions)
- [What we found](#what-we-found): [Which questions get confused, and does hybrid search help?](#1-which-questions-get-confused-and-does-hybrid-search-help); [Filtered search in one statement](#2-filtered-search-in-one-statement); [The index compared with an exact search](#3-the-index-compared-with-an-exact-search); [Every index build is a different graph](#4-every-index-build-is-a-different-graph); [Query traps](#5-query-traps); [One passage per article finds two more answers, not significantly](#6-one-passage-per-article-finds-two-more-answers-not-significantly); [Deletes, updates and other sessions](#7-deletes-updates-and-other-sessions); [Data quality problems in the source text](#8-data-quality-problems-in-the-source-text)
- [Method](#method)
- [Why MariaDB](#why-mariadb)
- [Where MariaDB is the worse home](#where-mariadb-is-the-worse-home)
- [Limitations](#limitations)
- [Team](#team)
- [Licence](#licence)

## Headline results

- **A filter in the same statement lost no recall in our runs.** With `WHERE a.category = ?`,
  `c.word_count >= ?` or an `EXISTS` on the link table in the vector query, MariaDB read the HNSW
  index in distance order on our build and dropped rejected rows until `LIMIT` rows passed. For 13
  filters admitting 3% to 93% of the passages, its top 5 matched an exact scan for all 60 questions
  (recall@5 = 1.000). On a fresh clone the optimizer chose the other safe plan for the same
  statement, an exact search over the rows the filter admits
  ([tutorial step 4](#4-a-join-can-keep-the-index-rounding-the-sort-key-does-not)). The usual
  workaround, "take the N nearest, then filter", lost up to 88% of the true top 5.
  ([filtered search](#2-filtered-search-in-one-statement))
- **A recall figure describes one index build.** Twenty fresh builds of the same 5,103 vectors gave
  recall@10 from 0.870 to 0.955 at the default `mhnsw_ef_search` of 20. ([index builds](#4-every-index-build-is-a-different-graph))
- **Five natural ways of writing the search silently switch the vector index off**, among them
  `ROUND()` in `ORDER BY`, a Euclidean distance on a cosine index and a missing `LIMIT`.
  ([query traps](#5-query-traps))
- **A delete through a foreign-key cascade quietly damages the vector index.** With a tenth of the
  articles deleted by `ON DELETE CASCADE`, recall@10 fell from 0.920 to 0.752 and 4 to 5 of the 60
  questions got no row at all from the index, while the same delete made directly on the passages,
  updates and re-inserts left it intact. Our schema therefore refuses that cascade.
  ([deletes, updates and other sessions](#7-deletes-updates-and-other-sessions))
- Adding keyword search to vector search **fixed 5 questions and broke 3**: no clear overall gain.
  All 60 question labels were reviewed by a team member who did not write them, and all were kept.

## Ask one question

```bash
python -m quantrag.search "how much do traders expect a stock price to move"
```

```
0.246  Hedge (finance) > Hedging a stock price
0.251  Technical analysis > Prices move in trends
0.252  Stock market > Behavior of stock prices
0.254  Margin (finance) > Price of stock for margin calls
0.255  Efficient-market hypothesis > Theoretical background
```

(Distances and headings only; the command also prints each passage. Run it inside the virtual
environment, `.venv/bin/python -m quantrag.search ...`, or as `make search Q="..."`. The search
goes through the approximate HNSW index, so on your build the list can differ a little: see
[Every index build is a different graph](#4-every-index-build-is-a-different-graph).)

The question is about implied volatility. The search returned passages about general stock price
behavior and hedging instead, probably because the question used everyday words ("traders", "stock
price", "move") rather than options terminology, so the embeddings matched surface words instead.
This is a single query, so it is an example, not a measurement.

Restrict the search with ordinary SQL conditions, and ask MariaDB how it ran the query:

```bash
python -m quantrag.search --category portfolio --explain "what is a volatility smile"
```

```
0.291  Factor investing > Low-volatility factor
0.294  Post-modern portfolio theory > Volatility skewness
0.351  Treynor ratio > Introduction
0.379  Post-modern portfolio theory > Applications
0.381  Risk parity > Introduction
query plan (EXPLAIN):
  table=c type=index key=embedding rows=5
  table=a type=eq_ref key=PRIMARY rows=1 Using where
vector index used: yes
```

| Flag | Meaning |
|---|---|
| `--k N` | number of passages (default 5) |
| `--category NAME` | only articles in one theme: derivatives, macro, microstructure, portfolio, risk, stochastic |
| `--min-words N` | only passages of at least N words |
| `--linked-from TITLE` | only articles that the article TITLE links to on Wikipedia |
| `--strategy auto\|index\|exact\|oversample` | how a filter is applied ([filtered search](#2-filtered-search-in-one-statement)); `auto` = `index` |
| `--mode hybrid` | vector and `FULLTEXT` rankings fused in one statement (no filters) |
| `--mode diverse` | one passage per article, the best of the 50 nearest (no filters, `--k` up to 50) |
| `--explain` | print the query plan and whether the vector index was used |
| `--embedder auto\|sentence-transformers\|onnx` | how the question is embedded; `onnx` needs no PyTorch (`make search-light`); `auto` uses sentence-transformers when it is installed |

Every statement lives in [quantrag/queries.py](quantrag/queries.py), written so it can be pasted
into the SQL client; values are always bound parameters.

## Setup

Requirements: Linux, Docker with Compose (v2, for `up --wait`), Python 3.12 with `venv`, and
`make`. On 2026-12-06 we followed this section from a fresh clone, in a new user account on Ubuntu
with no model cache and no database container. Every command ran without an error
([fresh-clone check](checks/fresh-clone-2026-12-06.md), with the terminal log). We have not tried
macOS or Windows. Setup uses only
those tools plus `grep` and `printf` in the Makefile, so macOS with Docker Desktop, or Windows
inside WSL 2, may work unchanged; on Windows outside WSL, `make` and the `.venv/bin/python` paths
will not. On macOS, [requirements.txt](requirements.txt) installs PyTorch's plain build, because
its CPU-only `+cpu` build exists only for Linux and Windows. PyTorch 2.15 has no build for Intel
Macs at all: there, use `make setup-sql` and `make search-light`, which need no PyTorch.

```bash
git clone https://github.com/rebekacaka/-mariadb-quant-vector-rag.git quantrag
cd quantrag
make setup
make search Q="what is value at risk"
```

`make setup` creates the virtual environment, creates `.env` from `.env.example` if it is missing,
starts MariaDB, creates the application user, loads the schema, ingests the articles, loads the
links between them and the 60 evaluation questions. The first run downloads the Python packages
and the embedding model. Running it again skips articles that are already loaded. To choose your
own root password, copy `.env.example` to `.env` and edit it before the first run; otherwise a
random one is written into `.env`, as is the application user's password.

The first run prints two warnings that are not errors:
- Hugging Face says the requests are unauthenticated: the model is public and needs no token.
- `transformers` says a sequence is longer than the model's maximum of 512 tokens: some passages
  are, and only their first 512 tokens are embedded ([data quality](#8-data-quality-problems-in-the-source-text)).

**Only the SQL tutorial?** `make setup-sql` loads the same data without PyTorch and without the
embedding model, which are most of the first run's download and time: it installs only PyMySQL
(into `.venv-sql`) and takes the passage vectors from the committed snapshot
[data_quant/chunk_vectors.f32.gz](data_quant/chunk_vectors.f32.gz), the exact vectors our results
were measured on, bound as MariaDB's binary `VECTOR` values. Before inserting anything,
`quantrag.ingest --vectors` cuts the articles into passages and refuses the snapshot unless its
manifest ([data_quant/chunk_vectors.json](data_quant/chunk_vectors.json)) matches their count and a
SHA-256 digest of their text.

To ask your own questions in this light setup, `make search-light Q="..."` adds onnxruntime and the
model's tokenizer to `.venv-sql`, still without PyTorch, and embeds the question with the same model's ONNX export
([quantrag/onnx_embedding.py](quantrag/onnx_embedding.py)), downloaded once from a fixed revision
and checked by SHA-256. It gives the same answers: in `make onnx-check` (2 runs,
[results/onnx_check.csv](results/onnx_check.csv)) the ONNX export re-made all 5,103 stored passage
vectors to within 2.4e-7 in any of the 384 numbers; all 60 questions got the same exact top 10 in
the same order, and the same 10 passages through the index, in the same order for 59 (in the
other, two passages almost the same distance away swap places 9 and 10).

The code connects as that application user, `quantrag` ([quantrag/app_user.py](quantrag/app_user.py),
`make user`), which can read and write the `quantrag` and `quantrag_test` databases and create the
experiments' scratch tables there, but holds no server-wide privilege. Only the schema load and
three measurements connect as `root`: two read the size of the hidden HNSW tablespace, a
server-wide view, and one changes `mhnsw_max_cache_size` with `SET GLOBAL`.

To regenerate the results below on your machine (about a minute and a half once the data is loaded):

```bash
make reproduce
```

It reloads the questions and writes `results/repro.csv`, `results/atlas_repro.csv`,
`results/sweep_repro.csv`, `results/filters_repro.csv`, `results/join_path_repro.csv`,
`results/diversity_repro.csv`, `results/traps_repro.csv` and `results/native_cost_repro.csv` next to the committed files, so
you can compare them without overwriting anything. Index-dependent numbers (recall, hit rates, verdicts)
will differ a little from ours, because your index is a different build: expect them inside the
ranges in [Every index build is a different graph](#4-every-index-build-is-a-different-graph).

`make reproduce-all` runs the same, plus the six longer experiments (`builds`, `m-sweep`,
`deletes`, `concurrency`, `mechanisms`, `restart-effect`), also into `*_repro.csv` files. They
work on scratch copies of the tables, so your data is not changed, but the database server is
restarted several times. On our laptop the whole run took 17 minutes.

Each experiment also has its own target:

| Target | Writes | Measures |
|---|---|---|
| `make setup-sql` | all tables | loads the corpus from the vector snapshot, without PyTorch or the model |
| `make search-light Q="..."` | nothing | the search with `--embedder onnx`, in `.venv-sql`, without PyTorch |
| `make user` | application user `quantrag` | creates it, or resets its password and rights |
| `make questions` | `questions` table | loads `data_quant/questions.csv` |
| `make eval NAME=run4` | `results/run4.csv` | recall@10 against an exact scan, hit@1, hit@5, latency |
| `make atlas NAME=run2` | `results/atlas_run2.csv` | found / confused / missed, vector vs hybrid |
| `make sweep NAME=a` | `results/sweep_a.csv` | recall and latency for `mhnsw_ef_search` 10 to 160, 5 runs |
| `make filters` | `results/filters.csv`, `results/filters_plans.csv` | filtered search: recall, short results and time per strategy and filter, 2 runs, plus query plans |
| `make join-path` | `results/join_path.csv` | chunks-only vs join statement on the same index, across `mhnsw_ef_search`, 2 runs |
| `make examples` | `results/examples.txt` | the SQL tutorial below, run as one script |
| `make builds` | `results/builds.csv` | recall and hit rates over 20 fresh index builds in a scratch table (your `chunks` table is not changed) |
| `make m-sweep` | `results/m_sweep.csv` | recall, time, insert cost and size for HNSW `M` 6, 16, 32, 10 scratch builds each |
| `make diversity` | `results/diversity.csv` | plain top 5 vs one passage per article: hit@5, verdicts, fixed/broke, 2 runs |
| `make intervals` | `results/intervals.csv` | 95% bootstrap intervals over the 60 questions (runs 3 and 4) and over the 20 builds; reads the committed files, no database |
| `make charts` | `img/*.png` | redraws the four charts below from the committed `results/*.csv` |
| `make traps` | `results/traps.csv` | which ways of writing the search lose the index, and the cost of a vector passed as text, 2 runs |
| `make restart-effect` | `results/restart_effect.csv` | recall in consecutive passes after a server restart, plain, after a wide warm-up and with the smallest cache, 2 runs (restarts the container) |
| `make native-cost` | `results/native_cost.csv` | insert time with and without the vector index, index size, embedding vs search time, 2 runs |
| `make deletes` | `results/deletes.csv` | recall, empty results and graph size after deletes (direct and by cascade), updates and re-inserts, 10 builds each |
| `make concurrency` | `results/concurrency.csv` | passages inserted while another session reads: found through the index, per isolation level, 6 builds each |
| `make onnx-check` | `results/onnx_check.csv` | the ONNX export against sentence-transformers: question vectors, their top 10, every stored passage vector, 2 runs |
| `make mechanisms` | `results/mechanisms.csv` | why the join is exact (`ANALYZE` across `mhnsw_ef_search`) and why `VEC_FromText` in `ORDER BY` is slow (cost per row scanned), 2 runs |

Without `NAME`, the experiment targets write the files without a suffix. A run name may
contain only letters, digits, `_` and `-`.

`make clean` removes the database **and its stored data**.

### Tests

```bash
make test       # 101 unit tests: chunking, metrics, CLI flags, SQL parameter order; no database
make test-db    # 23 integration tests against the running server
```

Neither needs the model or PyTorch: both run in the small `.venv-sql` environment (PyMySQL and the
test tools in [requirements-dev.txt](requirements-dev.txt)), and so does the CI job.

`make test-db` builds a separate database, `quantrag_test`, from the schema files and 30 real
passages with their stored vectors ([tests/fixtures/mini_corpus.json](tests/fixtures/mini_corpus.json)),
runs every changing test inside a transaction that is rolled back, and drops the database at the
end; your `quantrag` data is not touched. It checks that the search statements use the vector index
(and that a rounded sort key and `IGNORE INDEX` do not), that an article with passages cannot be
deleted while deleting its passages directly keeps the index answering, what a second session's
search sees of uncommitted and committed changes, that an article used as a question's correct
answer cannot be deleted, that
deleting a rival keeps the question, that a rollback leaves nothing behind, that a vector of the
wrong dimension is refused, and that the application user cannot change a server setting or read
the server's user table. Both suites run in GitHub Actions
([.github/workflows/tests.yml](.github/workflows/tests.yml)), the integration tests against a
MariaDB 11.8 service container, where an unreachable server fails the job instead of skipping.

## Learn vector search in MariaDB

Run these after [Setup](#setup); `make setup-sql` is enough. They need only the database, no Python. All the steps are in
[sql/examples.sql](sql/examples.sql): `make examples` runs them and saves the output to
[results/examples.txt](results/examples.txt), which is where every table below comes from. To try
them one at a time, open the SQL client:

```bash
docker compose exec db sh -c 'mariadb -u"$MARIADB_USER" -p"$MARIADB_PASSWORD" --default-character-set=utf8mb4 quantrag'
```

Three ideas first:

- An **embedding** is a list of numbers that a model computes from a text. Texts with similar meaning
  tend to get nearby lists. Here each passage has 384 numbers.
- **Cosine distance** compares the direction of two lists. Smaller means closer, and 0 means the same
  direction.
- A **vector index** finds close vectors without comparing every row. Its answer is approximate, so
  it can miss some true neighbours.

### 1. Look at a stored vector

```sql
SELECT chunk_id, LEFT(VEC_ToText(embedding), 60) AS first_numbers
FROM chunks ORDER BY chunk_id LIMIT 1;
```

| chunk_id | first_numbers |
|---|---|
| 1 | [-0.0295707,-0.0140064,-0.0596667,0.0463206,-0.0273069,-0.01 |

The column stores 384 four-byte numbers in MariaDB's binary `VECTOR` format; `VEC_ToText` turns
them into text, cut here to the first 60 characters.

### 2. Find the nearest passages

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

### 3. Check that the index is used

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

### 4. A join can keep the index; rounding the sort key does not

A join to show titles can still use the vector index:

```sql
EXPLAIN SELECT a.title, VEC_DISTANCE_COSINE(c.embedding, @q) AS distance
FROM chunks c JOIN articles a ON a.article_id = c.article_id
ORDER BY distance LIMIT 5;
```

`key` is `embedding` for `c` on our build. That is the optimizer's choice, not a rule. On a fresh
clone of this repository ([fresh-clone check](checks/fresh-clone-2026-12-06.md)) it chose a
different plan for this statement, the next one and the `ANALYZE` in step 5: read `articles`
first, then compute the distance of every passage of each article and sort them. That is an exact
search, so the rows returned were the same. We do not know what made the optimizer choose
differently. On our build, recomputing the table statistics (`ANALYZE TABLE`), giving scratch
copies of the tables empty or wrong statistics, and restarting the server all left the index plan
in place. Run the `EXPLAIN` on your own build to see which plan you get.

Now round the distance in the alias the query sorts by:

```sql
EXPLAIN SELECT a.title, ROUND(VEC_DISTANCE_COSINE(c.embedding, @q), 3) AS distance
FROM chunks c JOIN articles a ON a.article_id = c.article_id
ORDER BY distance LIMIT 5;
```

`type` becomes `ALL` and `Extra` says `Using filesort`: the sort key is now an expression the index
cannot deliver in order, so every row is compared and sorted. Round in the select list under another
name, and sort by the bare distance function, as in step 5.

### 5. Combine meaning with an ordinary filter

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
had passed. That is why the filter costs no recall ([filtered search](#2-filtered-search-in-one-statement)).
(This is our build's plan; for the exact plan a fresh clone got, see step 4.)

### 6. Filter after the search, and lose everything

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

### 7. Two indexes, one choice

With a length filter the optimizer can use the vector index or the B-tree index on `word_count`:

```sql
EXPLAIN SELECT c.chunk_id, VEC_DISTANCE_COSINE(c.embedding, @q) AS distance
FROM chunks c WHERE c.word_count >= 200
ORDER BY distance LIMIT 5;
```

It picks `key = embedding` with `Using where`. Add `IGNORE INDEX (embedding)` after `chunks c` and
the plan becomes `type = range`, `key = word_count`, 601 rows: only the long passages are compared.
For this 12% filter that exact plan was the faster one (section 2 of [What we found](#what-we-found)).

### 8. Meaning and keywords in one statement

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

## How it works

```mermaid
flowchart LR
  A[Wikipedia pages<br>data_quant/pages.jsonl] --> B[clean and chunk]
  B --> C[embed with bge-small]
  C --> D[(MariaDB<br>VECTOR + indexes)]
  Q[question] --> E[embed] --> D
  D --> R[nearest passages]
```

The corpus is 204 English Wikipedia articles (764,539 words) in six themes: macro (49),
derivatives (43), portfolio (29), stochastic (29), risk (27) and microstructure (27).
It is split into 5,103 chunks of at most about 200 words, each prefixed with `Title > Section`.

Which code does each step (every module starts with a docstring that explains it in more detail):

| Step | Modules | Make target |
|---|---|---|
| Build the corpus (run once, output committed) | [scripts/build_corpus.py](scripts/build_corpus.py) with [quantrag/fetch.py](quantrag/fetch.py) and [quantrag/corpus.py](quantrag/corpus.py); [scripts/build_links.py](scripts/build_links.py) | none: the outputs are in `data_quant/` |
| Create the tables and the database user | [sql/01_schema.sql](sql/01_schema.sql), [sql/02_word_count_index.sql](sql/02_word_count_index.sql), [quantrag/app_user.py](quantrag/app_user.py), [quantrag/db.py](quantrag/db.py) | `make schema`, `make user` |
| Clean, chunk, embed and load | [quantrag/ingest.py](quantrag/ingest.py) with [quantrag/chunking.py](quantrag/chunking.py) and [quantrag/embedding.py](quantrag/embedding.py), or the committed vectors through [quantrag/vector_file.py](quantrag/vector_file.py); [quantrag/links.py](quantrag/links.py); [quantrag/load_questions.py](quantrag/load_questions.py) with [quantrag/labels.py](quantrag/labels.py) | `make setup`, `make setup-sql`, `make questions` |
| Search | [quantrag/search.py](quantrag/search.py) (command line), [quantrag/search_args.py](quantrag/search_args.py) (flags), [quantrag/queries.py](quantrag/queries.py) (every search statement) | `make search` |
| Measure | [quantrag/evaluate.py](quantrag/evaluate.py) and one module per experiment (listed under [Method](#method)), scored by [quantrag/metrics.py](quantrag/metrics.py), named by [quantrag/runs.py](quantrag/runs.py) | one target per experiment |
| Report | [scripts/make_charts.py](scripts/make_charts.py), [scripts/check_numbers.py](scripts/check_numbers.py) | `make charts`, `make check-numbers` |

## Data model

```mermaid
erDiagram
  articles ||--o{ chunks : "is split into"
  articles ||--o{ article_links : "links from"
  articles ||--o{ article_links : "is linked to"
  articles ||--o{ questions : "is the answer to"
  articles |o--o{ questions : "is the rival in"
  articles {
    INT article_id PK
    VARCHAR(255) title UK
    VARCHAR(64) category "one of six themes"
    VARCHAR(512) url
  }
  chunks {
    INT chunk_id PK
    INT article_id FK "ON DELETE RESTRICT"
    VARCHAR(255) section
    INT word_count "B-tree index"
    TEXT chunk_text "FULLTEXT index"
    INT chunk_index "unique per article"
    VECTOR(384) embedding "VECTOR INDEX M=6 DISTANCE=COSINE"
  }
  article_links {
    INT from_article_id PK, FK "ON DELETE CASCADE"
    INT to_article_id PK, FK "ON DELETE CASCADE"
  }
  questions {
    INT question_id PK
    VARCHAR(500) question_text UK
    VARCHAR(32) category
    INT correct_article_id FK "ON DELETE RESTRICT"
    INT rival_article_id FK "NULL, ON DELETE SET NULL"
    VARCHAR(512) source_url
    VARCHAR(16) wording
  }
```

Full definition: [sql/01_schema.sql](sql/01_schema.sql), plus an index on `chunks(word_count)` in
[sql/02_word_count_index.sql](sql/02_word_count_index.sql). `article_links` holds 5,847 links
between corpus articles, loaded by [quantrag/links.py](quantrag/links.py) from the committed
snapshot [data_quant/links.jsonl](data_quant/links.jsonl). `questions` is loaded from [data_quant/questions.csv](data_quant/questions.csv).
The passage vectors are also committed, as written by
[scripts/export_vectors.py](scripts/export_vectors.py) from our database, for `make setup-sql`.

Splitting articles and chunks into two tables avoids repeating article metadata (title, category,
URL) across 5,103 chunk rows and keeps article-level deduplication (UNIQUE on title) clean.
`questions` uses `ON DELETE RESTRICT` so deleting or re-ingesting an article never accidentally
wipes evaluation ground truth, and `SET NULL` for the optional rival. `article_links` uses
`ON DELETE CASCADE`: a link means nothing without both articles. `chunks` started with a cascade too,
since passages have no meaning without their article, and now uses `RESTRICT`: InnoDB carries out a
cascade below the server layer that maintains the vector index, which then keeps entries for rows
that no longer exist and returns too few rows near them, or none
([section 7 of What we found](#7-deletes-updates-and-other-sessions)). To delete an article, delete
its passages first (`DELETE FROM chunks WHERE article_id = ?`), then the article; the database
refuses the other order. We changed the live table in place
(`ALTER TABLE ... DROP FOREIGN KEY ..., ADD CONSTRAINT ..., ALGORITHM=INPLACE`), which keeps the
table's and the graph's tablespaces, so the measured index is the same one.

`word_count` sits on `chunks` rather than being computed in queries so that a length filter is an
ordinary indexed column. The B-tree index on it pays off when the filter is selective: for
`word_count >= 200` (12% of passages) the exact scan reads only those rows through it and took
1.4 ms in both runs, faster than the vector index path (2.9–3.0 ms) and exact by construction
([results/filters_plans.csv](results/filters_plans.csv)). The vector index itself is declared in the
table, `VECTOR INDEX (embedding) M=6 DISTANCE=COSINE`, so it is maintained by the same transactions
that insert and delete chunks.

## Design decisions

Each choice, why we made it, and what it costs. Where a cost was measured, the last column links
the results file it comes from.

| Decision | Choice | Why | Cost, and evidence |
|---|---|---|---|
| Chunk size | At most about 200 words: whole paragraphs, never across a section | Fits the model's 512-token window with the `Title > Section` prefix; keeps the author's own units | Answers that span two chunks are split; 22.5% of chunks are under 80 words ([results/filters.csv](results/filters.csv)). Other sizes not compared |
| Overlap | None | Chunks end at paragraph boundaries, so there is no arbitrary cut to bridge; overlap would fill the top 5 with near-duplicates | A sentence loses the previous paragraph's context. Not measured |
| Title prefix | `Title > Section` before every chunk | Ties short passages ("Definition") to their topic | The prefix words count toward the 200 |
| Embedding model | `BAAI/bge-small-en-v1.5`, 384 dimensions, normalised, with its query instruction | Runs on a laptop CPU with no API key; small vectors keep the index small | A lower quality ceiling than larger models, none compared. 11.7 ms to embed a question ([results/native_cost.csv](results/native_cost.csv)) |
| Distance | Cosine (`DISTANCE=COSINE`) | The model is trained for cosine; the index must use the queries' function | None found |
| `M` | 6 (the default) in our schema; **16 recommended** for a new deployment | Measure the default before copying a value tuned elsewhere; the `M` sweep below shows `M=16` at recall@10 0.99 with the default `ef_search` | `M=16` makes inserts 2.6 times slower. We kept 6: changing it would rebuild the index every result here was measured on |
| `mhnsw_ef_search` | 20 (the default) everywhere | One setting for every experiment; with `M=16`, 20 is already enough | With `M=6`, 40 would raise recall and narrow the spread between builds for well under 1 ms (table below) |
| Filtered search | Filter in the same statement (`--strategy auto`) | Best of the three strategies measured (section 2 of What we found) | 1.6 to 2.6 ms slower than taking the 100 nearest and then filtering, which loses neighbours |

`mhnsw_ef_search` sweep ([quantrag/sweep.py](quantrag/sweep.py), `make sweep`, 5 runs on the
build made at ingest; range over the runs) and the build spread at the same settings ([quantrag/builds.py](quantrag/builds.py)):

| `mhnsw_ef_search` | recall@10, 5 runs | median ms per query | recall@10 over 20 builds |
|---|---|---|---|
| 10 | 0.828 to 0.870 | 0.31 to 0.74 | 0.772 to 0.923 |
| 20 | 0.905 to 0.915 | 0.36 to 0.89 | 0.870 to 0.955 |
| 40 | 0.952 to 0.955 | 0.44 to 0.93 | 0.945 to 0.985 |
| 80 | 0.980 | 0.49 to 1.05 | - |
| 160 | 0.993 | 0.64 to 1.42 | - |

Raw data: [results/sweep.csv](results/sweep.csv), from a session that began with
`docker compose restart db`, and [results/builds.csv](results/builds.csv). The lower values at ef 10
and 20 come from the first run in the session; later runs gave the upper ones. The same sweep ran in
two more sessions: [results/sweep_a.csv](results/sweep_a.csv), the first session, has the same low
first run, and [results/sweep_b_warm.csv](results/sweep_b_warm.csv), with no restart before it, gives
0.870 and 0.915 from its first run on. That contrast is how the cache effect in
[Every index build is a different graph](#4-every-index-build-is-a-different-graph) was first seen.

![Recall@10 rises from 0.86 at ef 10 to 0.99 at ef 160 while the median query time stays between 0.3 and 1.4 ms](img/ef_sweep.png)

`M` sweep ([quantrag/m_sweep.py](quantrag/m_sweep.py), `make m-sweep`): each `M` was built 5
times in each of 2 runs (10 builds), in a scratch copy of `chunks` filled with
`INSERT ... SELECT`, so the effect of `M` is not mixed up with the luck of one build. Mean recall@10
over the 10 builds, lowest build in brackets, and the mean of the per-build median query time:

| `M` | insert 5,103 rows | ef 10 | ef 20 | ef 40 | ef 80 | ms at ef 20 |
|---|---|---|---|---|---|---|
| 6 | 0.86 s | 0.879 (0.827) | 0.937 (0.905) | 0.969 (0.935) | 0.988 (0.985) | 0.27 |
| 16 | 2.26 s | 0.978 (0.958) | 0.991 (0.983) | 0.998 (0.997) | 0.999 (0.997) | 0.29 |
| 32 | 5.86 s | 0.994 (0.990) | 0.996 (0.993) | 1.000 (0.998) | 1.000 (1.000) | 0.34 |

![Recall@10 by M: M=16 and M=32 stay above 0.95 from ef 10, while M=6 starts at 0.88 and needs ef 80 to reach 0.99](img/m_sweep.png)

Raw data: [results/m_sweep.csv](results/m_sweep.csv). `M=6` shows a ceiling here: it needs
`ef_search` 80 to reach what `M=16` reaches at 10, and even then its worst build is lower. `M=16`
at the default `ef_search` is the cheapest setting with every build above 0.98; `M=32` costs 2.6
times the insert time of `M=16` for at most 0.016 more recall. On disk, the HNSW tablespace was
13.6 MB for both `M=6` and `M=16` and 15.7 MB for `M=32` (the file grows in large steps, so small
differences do not show). The hit@5 of the correct article hardly moves (0.76 to 0.77 at ef 20):
on this corpus the index finds nearly the same top 5 either way, and what limits quality is the
model, not the graph.

## What we found

All numbers are from MariaDB 11.8.9 in Docker on one laptop (Intel i5-1145G7), 5,103 chunks,
vector index `M=6`, `mhnsw_ef_search=20` unless stated. Sections 1 and 3 were measured on the
index built at ingest. Adding the `word_count` index later rebuilt the table and its vector index;
sections 2 and 5 were measured after that, and section 4 on 20 fresh builds. Section 4 explains why
this matters.

### 1. Which questions get confused, and does hybrid search help?

Each question has a correct article and often a **rival** article that is easy to mix up with it.
A question is **found** if the correct article is in the top 5 passages and ahead of the rival,
**confused** if the rival is in the top 5 and ahead, and **missed** otherwise. Hybrid search merges
vector and `FULLTEXT` rankings with reciprocal rank fusion (50 candidates each, constant 60).

| Category (12 each) | Found, vector | Found, hybrid | Fixed | Broke |
|---|---|---|---|---|
| polysemy | 10 | 12 | 2 | 0 |
| definition | 8 | 9 | 1 | 0 |
| direction | 7 | 7 | 2 | 2 |
| near synonym | 7 | 7 | 0 | 0 |
| acronym | 7 | 6 | 0 | 1 |
| **All 60** | **39** | **41** | **5** | **3** |

Over all questions, confused went from 12 to 11 and missed from 9 to 8. With 5 fixed against 3
broken, a two-sided sign test gives p of about 0.73, so this could easily be chance. Two runs gave
the same verdict for every question under both methods. Positions further down the 50-candidate
lists did move: 17 of 120 rows changed a position, 4 of those inside the top 5, none enough to
change a verdict. Raw verdicts: [results/atlas.csv](results/atlas.csv) and
[results/atlas_run2.csv](results/atlas_run2.csv) (`make atlas NAME=run2`).

![Found, confused and missed questions per category, vector and hybrid; hybrid finds all 12 polysemy questions and one fewer acronym question](img/atlas.png)

### 2. Filtered search in one statement

The experiment ([quantrag/filters.py](quantrag/filters.py), `make filters`). A filtered search asks
for the 5 nearest passages among those that pass an ordinary condition. Three single statements
([quantrag/queries.py](quantrag/queries.py)) answer it:

- **exact**: the filter in the `WHERE`, vector index switched off with `IGNORE INDEX (embedding)`.
  Exact by construction, so it is the ground truth here.
- **index**: the same statement with the optimizer free to choose. On our build the plan reads
  `chunks` through the vector index (`key = embedding`) and applies the filter to each row it reads
  (a fresh clone got an exact plan instead: tutorial step 4).
- **oversample**: the N nearest passages through the index in a derived table, then the filter
  (N = 20 or 100 below). This is the common workaround when a vector store cannot filter.

Three kinds of filter: an article's theme (`a.category = ?`), a passage's length
(`c.word_count >= ?`), and **linked from** an article: only articles that a given article links to
on Wikipedia, an `EXISTS` subquery on a third table, `article_links`
(`--linked-from "Value at risk"`). The three link sources were chosen before the run for their
spread of selectivity.

60 questions × 13 filters, 2 runs (recall identical in both), on mains power, on a server
restarted shortly before the run; times are medians of each run's timed pass, in milliseconds, as
the range over the two runs (one value when both runs agree to 0.1 ms).
"Short" is the share of queries that returned fewer than 5 rows.

| Filter | Admits | exact, ms | index: recall@5 / ms | oversample N=20: recall / short | N=100: recall / short / ms |
|---|---|---|---|---|---|
| linked from *Market microstructure* | 2.7% | 2.7–2.8 | 1.000 / 3.3–3.4 | 0.12 / 93% | 0.48 / 73% / 1.0–1.1 |
| linked from *Implied volatility* | 7.3% | 2.8–2.9 | 1.000 / 3.1 | 0.21 / 85% | 0.63 / 53% / 1.1–1.2 |
| `category = portfolio` | 8.3% | 4.8 | 1.000 / 3.1 | 0.26 / 83% | 0.65 / 47% / 1.2 |
| `category = risk` | 8.4% | 4.8–4.9 | 1.000 / 3.1–3.2 | 0.25 / 83% | 0.55 / 62% / 1.1–1.2 |
| `category = microstructure` | 9.9% | 4.8–4.9 | 1.000 / 3.0–3.1 | 0.33 / 85% | 0.71 / 43% / 1.1–1.2 |
| `word_count >= 200` | 11.8% | 1.4 | 1.000 / 2.9–3.0 | 0.51 / 88% | 0.99 / 0% / 1.1 |
| linked from *Value at risk* | 16.5% | 3.1–3.2 | 1.000 / 3.0–3.1 | 0.47 / 65% | 0.88 / 15% / 1.1–1.2 |
| `category = derivatives` | 17.8% | 4.7 | 1.000 / 2.9–3.0 | 0.47 / 65% | 0.91 / 8% / 1.2 |
| `category = stochastic` | 19.9% | 5.2–5.3 | 1.000 / 3.7 | 0.15 / 88% | 0.28 / 80% / 1.1 |
| `category = macro` | 35.8% | 4.7–4.8 | 1.000 / 3.0 | 0.33 / 72% | 0.77 / 32% / 1.1 |
| `word_count >= 150` | 50.7% | 4.5–4.7 | 1.000 / 2.9 | 0.98 / 0% | 1.00 / 0% / 1.1 |
| `word_count >= 80` | 77.5% | 6.6–6.8 | 1.000 / 2.9–3.0 | 0.99 / 0% | 1.00 / 0% / 1.2 |
| `word_count >= 40` | 92.6% | 8.0–8.2 | 1.000 / 2.8–3.0 | 0.99 / 0% | 1.00 / 0% / 1.1–1.2 |

Raw data: [results/filters.csv](results/filters.csv); plans: [results/filters_plans.csv](results/filters_plans.csv).

![Recall@5 per filter: the filter in the statement stays at 1.0 for every filter; taking the 100 nearest and then filtering drops as low as 0.28, the 20 nearest as low as 0.12](img/filters.png)

What this shows:

- **MariaDB's own plan keeps recall when the filter is in the statement.** The **index** strategy
  matched the exact top 5 for every question under every filter, including the link filter that
  admits 2.7% of the passages through a subquery on another table, and never returned fewer than 5
  rows. `ANALYZE` shows why (tutorial step 5): on our build the index is read in distance order
  until `LIMIT` rows pass the filter, 168 rows for one `risk` query. The index is still approximate: 1.000 holds
  for this build in this cache state, and section 4 shows that both can change what a search
  returns.
- **Oversampling fails on the filters that matter.** A category admitting 36% of all passages still
  left 32% of queries short at N = 100, and `stochastic` (20%) kept only 0.28 of the true top 5. A
  question's nearest passages sit in its own theme, so the share of the table a filter admits
  understates how few of *those* neighbours pass it. Link filters fail the same way, worst of all:
  at 2.7%, 73% of queries were short even at N = 100. Length filters, which cut across themes,
  behaved as their share predicts.
- **Raising `mhnsw_ef_search` did not help oversampling.** Every oversample cell was repeated with
  `mhnsw_ef_search` raised to N (50, 100): recall was unchanged in all of them. With `LIMIT N` above
  `ef_search`, the index already returned N rows.
- **For a selective length filter, a B-tree beats the vector index.** The exact scan of
  `word_count >= 200` uses the `word_count` index (601 rows estimated, `Using index condition`) and
  took 1.4 ms against 2.9–3.0 ms for the vector index path. For a filter that admits most rows,
  the exact scan is the slowest option (8.0–8.2 ms at 93%).

So the CLI default (`--strategy auto`) is **index**. Limits: one index build, one corpus of 5,103
passages, 13 filters of three kinds; recall is against the exact top 5 of the same filter. The
links include those in Wikipedia's navigation boxes, not only in the prose, and were fetched on
2026-12-03, later than the article text.

### 3. The index compared with an exact search

Top 10 passages for the 60 questions. The exact search uses `IGNORE INDEX (embedding)`. Times are
medians of the database query only, after a warm-up pass, without embedding the question.

| | [results/run3.csv](results/run3.csv) | [results/run4.csv](results/run4.csv) |
|---|---|---|
| Recall@10 of the index against the exact result | 0.905 | 0.905 |
| Index search, median | 0.83 ms | 0.64 ms |
| Exact search, median | 7.11 ms | 6.52 ms |
| Correct article in top 1 / top 5 (index) | 0.500 / 0.767 | 0.500 / 0.767 |

How sure these figures are: 95% bootstrap intervals over the 60 questions
([results/intervals.csv](results/intervals.csv), `make intervals`) are 0.853 to 0.950 for
recall@10, 0.367 to 0.633 for top 1 and 0.650 to 0.867 for top 5, the same in both runs. With 60
questions, a difference of a few points between two hit rates is within this noise. The median
times are tighter: 0.737 to 0.897 ms and 0.595 to 0.678 ms for the index, 6.677 to 9.046 ms and
6.396 to 6.659 ms for the exact search (run 3, run 4).

The index was about 9 to 10 times faster and returned about 90% of the exact top 10 **on this
build**. Over 20 other builds, the same measurement ranged from 0.870 to 0.955 (next section).
Each column is one `make eval NAME=...` run, one row per question.

Two earlier runs, [results/run1.csv](results/run1.csv) and [results/run2.csv](results/run2.csv),
gave the same recall and hit rates, but their exact search took a median of 689 and 701 ms. Back
then the evaluation passed the question vector as text, inside `VEC_FromText(%s)` in the statement,
which makes the exact scan about 100 times slower ([Query traps](#5-query-traps) measures it). We
keep those files as a record and do not use their times; the evaluation now converts the vector
once and binds it as binary.

### 4. Every index build is a different graph

We found this by accident: adding the `word_count` index rebuilt the `chunks` table, and recall@10
of the same 60 questions changed although not a single row had. HNSW links each inserted vector
into a layered graph, and two loads of the same rows can produce different graphs.

An experiment ([quantrag/builds.py](quantrag/builds.py), `make builds`) measures the spread. Each
build is a fresh scratch table, `CREATE TABLE chunks_build LIKE chunks` filled with
`INSERT ... SELECT * FROM chunks` over a new connection: the same insert path as loading the data.
For each build, the 60 questions are scored as in section 3. 10 builds per run, 2 runs:

| `mhnsw_ef_search` | recall@10: mean (sd) | min to max | hit@5: mean | min to max |
|---|---|---|---|---|
| 10 | 0.862 (0.035) | 0.772 to 0.923 | 0.723 | 0.667 to 0.767 |
| 20 (default) | 0.928 (0.023) | 0.870 to 0.955 | 0.751 | 0.717 to 0.767 |
| 40 | 0.970 (0.010) | 0.945 to 0.985 | 0.765 | 0.750 to 0.783 |

Raw data: [results/builds.csv](results/builds.csv). The mean recall@10 of a fresh build at the
default ef 20 has a 95% bootstrap interval of 0.917 to 0.937 over these 20 builds
([results/intervals.csv](results/intervals.csv)).

- A single recall figure is one draw. The 0.905 in section 3 is inside the range, but a reader who
  runs `make setup` gets a build of their own and will see a different value.
- A wider search narrows the spread: the range shrinks from 0.15 at ef 10 to 0.04 at ef 40. Raising
  `mhnsw_ef_search` buys stability as well as recall.
- Whether the correct *article* is found (hit@5) moves much less than recall: most missed neighbours
  are other passages of articles already in the top 5.

**The same build also answers differently depending on what is in the server's cache.** In
practice: after a restart, run one wide warm-up pass of queries before measuring or serving, and
keep `mhnsw_max_cache_size` (16 MiB by default) above the size of the index
([Where MariaDB is the worse home](#where-mariadb-is-the-worse-home) measures 13.6 MB for ours).

The evidence: MariaDB keeps the HNSW graph in an in-memory cache of at most `mhnsw_max_cache_size`
bytes. Right after a restart, the first pass over the 60 questions found fewer true neighbours
than the passes after it. An experiment ([quantrag/restart_effect.py](quantrag/restart_effect.py),
`make restart-effect`) starts each condition from `docker compose restart db` and runs 4 passes at
`mhnsw_ef_search` 10. We wrote down beforehand what a cache effect would look like: a lower first
pass, no drop after a wide warm-up, and lower recall throughout with a small cache.

| Condition, after a restart | pass 1 | pass 2 | pass 3 | pass 4 |
|---|---|---|---|---|
| plain | 0.815 / 0.815 | 0.857 / 0.857 | 0.857 / 0.857 | 0.857 / 0.857 |
| one pass at ef 160 first | 0.858 / 0.857 | 0.858 / 0.857 | 0.858 / 0.857 | 0.858 / 0.857 |
| `mhnsw_max_cache_size` at its minimum (1 MiB) | 0.780 / 0.790 | 0.792 / 0.788 | 0.785 / 0.792 | 0.793 / 0.790 |

recall@10 against the exact top 10, run 1 / run 2. Raw data:
[results/restart_effect.csv](results/restart_effect.csv). All three predictions held in both runs,
so the evidence supports the cache as the cause of the restart effect. How the cache changes the
search is a question for the server source, which we have not read.

### 5. Query traps

**Several natural ways of writing the search silently lose the index.** They still return correct
rows, by comparing every row and sorting, so the mistake does not show in the results. An experiment
([quantrag/traps.py](quantrag/traps.py), `make traps`, `EXPLAIN` on `chunks` alone, 2 runs,
same plans):

| `ORDER BY` ... | Vector index used |
|---|---|
| `VEC_DISTANCE_COSINE(embedding, ?) LIMIT 10` | yes |
| `VEC_DISTANCE(embedding, ?) LIMIT 10` (takes the index's own metric) | yes |
| `VEC_DISTANCE_COSINE(?, embedding) LIMIT 10` (arguments swapped) | yes |
| `ROUND(VEC_DISTANCE_COSINE(embedding, ?), 3) LIMIT 10` | **no** |
| `VEC_DISTANCE_EUCLIDEAN(embedding, ?) LIMIT 10` on a cosine index | **no** |
| `1 - VEC_DISTANCE_COSINE(embedding, ?) DESC LIMIT 10` (a similarity) | **no** |
| `VEC_DISTANCE_COSINE(embedding, ?) DESC LIMIT 10` (farthest first) | **no** |
| `VEC_DISTANCE_COSINE(embedding, ?)` without `LIMIT` | **no** |

Raw data: [results/traps.csv](results/traps.csv). The rounding trap is the easiest to fall into:
rounding for display in the select list is fine, but an alias of a rounded value used in
`ORDER BY` is the rounded value (tutorial step 4). Our first notes blamed the join; isolating the
cases showed it was the rounding.

**A join that sorts by distance takes a slower path that is exact.** In short: when `chunks` is
joined to another table in the same `ORDER BY ... LIMIT`, MariaDB searches the whole HNSW graph,
so the answer is exact, `mhnsw_ef_search` has no effect, and each search costs about 2.5 ms more.
Put the vector search in a derived table (tutorial step 2) to keep the fast approximate path.

An experiment ([quantrag/join_path.py](quantrag/join_path.py), `make join-path`, 2 runs with
identical recall): recall@10 against the exact scan for the 60 questions.

| `mhnsw_ef_search` | 1 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|
| `chunks` only, `ORDER BY` distance `LIMIT 10` | 0.948 | 0.948 | 0.948 | 0.978 | 0.987 |
| `chunks JOIN articles`, same `ORDER BY ... LIMIT 10` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

- Both plans show `key = embedding`, but the join took a median of about 2.8 ms at every setting
  against about 0.2 ms for `chunks` alone ([results/join_path.csv](results/join_path.csv)).
- Why (`ANALYZE`, [quantrag/mechanisms.py](quantrag/mechanisms.py), `make mechanisms`, 2 runs,
  [results/mechanisms.csv](results/mechanisms.csv)): both shapes read only 10 rows from `chunks`,
  so the extra time is in the graph search. The join took 2.15 to 2.30 ms at every `ef_search` from
  20 to 10,000; the single-table form took as long only near the table's size (1.9 ms at 4,000;
  2.1 to 2.2 ms at 5,103 and 10,000). The joined search is as wide as the table.
- A join is not the cheap way to an exact answer: the single-table form is already exact at
  `ef_search` 1,000 (0.8 ms).
- The same path is why filtered search in one statement (section 2) loses nothing.

**Converting the query vector inside `ORDER BY` made the exact search about 100 times slower.**
In short: `VEC_FromText` in the statement is evaluated again for every row compared, so convert the
vector once and bind the bytes, as every timed statement in this project does.

With `VEC_FromText(?)` in the statement, the exact search took a median of 656 and 658 ms in two
runs; binding a vector converted once beforehand took 6.7 ms (`make traps`, 10 questions,
[results/traps.csv](results/traps.csv)). The index search barely notices (0.82 to 0.88 ms against
0.40 to 0.66 ms), because it computes few distances. The text is converted again for every row
compared (`make mechanisms`, 2 runs, 10 questions,
[results/mechanisms.csv](results/mechanisms.csv)): one `VEC_FromText` of a question vector took 94
to 112 µs, measured alone with `BENCHMARK(1000, ...)`, and the exact scan over the first N rows
took 95 to 110 µs per row more with the text than with bytes, for every N from 500 to 5,103.

### 6. One passage per article finds two more answers, not significantly

Long articles have many chunks, so the 5 nearest passages often come from only one or two articles.
`--mode diverse` keeps each article's best passage among the 50 nearest, so its top 5 names five
articles: one window function over the derived table, shown in [sql/examples.sql](sql/examples.sql)
step 10. An experiment ([quantrag/diversity.py](quantrag/diversity.py), `make diversity`, 2
runs, identical; the 50 candidates were fixed before the run):

| Distinct articles in the plain top 5 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Questions | 9 | 19 | 14 | 12 | 6 |

| Top 5 | correct article in it | found | confused | missed |
|---|---|---|---|---|
| plain | 46 of 60 (0.767) | 39 | 12 | 9 |
| diverse | 48 of 60 (0.800) | 40 | 13 | 7 |

The plain list is dominated by one or two articles for almost half of the questions (28 of 60), so
the length bias is real. Yet it rarely hides the answer: the diverse list brings the correct article
in for 2 questions, and one of them only behind the rival, so 1 question changed from missed to
found and none broke (sign test p = 1.0). Diversity changes what a reader sees, five sources instead
of two, more than whether the answer is there. Raw data: [results/diversity.csv](results/diversity.csv).

### 7. Deletes, updates and other sessions

A corpus changes: articles are removed and passages re-embedded, while others search. MariaDB
updates the HNSW graph row by row, inside the transaction. An experiment
([quantrag/deletes.py](quantrag/deletes.py), `make deletes`) makes a fresh build of the corpus in
scratch tables, with a real `ON DELETE CASCADE` between them, changes the passages of the 20
articles whose id is a multiple of 10 (434 passages), and scores the 60 questions against the exact
top 10 of the rows that remain. 5 builds per condition, 2 runs: mean (min to max) over the 10
builds.

| Change | Passages | recall@10, ef 20 | recall@10, ef 40 | Questions with no row (fewer than 10), ef 20 | Graph tablespace |
|---|---|---|---|---|---|
| none (fresh build) | 5,103 | 0.920 (0.887 to 0.940) | 0.967 | 0 (0) | 13.6 MB |
| `DELETE FROM chunks`, then the articles | 4,669 | 0.933 (0.902 to 0.963) | 0.969 | 0 (0) | 13.6 MB |
| `DELETE FROM articles`, passages removed by the cascade | 4,669 | **0.752** (0.732 to 0.768) | **0.767** | **4 to 5 (16 to 21)** | 13.6 MB |
| the cascade, then `ALTER TABLE ... FORCE` | 4,669 | **0.745** (0.707 to 0.768) | **0.766** | **4 to 5 (17 to 20)** | 13.6 MB |
| the cascade, then the vector index dropped and added again | 4,669 | 0.927 (0.880 to 0.958) | 0.964 | 0 (0) | 12.6 MB |
| passages deleted and inserted again | 5,103 | 0.927 (0.902 to 0.952) | 0.967 | 0 (0) | 13.6 MB |
| vectors updated to another passage's, then back | 5,103 | 0.920 (0.900 to 0.942) | 0.968 | 0 (0) | 13.6 or 14.7 MB |

Raw data: [results/deletes.csv](results/deletes.csv).

- **Ordinary deletes and updates keep the index working.** Every condition that changes `chunks`
  with its own statements stays within the spread of fresh builds
  ([section 4](#4-every-index-build-is-a-different-graph)).
- **A cascade does not.** The passages are gone from the table, but the graph still holds them;
  searches near them return too few rows or none, without an error or a warning, and a wider
  `mhnsw_ef_search` does not help. `ALTER TABLE ... FORCE` does not repair it; dropping and adding
  the vector index does. Triggers are known not to fire
  on cascades because InnoDB performs them below the server layer; we think the vector index, kept
  at the server layer, is passed over for the same reason, but have not confirmed this in the server
  source. The vector pages of the MariaDB documentation that we read do not mention it.
- **Deleting does not give the space back.** The graph's tablespace stays at 13.6 MB after a tenth
  of the passages are deleted; only rebuilding the index shrinks it, and updating vectors can grow
  it.

**Another session's work stays invisible until it commits.** Integration tests
([tests/test_db.py](tests/test_db.py), two extra connections, `make test-db`) check that a vector
search through the index never returns another session's uncommitted passages, still returns
passages another session has deleted but not committed, and under REPEATABLE READ (InnoDB's
default) gives the same answer within a transaction even after another session commits new
passages. On the small test table we also saw such a passage stay missing from index searches,
in every session, until `FLUSH TABLES`. A second experiment
([quantrag/concurrency.py](quantrag/concurrency.py), `make concurrency`, 3 builds per condition,
2 runs) looked for that on the full corpus: a writer inserts the 434 passages while a reader holds
a REPEATABLE READ or READ COMMITTED transaction open, then each passage is searched with its own
vector. With a reader at either level, 430 to 434 of the 434 came back in their own top 10 through
the index, as with no reader at all (431 to 434); with the index off, all 434. So we could not
reproduce it at this size, and do not know its cause. Raw data:
[results/concurrency.csv](results/concurrency.csv).

### 8. Data quality problems in the source text

| Problem | Measured |
|---|---|
| Formulas arrive as one symbol per line | 71% of non-empty lines had 3 characters or fewer |
| A 200-word limit does not limit tokens (leftover LaTeX) | 194 of 5,103 chunks exceed the model's 512 tokens |
| A whole paragraph wrapped in heading marks | broke ingest for one article until fixed |

The effect of the first two on search quality is not measured yet.

## Method

1. Fetch 204 articles through the MediaWiki API ([scripts/build_corpus.py](scripts/build_corpus.py));
   the text is committed, so results do not change when Wikipedia does.
2. Clean formula residue, split by section into chunks of about 200 words, and embed them
   ([quantrag/ingest.py](quantrag/ingest.py)).
3. Questions are embedded with the search instruction suggested for the BGE model.
4. `make eval NAME=<run>` ([quantrag/evaluate.py](quantrag/evaluate.py)) measures recall, hit
   rates and time; `make atlas` ([quantrag/atlas.py](quantrag/atlas.py)) produces the verdicts;
   `make sweep` ([quantrag/sweep.py](quantrag/sweep.py)) measures the `mhnsw_ef_search` trade-off;
   `make filters` ([quantrag/filters.py](quantrag/filters.py)) compares the three filtered-search
   strategies; `make join-path` ([quantrag/join_path.py](quantrag/join_path.py)) compares two
   statement shapes on the same index; `make builds` ([quantrag/builds.py](quantrag/builds.py)) repeats the evaluation over
   fresh index builds and `make m-sweep` ([quantrag/m_sweep.py](quantrag/m_sweep.py)) does so for
   other values of `M`; `make diversity` ([quantrag/diversity.py](quantrag/diversity.py)) compares
   the diverse mode with the plain top 5; `make native-cost`
   ([quantrag/native_cost.py](quantrag/native_cost.py)) measures what the index costs; `make deletes`
   ([quantrag/deletes.py](quantrag/deletes.py)) and `make concurrency`
   ([quantrag/concurrency.py](quantrag/concurrency.py)) change the passages of scratch builds;
   `make mechanisms` ([quantrag/mechanisms.py](quantrag/mechanisms.py)) tests two explanations with
   `ANALYZE` and `BENCHMARK`; `make restart-effect`
   ([quantrag/restart_effect.py](quantrag/restart_effect.py)) restarts the server between passes;
   `make onnx-check` ([quantrag/onnx_check.py](quantrag/onnx_check.py)) compares the two embedders.
   All read the questions loaded by `make questions`. `make reproduce` reruns the eight short ones
   (about a minute and a half); `make reproduce-all` adds the six long ones (`builds`, `m-sweep`,
   `deletes`, `concurrency`, `mechanisms`, `restart-effect`; 17 minutes on our laptop). Neither
   runs `onnx-check`, which installs onnxruntime and downloads the model's ONNX export first.
5. Every query vector is converted to MariaDB's binary format once, before timing. Each timed pass
   follows an untimed warm-up pass; times are medians; every experiment ran at least twice, and a
   prediction was written down before the `ef_search` sweep and the filtered-search experiment.
   The headline evaluation figures also get 95% percentile bootstrap intervals over the questions
   and over the builds ([quantrag/intervals.py](quantrag/intervals.py), 10,000 resamples, fixed
   seed).

## Why MariaDB

Because the vectors and article data are in one database, a filtered semantic search is one SQL
statement, and MariaDB's optimizer combines the vector index with the relational filter: it reads
the index in distance order and applies the `WHERE` to each row until enough rows pass (section 2).
A vector store that cannot filter by these columns would need the oversample-then-filter
workaround, which lost up to 88% of the true top 5 here. We can also join article metadata in the same statement. Each article and its chunks are saved in one
transaction, so a crash or error mid-load never leaves a half-ingested article behind. A `DELETE`
or `UPDATE` on `chunks` changes the vector index in the same transaction, and another session's
search never sees it before the commit, so there is no second system to keep in sync (section 7
measures both, and the one exception: foreign-key cascades).

## Where MariaDB is the worse home

An experiment ([quantrag/native_cost.py](quantrag/native_cost.py), `make native-cost`, 2 runs on
scratch copies of `chunks`) measures what the vector index costs. Both copies keep the `FULLTEXT`
and `word_count` indexes, so the difference is the vector index.

| Cost | Run 1 | Run 2 |
|---|---|---|
| Insert all 5,103 passages, no vector index | 132 ms | 177 ms |
| Insert all 5,103 passages, with the vector index | 558 ms | 568 ms |
| Add the vector index after loading (`ALTER TABLE ... ADD VECTOR INDEX`) | 955 ms | 3,000 ms |
| Size of the HNSW index (hidden tablespace `<table>#i#<n>`) | 13.6 MB | 13.6 MB |
| The raw vectors it indexes (5,103 × 384 × 4 bytes) | 7.8 MB | 7.8 MB |
| What `information_schema.TABLES.INDEX_LENGTH` reports for the table | 80 KB | 80 KB |
| Embed one question in Python (median of 60) | 11.7 ms | 11.7 ms |
| The vector search itself (median of 60) | 0.62 ms | 0.63 ms |

Raw data: [results/native_cost.csv](results/native_cost.csv).

- **Writes are 3 to 4 times slower with the index**, and building it after a bulk load was not faster
  here: the `ALTER TABLE` rebuilds the whole table, and its time varied threefold between two runs.
  A write-heavy workload pays this on every insert.
- **The index is 1.7 times the size of the vectors, and the usual size query hides it.**
  `INDEX_LENGTH` shows 80 KB; the graph is in a separate InnoDB tablespace that only
  `information_schema.INNODB_SYS_TABLESPACES` shows. Capacity planning from `TABLES` would miss it.
- **Results depend on the build** (section 4 of What we found), and adding an ordinary B-tree index
  rebuilt the table and changed them.
- **Foreign-key cascades bypass the vector index**, and nothing reports it: no error, no warning,
  only fewer rows or none ([section 7](#7-deletes-updates-and-other-sessions)). Rebuilding the index
  repairs it. Deleting rows also does not shrink the graph's tablespace.
- **`FULLTEXT` cannot see short acronyms.** Words shorter than `innodb_ft_min_token_size` (3) are not
  indexed: `MATCH ... AGAINST ('IV')` finds 0 passages although the text contains "IV"
  ([sql/examples.sql](sql/examples.sql) step 9, [results/examples.txt](results/examples.txt)). The
  keyword side of hybrid search cannot help two-letter finance acronyms.
- **The database is about 5% of a search.** The model runs outside MariaDB, so a search from typed
  text needs application code; SQL alone can only search with vectors already stored.

Not measured, from building the project:
- There is no built-in hybrid search or score normalisation: we wrote reciprocal rank fusion by hand
  in SQL (tutorial step 8).
- The database port is bound to localhost only, and the application user's host is `%` because
  Docker forwards connections from its bridge network; a shared deployment would need TLS and a
  narrower host.

## Limitations

We only have 60 questions, 12 in each category, so one question changes a category's score by
0.083. Differences of a few points between categories can be chance.

Ernisa Hasanaj went through the article labels in
[data_quant/questions.csv](data_quant/questions.csv) one row at a time and compared each with the
corpus. She did not write the questions. She kept all 60 (`review` is `ok` on every row) and wrote
her reasons in the `note` column. She is on our team, though, so nobody from outside has checked
the labels.

Some questions mention the title of the article they are looking for, and those are easier for
the search.

We measured everything on one corpus, with one embedding model, on one laptop. Our own index uses
`M=6`. We tried `M=16` and `M=32` only on scratch copies of the table.

Recall and the hit rates depend on the index, and each figure comes from a single index build.
Section 4 shows how much they change from one build to the next.

A small cosine distance means a passage is close to the question. It does not mean the passage
answers it.

Passages longer than 512 tokens are cut off by the model, so only their beginning is embedded.

Setup has only been run on Linux, on one machine: once in our working copy and once from a fresh
clone under a new user account ([fresh-clone check](checks/fresh-clone-2026-12-06.md)). The two
databases chose different query plans for the filtered search in tutorial step 4, and we have not
worked out why.

## Team

Each part has one person accountable for it:

- **Rebeka Caka**: the corpus and its chunking, the schema, ingest and search, the filters and
  article links, the experiments and their make targets, the tests and CI.
- **Ernisa Hasanaj**: the SQL tutorial ([sql/examples.sql](sql/examples.sql)), the charts in
  [img/](img/), the review of the 60 question labels and the final read of this README.

## Licence

Code: MIT, see [LICENSE](LICENSE). Article text in `data_quant/` comes from English Wikipedia
and is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
