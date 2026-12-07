A project for area 4, "Vector search and RAG, natively" for the [MariaDB student database projects, 2026-09](https://mariadb.org/bachelor_hackathon_2026-09/).

# QuantRAG: semantic search for quantitative finance, inside MariaDB

A study companion for quantitative finance. A student types a question in their own words and the
system searches a Wikipedia corpus of finance and economics articles for the closest passages, using
MariaDB's native `VECTOR` type and `VECTOR INDEX`. Finance language is full of near-synonyms and
double meanings (VaR vs expected shortfall, implied vs realised volatility, "swap", "margin"), so
the project sets out to measure where this kind of search gets confused, and which fixes help.

Developed against **MariaDB 11.8.9** (Docker image `mariadb:11.8`), Python 3.12, embedding model
`BAAI/bge-small-en-v1.5` (384 dimensions). MariaDB documents the feature in
[Vectors](https://mariadb.com/docs/server/reference/sql-structure/vectors): the column type and the index in
[CREATE TABLE with Vectors](https://mariadb.com/docs/server/reference/sql-structure/vectors/create-table-with-vectors), the distance and conversion functions
in [Vector Functions](https://mariadb.com/docs/server/reference/sql-structure/vectors/vector-functions), and settings such as `mhnsw_ef_search` in
[Vector System Variables](https://mariadb.com/docs/server/reference/sql-structure/vectors/vector-system-variables).

## Start here

Three ways in, the lightest first. Requirements are in [Setup](#setup).

| You want to | Run | Then read |
|---|---|---|
| Learn vector search in plain SQL, without Python models | `make setup-sql`, then `make examples` | [TUTORIAL.md](TUTORIAL.md): eleven steps, each one statement and its output |
| Ask your own questions | `make setup`, then `make search Q="..."`; or, after `make setup-sql`, `make search-light Q="..."` (no PyTorch) | [Ask one question](#ask-one-question), for the flags |
| Check our findings | `make reproduce` on a loaded database | [What we found](#what-we-found) and [Method](#method) |

## Contents

- [Headline results](#headline-results)
- [Four rules to take away](#four-rules-to-take-away): the statements, ready to paste
- [Ask one question](#ask-one-question)
- [Setup](#setup)
- [Learn vector search in MariaDB](#learn-vector-search-in-mariadb): eleven steps in [TUTORIAL.md](TUTORIAL.md)
- [How it works](#how-it-works)
- [Data model](#data-model)
- [Design decisions](#design-decisions)
- [What we found](#what-we-found): a summary; the full measurements are in [FINDINGS.md](FINDINGS.md)
- [Method](#method)
- [Why MariaDB](#why-mariadb)
- [Where MariaDB is the worse home](#where-mariadb-is-the-worse-home)
- [Limitations](#limitations)
- [Team](#team)
- [Licence](#licence)

## Headline results

- **A filter in the same statement lost no recall in our runs.** With `WHERE a.category = ?`,
  `c.word_count >= ?` or an `EXISTS` on the link table in the vector query, MariaDB read the HNSW
  index in distance order and dropped rejected rows until `LIMIT` rows passed. For 13
  filters admitting 3% to 93% of the passages, its top 5 matched an exact scan for all 60 questions
  (recall@5 = 1.000). The usual
  workaround, "take the N nearest, then filter", lost up to 88% of the true top 5.
  ([filtered search](FINDINGS.md#2-filtered-search-in-one-statement))
- **A recall figure describes one index build.** Twenty fresh builds of the same 5,103 vectors gave
  recall@10 from 0.870 to 0.955 at the default `mhnsw_ef_search` of 20. ([index builds](FINDINGS.md#4-every-index-build-is-a-different-graph))
- **Five natural ways of writing the search silently switch the vector index off**, among them
  `ROUND()` in `ORDER BY`, a Euclidean distance on a cosine index and a missing `LIMIT`.
  ([query traps](FINDINGS.md#5-query-traps))
- **A delete through a foreign-key cascade quietly damages the vector index.** With a tenth of the
  articles deleted by `ON DELETE CASCADE`, recall@10 fell from 0.920 to 0.752 and 4 to 5 of the 60
  questions got no row at all from the index, while the same delete made directly on the passages,
  updates and re-inserts left it intact. Our schema therefore refuses that cascade.
  ([deletes, updates and other sessions](FINDINGS.md#7-deletes-updates-and-other-sessions))
- Adding keyword search to vector search **fixed 5 questions and broke 3**: no clear overall gain.
  All 60 question labels were reviewed by a team member who did not write them, and all were kept.

## Four rules to take away

What our measurements say for anyone putting vector search into MariaDB 11.8, each with the
statement to use. `@q` is the question's vector, as in the [tutorial](TUTORIAL.md).

**1. Put the filter in the vector query, and check the plan reads the index.** MariaDB applies
the `WHERE` while it reads the index in distance order, so the top 5 stays exact
([findings, section 2](FINDINGS.md#2-filtered-search-in-one-statement)). Taking the N nearest
first and filtering afterwards can lose most of them.

```sql
SELECT a.title, VEC_DISTANCE_COSINE(c.embedding, @q) AS distance
FROM chunks c JOIN articles a ON a.article_id = c.article_id
WHERE a.category = 'risk'
ORDER BY distance
LIMIT 5;
```

`EXPLAIN` on it must show `key = embedding` on `c`. No `LIMIT`, a function such as `ROUND()` around
the distance in `ORDER BY`, or a distance other than the index's switch the index off without an
error ([query traps](FINDINGS.md#5-query-traps)).

**2. Run `ANALYZE TABLE` after a load.** Loaded one transaction at a time, the statistics can still
describe a nearly empty table, and the join above then reads `articles` first and skips the index
([findings, section 5](FINDINGS.md#5-query-traps)).

```sql
ANALYZE TABLE articles, chunks;
```

**3. Keep `mhnsw_max_cache_size` above the size of the index.** Filtered recall fell once the index
outgrew the default 16 MiB, and was far higher with 1 GiB
([findings, section 10](FINDINGS.md#10-twenty-times-more-vectors-the-cache-decides-filtered-recall)).
The index lives in a hidden tablespace that `information_schema.TABLES` does not count; as
`root`:

```sql
SELECT ROUND(SUM(FILE_SIZE) / 1e6, 1) AS index_mb
FROM information_schema.INNODB_SYS_TABLESPACES
WHERE NAME LIKE CONCAT(DATABASE(), '/chunks#i#%');   -- 13.6 for our 5,103 passages
SET GLOBAL mhnsw_max_cache_size = 1024 * 1024 * 1024; -- 1 GiB, a ceiling: filled as searches need it
```

**4. Do not delete vector rows through `ON DELETE CASCADE`.** A cascade removes the rows but not
their entries in the vector index (MDEV-41227), and searches then return fewer rows than asked
for ([findings, section 7](FINDINGS.md#7-deletes-updates-and-other-sessions)). Our schema declares
the passages' foreign key `ON DELETE RESTRICT`, so an article is deleted with its passages first:

```sql
START TRANSACTION;
DELETE FROM chunks WHERE article_id = @article_id;
DELETE FROM articles WHERE article_id = @article_id;
COMMIT;
```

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
[Every index build is a different graph](FINDINGS.md#4-every-index-build-is-a-different-graph).)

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
| `--strategy auto\|index\|exact\|oversample` | how a filter is applied ([filtered search](FINDINGS.md#2-filtered-search-in-one-statement)); `auto` = `index` |
| `--mode hybrid` | vector and `FULLTEXT` rankings fused in one statement (no filters) |
| `--mode diverse` | one passage per article, the best of the 50 nearest (no filters, `--k` up to 50) |
| `--explain` | print the query plan and whether the vector index was used |
| `--embedder auto\|sentence-transformers\|onnx` | how the question is embedded; `onnx` needs no PyTorch (`make search-light`); `auto` uses sentence-transformers when it is installed |

Every statement lives in [quantrag/queries.py](quantrag/queries.py), written so it can be pasted
into the SQL client; values are always bound parameters.

## Setup

Requirements: Linux or macOS, Docker with Compose (v2, for `up --wait`) and running (on a Mac,
start Docker Desktop first), Python 3.12 with `venv`, and `make`. If `python3` is an older
version, `make` stops and says so; point it at 3.12 with, for example,
`make setup PYTHON=python3.12`.

Where we ran it, on 2026-12-06:
- **Linux**: a fresh clone in a new user account on Ubuntu, with no model cache and no database
  container. Every command ran without an error ([fresh-clone check](checks/fresh-clone-2026-12-06.md)).
- **An Intel Mac** (macOS 14.6), a second machine: `make setup-sql`, the tests and the tutorial
  ran unchanged, with the same plans and rows. `make search-light` needed an older `onnxruntime`,
  which [requirements-onnx.txt](requirements-onnx.txt) now installs on Intel Macs
  ([Mac check](checks/mac-check-2026-12-06.md)).

PyTorch 2.15 has no build for Intel Macs, so there use `make setup-sql` and `make search-light`,
which need no PyTorch. On Apple silicon, [requirements.txt](requirements.txt) installs PyTorch's
plain build (its CPU-only `+cpu` build exists only for Linux and Windows); we have not tried
`make setup` there. Windows is untried: inside WSL 2 it may work unchanged, but outside WSL `make`
and the `.venv/bin/python` paths will not.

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

**Two virtual environments, and why.** `.venv` holds PyTorch and sentence-transformers, which
embed text with the model: `make setup`, `make search` and the evaluation experiments use it.
`.venv-sql` holds only PyMySQL and the test tools, plus onnxruntime once you run
`make search-light`: the tests, the SQL tutorial and the light search use it. They are separate so
that a reader who only wants the database never downloads PyTorch. You never activate either one:
each `make` target calls the right Python.

The first run prints two warnings that are not errors:
- Hugging Face says the requests are unauthenticated: the model is public and needs no token.
- `transformers` says a sequence is longer than the model's maximum of 512 tokens: some passages
  are, and only their first 512 tokens are embedded ([data quality](FINDINGS.md#8-data-quality-problems-in-the-source-text)).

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
experiments' scratch tables there, but holds no server-wide privilege. Only the schema load, the
creation of that user and seven experiments connect as `root`, each for one server-wide
statement:

| Experiment | Needs `root` to |
|---|---|
| `builds`, `native-cost` | read the size of the hidden HNSW tablespace (`information_schema.INNODB_SYS_TABLESPACES`, a server-wide view) |
| `scale` | read that size, and `SET GLOBAL mhnsw_max_cache_size` (restored to the default at the end) |
| `scale-ef`, `restart-effect` | `SET GLOBAL mhnsw_max_cache_size` (restored to the default at the end) |
| `concurrency`, `concurrency-size` | `FLUSH TABLES chunks_build` (needs the `RELOAD` privilege) |

To regenerate the results below on your machine (about a minute and a half once the data is loaded):

```bash
make reproduce
```

It reloads the questions and writes `results/repro.csv`, `results/atlas_repro.csv`,
`results/sweep_repro.csv`, `results/filters_repro.csv`, `results/join_path_repro.csv`,
`results/diversity_repro.csv`, `results/traps_repro.csv` and `results/native_cost_repro.csv` next to the committed files, so
you can compare them without overwriting anything. Index-dependent numbers (recall, hit rates, verdicts)
will differ a little from ours, because your index is a different build: expect them inside the
ranges in [Every index build is a different graph](FINDINGS.md#4-every-index-build-is-a-different-graph).

`make reproduce-all` runs the same, plus the twelve longer experiments (`builds`, `m-sweep`,
`deletes`, `cascade-distance`, `plan-stats`, `chunk-size`, `scale`, `scale-ef`,
`concurrency`, `concurrency-size`, `mechanisms`, `restart-effect`), also
into `*_repro.csv` files. They
work on scratch copies of the tables, so your data is not changed, but the database server is
restarted several times. On our laptop the whole run took 17 minutes, before `cascade-distance`
and `plan-stats` were added (about 4 minutes each), `chunk-size` (about 30 minutes, most of it
embedding the passages four times) and `scale` (about 50 minutes).

Each experiment also has its own target; the table of them, with the file each writes, is in
[FINDINGS.md](FINDINGS.md#reproducing-each-result).

`make clean` removes the database **and its stored data**.

### Tests

```bash
make test       # unit tests: chunking, metrics, CLI flags, SQL parameter order; no database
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
A third job follows this README on an x86 and an ARM runner: `make setup-sql` from scratch, then
`make examples`. [scripts/compare_examples.py](scripts/compare_examples.py) then compares the output
with the committed [results/examples.txt](results/examples.txt). Any change in a plan's table
order, access type, key or result rows fails the job. The optimizer's row estimates and `ANALYZE`'s
counts may differ, because they depend on the build. The script, run on the Intel Mac's output,
found only three row estimates changed. On the fresh clone made before ingest ran `ANALYZE TABLE`,
it reports the three plans that read `articles` first.

## Learn vector search in MariaDB

[TUTORIAL.md](TUTORIAL.md) teaches MariaDB's vector search in eleven steps of plain SQL, each with
the output it gives on our database. It needs only the loaded database (`make setup-sql` is
enough), no Python and no embedding model: every search starts from a passage vector already
stored in the table. `make examples` runs all eleven steps from [sql/examples.sql](sql/examples.sql)
and saves the output to [results/examples.txt](results/examples.txt).

1. [Look at a stored vector](TUTORIAL.md#1-look-at-a-stored-vector)
2. [Find the nearest passages](TUTORIAL.md#2-find-the-nearest-passages)
3. [Check that the index is used](TUTORIAL.md#3-check-that-the-index-is-used)
4. [A join can keep the index; rounding the sort key does not](TUTORIAL.md#4-a-join-can-keep-the-index-rounding-the-sort-key-does-not)
5. [Combine meaning with an ordinary filter](TUTORIAL.md#5-combine-meaning-with-an-ordinary-filter)
6. [Filter after the search, and lose everything](TUTORIAL.md#6-filter-after-the-search-and-lose-everything)
7. [Two indexes, one choice](TUTORIAL.md#7-two-indexes-one-choice)
8. [Meaning and keywords in one statement](TUTORIAL.md#8-meaning-and-keywords-in-one-statement)
9. [A limit of the keyword side](TUTORIAL.md#9-a-limit-of-the-keyword-side)
10. [One passage per article](TUTORIAL.md#10-one-passage-per-article)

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
since passages have no meaning without their article, and now uses `RESTRICT`: after a cascade the
vector index keeps entries for rows that no longer exist and returns too few rows near them, or
none, a known MariaDB bug ([MDEV-41227](https://jira.mariadb.org/browse/MDEV-41227))
([findings, section 7](FINDINGS.md#7-deletes-updates-and-other-sessions)). To delete an article, delete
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
| Chunk size | At most about 200 words: whole paragraphs, never across a section | Fits the model's 512-token window with the `Title > Section` prefix; keeps the author's own units | Answers that span two chunks are split; 22.5% of chunks are under 80 words ([results/filters.csv](results/filters.csv)). 100 and 400 words, and 50 words of overlap, found the correct article for one or two fewer of the 60 questions; no difference was significant ([findings, section 9](FINDINGS.md#9-passage-length-and-overlap-no-clear-difference)) |
| Overlap | None | Chunks end at paragraph boundaries, so there is no arbitrary cut to bridge; overlap would fill the top 5 with near-duplicates | A sentence loses the previous paragraph's context. Not measured |
| Title prefix | `Title > Section` before every chunk | Ties short passages ("Definition") to their topic | The prefix words count toward the 200 |
| Embedding model | `BAAI/bge-small-en-v1.5`, 384 dimensions, normalised, with its query instruction | Runs on a laptop CPU with no API key; small vectors keep the index small | A lower quality ceiling than larger models, none compared. 12.2 ms to embed a question ([results/native_cost.csv](results/native_cost.csv)) |
| Distance | Cosine (`DISTANCE=COSINE`) | The model is trained for cosine; the index must use the queries' function | None found |
| `M` | 6 (the default) in our schema; **16 recommended** for a new deployment | Measure the default before copying a value tuned elsewhere; the `M` sweep below shows `M=16` at recall@10 0.99 with the default `ef_search` | `M=16` makes inserts 2.6 times slower. We kept 6: changing it would rebuild the index every result here was measured on |
| `mhnsw_ef_search` | 20 (the default) everywhere | One setting for every experiment; with `M=16`, 20 is already enough | With `M=6`, 40 would raise recall and narrow the spread between builds for well under 1 ms (table below) |
| Filtered search | Filter in the same statement (`--strategy auto`) | Best of the three strategies measured ([findings, section 2](FINDINGS.md#2-filtered-search-in-one-statement)) | 1.6 to 2.6 ms slower than taking the 100 nearest and then filtering, which loses neighbours |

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
[Every index build is a different graph](FINDINGS.md#4-every-index-build-is-a-different-graph) was first seen.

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

The short version. Every table, chart, caveat and the conditions of each measurement are in
[FINDINGS.md](FINDINGS.md), one section per finding; each names its `make` target and results file.

1. **Hybrid search is no clear gain.** Adding `FULLTEXT` keyword search to vector search fixed 5
   questions and broke 3 (sign test p of about 0.73).
   [More](FINDINGS.md#1-which-questions-get-confused-and-does-hybrid-search-help)
2. **Put the filter in the vector query.** MariaDB reads the index in distance order and applies
   the `WHERE` as it goes: recall@5 = 1.000 for 13 filters admitting 3% to 93% of the passages.
   Taking the N nearest first and filtering afterwards lost up to 88% of the true top 5. For a
   selective length filter, a B-tree plan was faster than the vector index. This holds while the
   index fits `mhnsw_max_cache_size` (see item 10).
   [More](FINDINGS.md#2-filtered-search-in-one-statement)
3. **The index was 8 to 10 times faster than an exact scan, at recall@10 0.905** (medians of 0.83
   and 0.64 ms against 7.11 and 6.52 ms in two runs on our laptop). [More](FINDINGS.md#3-the-index-compared-with-an-exact-search)
4. **A recall figure describes one index build.** Twenty builds of the same vectors gave recall@10
   from 0.870 to 0.955, and the same build answers differently right after a restart.
   [More](FINDINGS.md#4-every-index-build-is-a-different-graph)
5. **Several natural ways of writing the search silently lose the index**, a join sorted by
   distance takes a slower, exact path, and straight after a load the optimizer skips the index
   until the statistics are refreshed. [More](FINDINGS.md#5-query-traps)
6. **One passage per article** found the correct article for 2 more of 60 questions; not
   significant. [More](FINDINGS.md#6-one-passage-per-article-finds-two-more-answers-not-significantly)
7. **A foreign-key cascade damages the vector index; a direct delete does not.** This held for a
   cosine and a euclidean index, at `M=6` and `M=16`, on a 46-row table, and in a one-file SQL
   reproduction with random vectors ([sql/cascade_repro.sql](sql/cascade_repro.sql)). Ordinary deletes and
   updates change the index in the same transaction. A REPEATABLE READ session that searches
   again after another session's commit can leave the new row out of every later index search until
   `FLUSH TABLES` (0 of 100 trials found it).
   [More](FINDINGS.md#7-deletes-updates-and-other-sessions)
8. **The source text has formula residue**, and 194 of 5,103 passages exceed the model's 512
   tokens. [More](FINDINGS.md#8-data-quality-problems-in-the-source-text)
9. **Passage length and overlap made no clear difference.** Passages of 100 or 400 words, or
   200 with 50 words of overlap, found the correct article for one or two fewer questions than
   ours, none significantly. [More](FINDINGS.md#9-passage-length-and-overlap-no-clear-difference)
10. **With twenty times more vectors, the cache decides filtered recall.** Grown with synthetic
    copies to 102,060 rows, the filtered search fell to recall@5 0.320 to 0.627 under the default
    16 MiB `mhnsw_max_cache_size`, and stayed at 0.887 to 0.973 with 1 GiB. Up to 25,515 rows, 1 GiB
    kept it at 0.987 to 1.000. Without a filter, the default
    `mhnsw_ef_search` of 20 found only 0.203 to 0.223 of the true top 10 at 102,060 rows, and 640
    found 0.797 to 0.813. [More](FINDINGS.md#10-twenty-times-more-vectors-the-cache-decides-filtered-recall)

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
   ([quantrag/deletes.py](quantrag/deletes.py)), `make cascade-distance`
   ([quantrag/cascade_distance.py](quantrag/cascade_distance.py)) and `make concurrency`
   ([quantrag/concurrency.py](quantrag/concurrency.py)) change the passages of scratch builds;
   `make plan-stats` ([quantrag/plan_stats.py](quantrag/plan_stats.py)) records plans straight
   after a load; `make chunk-size` ([quantrag/chunk_size.py](quantrag/chunk_size.py)) re-chunks
   and re-embeds the corpus into a scratch table;
   `make mechanisms` ([quantrag/mechanisms.py](quantrag/mechanisms.py)) tests two explanations with
   `ANALYZE` and `BENCHMARK`; `make restart-effect`
   ([quantrag/restart_effect.py](quantrag/restart_effect.py)) restarts the server between passes;
   `make onnx-check` ([quantrag/onnx_check.py](quantrag/onnx_check.py)) compares the two embedders.
   All read the questions loaded by `make questions`. `make reproduce` reruns the eight short ones
   (about a minute and a half); `make reproduce-all` adds the twelve long ones (`builds`, `m-sweep`,
   `deletes`, `cascade-distance`, `plan-stats`, `chunk-size`, `scale`, `scale-ef`,
   `concurrency`, `concurrency-size`, `mechanisms`, `restart-effect`; 17 minutes on our laptop before `cascade-distance`,
   `plan-stats`, `chunk-size` and `scale` were added, which take about 4, 4, 30 and 50 minutes). Neither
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
the index in distance order and applies the `WHERE` to each row until enough rows pass ([findings, section 2](FINDINGS.md#2-filtered-search-in-one-statement)).
A vector store that cannot filter by these columns would need the oversample-then-filter
workaround, which lost up to 88% of the true top 5 here. We can also join article metadata in the same statement. Each article and its chunks are saved in one
transaction, so a crash or error mid-load never leaves a half-ingested article behind. A `DELETE`
or `UPDATE` on `chunks` changes the vector index in the same transaction, and another session's
search never sees it before the commit, so there is no second system to keep in sync
([findings, section 7](FINDINGS.md#7-deletes-updates-and-other-sessions) measures both, and the one
exception: foreign-key cascades).

## Where MariaDB is the worse home

An experiment ([quantrag/native_cost.py](quantrag/native_cost.py), `make native-cost`, 5 runs on
scratch copies of `chunks`) measures what the vector index costs. Both copies keep the `FULLTEXT`
and `word_count` indexes, so the difference is the vector index.

| Cost | Median of 5 runs | Lowest to highest |
|---|---|---|
| Insert all 5,103 passages, no vector index | 193 ms | 136 to 309 ms |
| Insert all 5,103 passages, with the vector index | 566 ms | 529 to 606 ms |
| Add the vector index after loading (`ALTER TABLE ... ADD VECTOR INDEX`) | 983 ms | 945 to 1,964 ms |
| Size of the HNSW index (hidden tablespace `<table>#i#<n>`) | 13.6 MB | the same in every run |
| The raw vectors it indexes (5,103 × 384 × 4 bytes) | 7.8 MB | the same in every run |
| What `information_schema.TABLES.INDEX_LENGTH` reports for the table | 80 KB | 64 to 80 KB |
| Embed one question in Python (median of 60) | 12.2 ms | 11.8 to 15.2 ms |
| The vector search itself (median of 60) | 0.64 ms | 0.63 to 0.66 ms |

Raw data: [results/native_cost.csv](results/native_cost.csv).

- **Writes are about 3 times slower with the index** (2.0 to 3.9 times in the five runs), and
  building it after a bulk load was not faster here: loading without the index and then adding it
  took 1.1 to 2.1 s in total, against 0.53 to 0.61 s for loading with it, because the `ALTER TABLE`
  rebuilds the whole table. A write-heavy workload pays the index on every insert.
- **The index is 1.7 times the size of the vectors, and the usual size query hides it.**
  `INDEX_LENGTH` shows 64 to 80 KB; the graph is in a separate InnoDB tablespace that only
  `information_schema.INNODB_SYS_TABLESPACES` shows. Capacity planning from `TABLES` would miss it.
- **Results depend on the build** ([findings, section 4](FINDINGS.md#4-every-index-build-is-a-different-graph)), and adding an ordinary B-tree index
  rebuilt the table and changed them.
- **Foreign-key cascades bypass the vector index**, and nothing reports it: no error, no warning,
  only fewer rows or none ([section 7](FINDINGS.md#7-deletes-updates-and-other-sessions)). On our corpus this
  happens with a euclidean index too, not only with cosine as the bug report
  ([MDEV-41227](https://jira.mariadb.org/browse/MDEV-41227)) says. Rebuilding the index repairs it. Deleting rows also does not shrink the graph's tablespace.
- **`FULLTEXT` cannot see short acronyms.** Words shorter than `innodb_ft_min_token_size` (3) are not
  indexed: `MATCH ... AGAINST ('IV')` finds 0 passages although the text contains "IV"
  ([tutorial step 9](TUTORIAL.md#9-a-limit-of-the-keyword-side), [results/examples.txt](results/examples.txt)). The
  keyword side of hybrid search cannot help two-letter finance acronyms.
- **The database is about 5% of a search.** The model runs outside MariaDB, so a search from typed
  text needs application code; SQL alone can only search with vectors already stored.

Not measured, from building the project:
- There is no built-in hybrid search or score normalisation: we wrote reciprocal rank fusion by hand
  in SQL ([tutorial step 8](TUTORIAL.md#8-meaning-and-keywords-in-one-statement)).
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
[Findings, section 4](FINDINGS.md#4-every-index-build-is-a-different-graph) shows how much they change from one build to the next.

A small cosine distance means a passage is close to the question. It does not mean the passage
answers it.

Passages longer than 512 tokens are cut off by the model, so only their beginning is embedded.

Setup has been run on two machines: on Linux, in our working copy and from a fresh clone under a
new user account ([fresh-clone check](checks/fresh-clone-2026-12-06.md)), and on an Intel Mac
without PyTorch ([Mac check](checks/mac-check-2026-12-06.md)). Every measurement in this README
comes from the Linux laptop. The full `make setup` with the model has not run on a second machine,
and Windows is untried. The Linux
fresh clone got other plans for [tutorial steps 4 and 5](TUTORIAL.md#4-a-join-can-keep-the-index-rounding-the-sort-key-does-not)
than our database, because its table statistics were still those of an almost empty table; setup now
refreshes them ([query traps](FINDINGS.md#5-query-traps)).

## Team

Each part has one person accountable for it:

- **Rebeka Caka**: the corpus and its chunking, the schema, ingest and search, the filters and
  article links, the experiments and their make targets, the tests and CI.
- **Ernisa Hasanaj**: the SQL tutorial ([sql/examples.sql](sql/examples.sql)), the charts in
  [img/](img/), the review of the 60 question labels and the final read of this README.

## Licence

Code: MIT, see [LICENSE](LICENSE). Article text in `data_quant/` comes from English Wikipedia
and is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
