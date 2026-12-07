A project for area 4, "Vector search and RAG, natively" for the [MariaDB student database projects, 2026-09](https://mariadb.org/bachelor_hackathon_2026-09/).

# QuantRAG: semantic search for quantitative finance, inside MariaDB

A study companion for quantitative finance. A student types a question in their own words and the
system searches a Wikipedia corpus of finance and economics articles for the closest passages, using
MariaDB's native `VECTOR` type and `VECTOR INDEX`. Finance language is full of near-synonyms and
double meanings (VaR vs expected shortfall, implied vs realised volatility, "swap", "margin"), so
the project sets out to measure where this kind of search gets confused, and which fixes help.

Developed against **MariaDB 11.8.9** (Docker image `mariadb:11.8.9`), Python 3.12, embedding model
`BAAI/bge-small-en-v1.5` (384 dimensions). MariaDB documents the feature in
[Vectors](https://mariadb.com/docs/server/reference/sql-structure/vectors): the column type and the index in
[CREATE TABLE with Vectors](https://mariadb.com/docs/server/reference/sql-structure/vectors/create-table-with-vectors), the distance and conversion functions
in [Vector Functions](https://mariadb.com/docs/server/reference/sql-structure/vectors/vector-functions), and settings such as `mhnsw_ef_search` in
[Vector System Variables](https://mariadb.com/docs/server/reference/sql-structure/vectors/vector-system-variables).

## Documents

| File | What is in it |
|---|---|
| This README | an example, the headline results, the data model, method and limitations |
| [TUTORIAL.md](TUTORIAL.md) | vector search in MariaDB, step by step in plain SQL |
| [FINDINGS.md](FINDINGS.md) | every finding with its numbers, and the command that reproduces it |
| [DESIGN.md](DESIGN.md) | why the index and search settings are what they are |
| [SETUP.md](SETUP.md) | requirements, platforms, search flags, reruns and tests |

## Ask one question

After `make setup` ([Setup](#setup)):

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

All flags (category, length, links, hybrid, one passage per article, ONNX) are in
[SETUP.md](SETUP.md#search-flags).

## Start here

Three ways in, the lightest first. Requirements are in [Setup](#setup).

| You want to | Run | Then read |
|---|---|---|
| Learn vector search in plain SQL, without Python models | `make setup-sql`, then `make examples` | [TUTORIAL.md](TUTORIAL.md): thirteen worked steps with their output, and a checklist |
| Ask your own questions | `make setup`, then `make search Q="..."`; or, after `make setup-sql`, `make search-light Q="..."` (no PyTorch) | [Ask one question](#ask-one-question), for the flags |
| Check our findings | `make reproduce` on a loaded database | [FINDINGS.md](FINDINGS.md#summary), the summary of all findings, and [Method](#method) |

## Headline results

- **A filter in the same statement lost no recall on our 5,103 passages.** With `WHERE a.category = ?`,
  `c.word_count >= ?` or an `EXISTS` on the link table in the vector query, MariaDB read the HNSW
  index in distance order and dropped rejected rows until `LIMIT` rows passed. For 13
  filters admitting 3% to 93% of the passages, its top 5 matched an exact scan for all 60 questions
  (recall@5 = 1.000). The exact 1.000 comes from the join, which makes MariaDB search the whole
  graph; the same kind of filter on `chunks` alone gave 0.967 to 0.990 at the default setting. The usual
  workaround, "take the N nearest, then filter", lost up to 88% of the true top 5.
  **It does not stay that way on larger tables with the default cache:** at 20,906 real passages
  recall@5 fell to 0.810, and it was 1.000 again with a 1 GiB `mhnsw_max_cache_size`.
  ([filtered search](FINDINGS.md#2-filtered-search-in-one-statement),
  [larger tables](FINDINGS.md#10-twenty-times-more-vectors-the-cache-decides-filtered-recall))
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
- **A long transaction can hide a new row from everyone's index search.** Under REPEATABLE READ,
  InnoDB's default, a session that searched again after another session's commit left the new row
  out of every later index search (found in 0 of 100 trials) until `FLUSH TABLES`. Search under
  READ COMMITTED, or end the transaction between searches.
  ([deletes, updates and other sessions](FINDINGS.md#7-deletes-updates-and-other-sessions))
- Adding keyword search to vector search **fixed 5 or 6 questions and broke 3**: no clear gain.
  All 60 question labels were reviewed by a team member who did not write them, and all were kept.

![Recall@10 rises from 0.86 at ef 10 to 0.99 at ef 160 while the median query time stays between 0.3 and 1.4 ms](img/ef_sweep.png)

![Found, confused and missed questions per category, vector and hybrid; hybrid finds all 12 polysemy questions and one fewer acronym question](img/atlas.png)

## Four rules to take away

What our measurements say for anyone putting vector search into MariaDB 11.8, each with the
statement to use. `@q` is a question's vector; to try the statements, take a stored passage's, as
the [tutorial](TUTORIAL.md) does.

**1. Put the filter in the vector query, and check the plan reads the index.** MariaDB applies
the `WHERE` while it reads the index in distance order, and goes on until `LIMIT` rows pass, so a
filter that rejects most rows makes it read more of the graph. With a join it searches the whole
graph, which costs more as the table grows; without one it was approximate (recall@5 0.967 to
0.990) and faster. The join's exactness was shown at 5,103 passages only: at 102,060 rows (with synthetic copies) it was
not exact even with 1 GiB of cache (rule 3). On our 5,103 passages the top 5 matched an
exact scan; on larger tables it depends on the cache and the table's size (rule 3)
([findings, section 2](FINDINGS.md#2-filtered-search-in-one-statement)). Taking the N nearest
first and filtering afterwards can lose most of them.

```sql
SET @q = (SELECT embedding FROM chunks ORDER BY chunk_id LIMIT 1);  -- or your question's vector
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
SET @article_id = NULL;  -- the article to remove; NULL deletes nothing
START TRANSACTION;
DELETE FROM chunks WHERE article_id = @article_id;
DELETE FROM articles WHERE article_id = @article_id;
COMMIT;
```

## Setup

Requirements: Linux or macOS, Docker with Compose v2 (running), Python 3.12 with `venv`, `make`.

```bash
git clone https://github.com/rebekacaka/-mariadb-quant-vector-rag.git quantrag
cd quantrag
make setup                              # database, schema, 204 articles, embeddings
make search Q="what is value at risk"
make reproduce                          # rerun the short experiments into results/*_repro.csv
make test && make test-db               # unit and integration tests
```

`make setup-sql` instead of `make setup` loads the same data from the committed vectors, without
PyTorch or the model; it is all the tutorial needs. `make clean` removes the database and its data.
Run on Linux and, without PyTorch, on an Intel Mac; Windows is untried. Details, warnings you may
see, the database user and the tests are in [SETUP.md](SETUP.md).

## Learn vector search in MariaDB

[TUTORIAL.md](TUTORIAL.md) teaches MariaDB's vector search in thirteen worked steps of plain SQL and a closing checklist, each with
its real output: from one stored vector through joins, filters and hybrid search to the traps that
lose the index. `make setup-sql`, then `make examples`.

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

Which module does which step: [DESIGN.md](DESIGN.md#code-map).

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

Full definition: [sql/01_schema.sql](sql/01_schema.sql) and [sql/02_word_count_index.sql](sql/02_word_count_index.sql).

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
refuses the other order.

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
| `M` | 6 (the default) in our schema; **16 recommended** for a new deployment | Measure the default before copying a value tuned elsewhere; the [`M` sweep](DESIGN.md#index-settings-the-sweeps) shows `M=16` at recall@10 0.99 with the default `ef_search` | `M=16` makes inserts 2.6 times slower. We kept 6: changing it would rebuild the index every result here was measured on |
| `mhnsw_ef_search` | 20 (the default) everywhere | One setting for every experiment; with `M=16`, 20 is already enough | With `M=6`, 40 would raise recall and narrow the spread between builds for well under 1 ms ([sweeps](DESIGN.md#index-settings-the-sweeps)) |
| Filtered search | Filter in the same statement (`--strategy auto`) | Uses the index without the recall loss of filtering afterwards ([findings, section 2](FINDINGS.md#2-filtered-search-in-one-statement)) | 1.6 to 2.6 ms slower than taking the 100 nearest and then filtering. The exact scan (`--strategy exact`) was faster for selective filters, and is also the safer choice when the index outgrows the cache ([section 10](FINDINGS.md#10-twenty-times-more-vectors-the-cache-decides-filtered-recall)) |

## Method

**The 60 questions** ([data_quant/questions.csv](data_quant/questions.csv)) are the ground truth for
the hit rates and verdicts. The team wrote or chose them. Each names the article that answers it
and, for 52, a rival article that is easy to confuse with it. There are 12 per category:

| Category | The question... |
|---|---|
| `definition` | asks what a concept is or how it works (the control group) |
| `near_synonym` | has a correct and a rival article that are different concepts with overlapping words |
| `polysemy` | uses a word that means something else in another article ("margin", "swap") |
| `acronym` | turns on an acronym or symbol |
| `direction` | asks for a distinction that is directional or negated |

The `wording` column says where a question came from. 32 are `adapted`: paraphrased, or translated,
from a public forum or web page named in `source_url`. 28 are `unrecorded`: written by the team or
taken from a page we did not note down. The labels are the team's judgement; who reviewed them is
in [Limitations](#limitations).

1. Fetch 204 articles through the MediaWiki API ([scripts/build_corpus.py](scripts/build_corpus.py));
   the text is committed, so results do not change when Wikipedia does.
2. Clean formula residue, split by section into chunks of about 200 words, and embed them
   ([quantrag/ingest.py](quantrag/ingest.py)).
3. Questions are embedded with the search instruction suggested for the BGE model.
4. Every query vector is converted to MariaDB's binary format once, before timing. Each timed pass
   follows an untimed warm-up pass; times are medians; every experiment ran at least twice, and a
   prediction was written down before the `ef_search` sweep and the filtered-search experiment.
   The headline evaluation figures also get 95% percentile bootstrap intervals over the questions
   and over the builds ([quantrag/intervals.py](quantrag/intervals.py), 10,000 resamples, fixed
   seed).

One `make` target per experiment: [SETUP.md](SETUP.md#what-each-experiment-target-does).

## Why MariaDB

Because the vectors and article data are in one database, a filtered semantic search is one SQL
statement, and MariaDB's optimizer combines the vector index with the relational filter: it reads
the index in distance order and applies the `WHERE` to each row until enough rows pass ([findings, section 2](FINDINGS.md#2-filtered-search-in-one-statement)).
A vector store that cannot filter by these columns would need the oversample-then-filter
workaround, which lost up to 88% of the true top 5 here. We can also join article metadata in the same statement. Each article and its chunks are saved in one
transaction, so a crash or error mid-load never leaves a half-ingested article behind. A `DELETE`
or `UPDATE` on `chunks` changes the vector index in the same transaction, and another session's
search never sees it before the commit, so there is no second system to keep in sync
([findings, section 7](FINDINGS.md#7-deletes-updates-and-other-sessions) measures both, and the two
exceptions: foreign-key cascades, and a repeatable-read reader that searches again after another
session's commit).

## Where MariaDB is the worse home

- **Writes are about 3 times slower with the vector index** (2.0 to 3.9 times in five runs).
- **The index is 1.7 times the size of the vectors, and `information_schema.TABLES` does not show
  it.**
- **Foreign-key cascades bypass the index** without an error or warning, and a repeatable-read
  reader can hide a new row from it ([findings, section 7](FINDINGS.md#7-deletes-updates-and-other-sessions)).
- **Results depend on the build**, and adding an ordinary index rebuilds the table and changes them.
- **`FULLTEXT` cannot see two-letter acronyms** such as "IV", so hybrid search cannot help them.
- **Hybrid ranking is hand-written** SQL, and embedding a question (12.2 ms against 0.64 ms for the
  search) happens outside the database.

The measurements and the rest: [DESIGN.md](DESIGN.md#what-the-vector-index-costs).

## Limitations

The scale is small: the main results are on 5,103 passages. Growth was tested for search recall
only, to 20,906 rows of real passages and to 102,060 rows with synthetic copies, where the cache
size decided much of the filtered recall. Nothing was tested at big-data scale
([findings, section 10](FINDINGS.md#10-twenty-times-more-vectors-the-cache-decides-filtered-recall)).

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

Recall and the hit rates depend on the index. The figures for hybrid search, filtered search, the
index against the exact scan and one passage per article were first measured on one index build;
repeated on five more builds they held ([results/headline_builds.csv](results/headline_builds.csv)).
[Findings, section 4](FINDINGS.md#4-every-index-build-is-a-different-graph) shows how much they change from one build to the next.

A small cosine distance means a passage is close to the question. It does not mean the passage
answers it.

Passages longer than 512 tokens are cut off by the model, so only their beginning is embedded.

Setup has been run on two machines: on Linux, in our working copy and from a fresh clone under a
new user account ([fresh-clone check](checks/fresh-clone-2026-12-06.md)), and on an Intel Mac
without PyTorch ([Mac check](checks/mac-check-2026-12-06.md)). On 2026-12-07
`make setup` and a search also ran there ([Mac search](checks/mac-search-2026-12-07.md)). Every measurement in this README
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
