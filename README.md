A project for area 4, "Vector search and RAG, natively" for the [MariaDB student database projects, 2026-09](https://mariadb.org/bachelor_hackathon_2026-09/).

# QuantRAG: semantic search for quantitative finance, inside MariaDB

A study companion for quantitative finance. A student types a question in their own words and the
system searches a Wikipedia corpus of finance and economics articles for the closest passages, using
MariaDB's native `VECTOR` type and `VECTOR INDEX`. Finance language is full of near-synonyms and
double meanings (VaR vs expected shortfall, implied vs realised volatility, "swap", "margin"), so
the project sets out to measure where this kind of search gets confused, and which fixes help.

Developed against **MariaDB 11.8.9** (Docker image `mariadb:11.8`), Python 3.12, embedding model
`BAAI/bge-small-en-v1.5` (384 dimensions).

## Headline results (provisional)

Which finance concepts does vector search confuse, and does a fix repair more than it breaks?
On 60 questions, adding keyword search to vector search **fixed 5 questions and broke 3**: no clear
overall gain. Details in [What we found](#what-we-found). The question sources and article labels are
still being checked.

## Ask one question

```bash
python -m quantrag.search "how much do traders expect a stock price to move"
```

```
0.246  Hedge (finance) > Hedging a stock price
0.252  Stock market > Behavior of stock prices
0.254  Margin (finance) > Price of stock for margin calls
0.255  Efficient-market hypothesis > Theoretical background
0.261  Technical analysis > Scientific technical analysis
```

(Distances and headings only; the command also prints each passage.)

I was asking about implied volatility. The search returned passages about general stock price
behavior and hedging instead, probably because the question used everyday words ("traders", "stock
price", "move") rather than options terminology, so the embeddings matched surface words instead.
This is a single query, so it is an example, not a measurement.

## Setup

Requirements: Linux, Docker with Compose, Python 3.12 with `venv`, and `make`. Other platforms are
untested, and a fresh clone has not been tested yet.

```bash
git clone https://github.com/rebekacaka/-mariadb-quant-vector-rag.git quantrag
cd quantrag
make setup
make search Q="what is value at risk"
```

`make setup` creates the virtual environment, creates `.env` from `.env.example` if it is missing,
starts MariaDB, loads the schema, ingests the articles and loads the 60 evaluation questions. The
first run downloads the Python packages and the embedding model. Running it again skips articles
that are already loaded. To choose your own database password, copy `.env.example` to `.env` and
edit it before the first run.

To regenerate the results below on your machine (about half a minute once the data is loaded):

```bash
make reproduce
```

It reloads the questions and writes `results/repro.csv`, `results/atlas_repro.csv` and
`results/sweep_repro.csv` next to the committed files, so you can compare them without overwriting
anything. Each experiment also has its own target:

| Target | Writes | Measures |
|---|---|---|
| `make questions` | `questions` table | loads `data_quant/questions.csv` |
| `make eval NAME=run5` | `results/run5.csv` | recall@10 against an exact scan, hit@1, hit@5, latency |
| `make atlas NAME=run3` | `results/atlas_run3.csv` | found / confused / missed, vector vs hybrid |
| `make sweep NAME=b` | `results/sweep_b.csv` | recall and latency for `mhnsw_ef_search` 10 to 160, 5 runs |

Without `NAME`, `atlas` and `sweep` write `results/atlas.csv` and `results/sweep.csv`. A run name may
contain only letters, digits, `_` and `-`.

`make clean` removes the database **and its stored data**.

## Learn vector search in MariaDB

Run these after [Setup](#setup). They need only the database, no Python. Open the SQL client:

```bash
docker compose exec db sh -c 'mariadb -uroot -p"$MARIADB_ROOT_PASSWORD" --default-character-set=utf8mb4 quantrag'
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

In the `key` column you should see `embedding`, the vector index.

### 4. The join that skips the index

This looks like the natural way to show titles:

```sql
EXPLAIN SELECT a.title, VEC_DISTANCE_COSINE(c.embedding, @q) AS distance
FROM chunks c JOIN articles a ON a.article_id = c.article_id
ORDER BY distance LIMIT 5;
```

In our run `embedding` does not appear in the plan: MariaDB starts from `articles` and sorts the
results afterwards. The query in step 2 avoids this by taking the nearest chunks first.

### 5. Combine meaning with an ordinary filter

Search only the articles in the `risk` theme:

```sql
SELECT a.title, c.section, ROUND(VEC_DISTANCE_COSINE(c.embedding, @q), 3) AS distance
FROM chunks c JOIN articles a ON a.article_id = c.article_id
WHERE a.category = 'risk'
ORDER BY distance LIMIT 5;
```

Put `EXPLAIN` in front of it: in our run this plan does not use the vector index either.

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

## Data model

```mermaid
erDiagram
  articles ||--o{ chunks : "is split into"
  articles ||--o{ article_links : "links from and to"
  articles ||--o{ questions : "is the answer to"
```

Full definition: [sql/01_schema.sql](sql/01_schema.sql). `article_links` is defined but not loaded
yet. `questions` is loaded from a CSV file that will be published once every source is listed.

Splitting articles and chunks into two tables avoids repeating article metadata (title, category,
URL) across 5,103 chunk rows and keeps article-level deduplication (UNIQUE on title) clean. chunks
uses ON DELETE CASCADE because passages have no meaning without their parent article, whereas
questions uses ON DELETE RESTRICT so deleting or re-ingesting an article never accidentally wipes
evaluation ground truth.

## What we found

All numbers are from MariaDB 11.8.9 in Docker on one laptop (Intel i5-1145G7), 5,103 chunks,
vector index `M=6`, `mhnsw_ef_search=20`.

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

### 2. The index compared with an exact search

Top 10 passages for the 60 questions. The exact search uses `IGNORE INDEX (embedding)`. Times are
medians of the database query only, after a warm-up pass, without embedding the question.

| | Run A | Run B |
|---|---|---|
| Recall@10 of the index against the exact result | 0.905 | 0.905 |
| Index search, median | 0.83 ms | 0.64 ms |
| Exact search, median | 7.11 ms | 6.52 ms |
| Correct article in top 1 / top 5 (index) | 0.500 / 0.767 | 0.500 / 0.767 |

The index was about 9 to 10 times faster and returned about 90% of the exact top 10.

### 3. Two query traps

**A plain join skips the vector index** (checked with `EXPLAIN`; query plans only):

| Query shape | Vector index used |
|---|---|
| `chunks` only, `ORDER BY` distance `LIMIT 5` | yes |
| `chunks JOIN articles`, then `ORDER BY ... LIMIT 5` | no |
| nearest chunks in a subquery, then join | yes |

**Converting the query vector inside `ORDER BY` made the exact search about 100 times slower.**
With `VEC_FromText(?)` in the statement, the exact search took a median of 691.6 ms; passing an
already converted binary vector took 6.9 ms, with the same results (10 questions, one pass). We
suspect the text is converted again for every row, but have not proven it. The evaluation therefore
converts each question once.

### 4. Data quality problems in the source text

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
   `make sweep` ([quantrag/sweep.py](quantrag/sweep.py)) measures the `mhnsw_ef_search` trade-off.
   All three read the questions loaded by `make questions`, and `make reproduce` runs them all.

## Why MariaDB

Because the vectors and article data are in one database, we can run vector similarity search and
join article metadata in one SQL statement. Each article and its chunks are saved in one
transaction, so a crash or error mid-load never leaves a half-ingested article behind. Deleting an
article also removes its chunks and vector index entries automatically via `ON DELETE CASCADE`, so
there is no second system to keep in sync.

## Limitations

- 60 questions, 12 per category: one question moves a category score by 0.083.
- Question sources and article labels are not fully checked, and the question file is not yet
  published, so the evaluation cannot yet be reproduced from a clone.
- Some questions contain the title of the correct article, which makes them easier.
- One corpus, one machine, one embedding model, default index settings.
- Cosine distance only says which passages are closest, not whether they answer the question.
- Chunks over 512 tokens are only partly embedded.
- Setup has been run on one Linux machine.

## Team

- Rebeka Caka
- Ernisa Hasanaj

## Licence

Code: MIT, see [LICENSE](LICENSE). Article text in `data_quant/` comes from English Wikipedia
and is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
