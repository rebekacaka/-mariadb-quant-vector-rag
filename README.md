A project for area 4, "Vector search and RAG, natively" for the [MariaDB student database projects, 2026-09](https://mariadb.org/bachelor_hackathon_2026-09/).

# QuantRAG: semantic search for quantitative finance, inside MariaDB

A study companion for quantitative finance. A student types a question in their own words and the
system searches a Wikipedia corpus of finance and economics articles for the closest passages, using
MariaDB's native `VECTOR` type and `VECTOR INDEX`. Finance language is full of near-synonyms and
double meanings (VaR vs expected shortfall, implied vs realised volatility, "swap", "margin"), so
the project sets out to measure where this kind of search gets confused, and which fixes help.

Developed against **MariaDB 11.8.9** (Docker image `mariadb:11.8`), Python 3.12, embedding model
`BAAI/bge-small-en-v1.5` (384 dimensions).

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

Requirements: Linux, Docker with Compose, Python 3.12. Other platforms are untested.

```bash
git clone https://github.com/rebekacaka/-mariadb-quant-vector-rag.git quantrag
cd quantrag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # then choose your own password
docker compose up -d --wait
docker compose exec -T db sh -c 'mariadb -uroot -p"$MARIADB_ROOT_PASSWORD" quantrag' < sql/01_schema.sql
python -m quantrag.ingest         # downloads the model on first run
```

To start again from an empty database, run `docker compose down -v` (this deletes the stored data).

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

Full definition: [sql/01_schema.sql](sql/01_schema.sql). `article_links` and `questions` are
defined but not loaded yet.

Splitting articles and chunks into two tables avoids repeating article metadata (title, category,
URL) across 5,103 chunk rows and keeps article-level deduplication (UNIQUE on title) clean. chunks
uses ON DELETE CASCADE because passages have no meaning without their parent article, whereas
questions uses ON DELETE RESTRICT so deleting or re-ingesting an article never accidentally wipes
hand-written evaluation ground truth.

## What we found so far

### 1. A plain join skips the vector index

Checked with `EXPLAIN` on MariaDB 11.8.9 with 5,103 chunks:

| Query shape | Vector index used |
|---|---|
| `chunks` only, `ORDER BY` distance `LIMIT 5` | yes |
| `chunks JOIN articles`, then `ORDER BY ... LIMIT 5` | no |
| nearest chunks in a subquery, then join | yes |

The search therefore selects the nearest chunks first and joins afterwards. These are query
plans only; the speed difference is not measured yet.

### 2. Data quality problems in the source text

| Problem | Measured |
|---|---|
| Formulas arrive as one symbol per line | 71% of non-empty lines had 3 characters or fewer |
| A 200-word limit does not limit tokens (leftover LaTeX) | 194 of 5,103 chunks exceed the model's 512 tokens |
| A whole paragraph wrapped in heading marks | broke ingest for one article until fixed |

The effect of the first two on search quality is not measured yet.

## Why MariaDB

Because the vectors and article data are in one database, I can run vector similarity search and
join article metadata in one SQL statement. Each article and its chunks are saved in one
transaction, so a crash or error mid-load never leaves a half-ingested article behind. Deleting an
article also removes its chunks and vector index entries automatically via `ON DELETE CASCADE`, so
there is no second system to keep in sync.

## Limitations

- No recall or latency measurements yet.
- Cosine distance only says which passages are closest, not whether they answer the question.
- Chunks over 512 tokens are only partly embedded.
- Setup has been run on one Linux machine.

## Team

Rebeka Caka

## Licence

Code: MIT, see [LICENSE](LICENSE). Article text in `data_quant/` comes from English Wikipedia
and is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
