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
Ernisa Hasanaj
## Licence

Code: MIT, see [LICENSE](LICENSE). Article text in `data_quant/` comes from English Wikipedia
and is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
