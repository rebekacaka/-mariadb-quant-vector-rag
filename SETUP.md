# QuantRAG: setup, search flags, reproduction and tests

The short version is in the [README](README.md#setup). This page has the rest.

## Search flags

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

## Requirements and installation

Requirements: Linux or macOS, Docker with Compose (v2, for `up --wait`) and running (on a Mac,
start Docker Desktop first), Python 3.12 with `venv`, and `make`. `make` uses `python3.12` if
there is one, else `python3`, and stops with a message if that is older than 3.12 (override with
`make setup PYTHON=...`).

Where we ran it, on 2026-12-06:
- **Linux**: a fresh clone in a new user account on Ubuntu, with no model cache and no database
  container. Every command ran without an error ([fresh-clone check](checks/fresh-clone-2026-12-06.md)).
- **An Intel Mac** (macOS 14.6), a second machine: `make setup-sql`, the tests and the tutorial
  ran unchanged, with the same plans and rows. `make search-light` needed an older `onnxruntime`,
  which [requirements-onnx.txt](requirements-onnx.txt) now installs on Intel Macs
  ([Mac check](checks/mac-check-2026-12-06.md)).

PyTorch 2.15 has no build for Intel Macs, so there use `make setup-sql` and `make search-light`,
which need no PyTorch. `make setup` does the first by itself on an Intel Mac. On Apple silicon, [requirements.txt](requirements.txt) installs PyTorch's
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
creation of that user and eight experiments connect as `root`, each for one server-wide
statement:

| Experiment | Needs `root` to |
|---|---|
| `builds`, `native-cost` | read the size of the hidden HNSW tablespace (`information_schema.INNODB_SYS_TABLESPACES`, a server-wide view) |
| `scale` | read that size, and `SET GLOBAL mhnsw_max_cache_size` (restored to the default at the end) |
| `scale-ef`, `scale-real`, `restart-effect` | `SET GLOBAL mhnsw_max_cache_size` (restored to the default at the end) |
| `concurrency`, `concurrency-size` | `FLUSH TABLES chunks_build` (needs the `RELOAD` privilege) |

## Reproducing the results

To regenerate the results on your machine (about a minute and a half once the data is loaded):

```bash
make reproduce
```

It reloads the questions and writes `results/repro.csv`, `results/atlas_repro.csv`,
`results/sweep_repro.csv`, `results/filters_repro.csv`, `results/join_path_repro.csv`,
`results/diversity_repro.csv`, `results/traps_repro.csv` and `results/native_cost_repro.csv` next to the committed files, so
you can compare them without overwriting anything. Index-dependent numbers (recall, hit rates, verdicts)
will differ a little from ours, because your index is a different build: expect them inside the
ranges in [Every index build is a different graph](FINDINGS.md#4-every-index-build-is-a-different-graph).

`make reproduce-all` runs the same, plus fourteen more experiments (`headline-builds`, `filter-single`, `builds`, `m-sweep`,
`deletes`, `cascade-distance`, `plan-stats`, `chunk-size`, `scale`, `scale-ef`,
`concurrency`, `concurrency-size`, `mechanisms`, `restart-effect`), also
into `*_repro.csv` files. They
work on scratch copies of the tables, so your data is not changed, but the database server is
restarted several times. On our laptop one whole run took 153 minutes (about two and a half hours).

Each experiment also has its own target; the table of them, with the file each writes, is in
[FINDINGS.md](FINDINGS.md#reproducing-each-result).

After either, `make compare-repro` ([scripts/compare_repro.py](scripts/compare_repro.py)) checks
the rerun's recall and hit rates against the range of the committed runs, widened by 0.05; times are
not compared. Some figures can fall outside without anything being wrong, and in our own full rerun
some did: those measured on a single index build (every build is a different graph) and some of the
102,060-row ones.

`make clean` removes the database **and its stored data**.

## What each experiment target does

`make eval NAME=<run>` ([quantrag/evaluate.py](quantrag/evaluate.py)) measures recall, hit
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
(about a minute and a half); `make reproduce-all` adds fourteen more (`headline-builds`, `filter-single`, `builds`, `m-sweep`,
`deletes`, `cascade-distance`, `plan-stats`, `chunk-size`, `scale`, `scale-ef`,
`concurrency`, `concurrency-size`, `mechanisms`, `restart-effect`; about two and a half hours on our laptop). Neither
runs `onnx-check`, which installs onnxruntime and downloads the model's ONNX export first.

`make cascade-repro` (the plain-SQL reproduction of the cascade damage) and `make scale-real` are
not part of `reproduce-all`. The first rewrites `results/cascade_repro.txt` and takes no run name.
`make scale-real` embeds 15,803 passages and measures for about
25 minutes. It reads the committed text of the 900 extra articles
(`data_quant/scale_pages.jsonl.gz`), so no download is needed.

## Tests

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
order, access type, key or result rows fails the job, except that a distance-ranked search may
miss one neighbour (the index is approximate, and the ARM runner once did). The optimizer's row estimates and `ANALYZE`'s
counts may differ, because they depend on the build. The script, run on the Intel Mac's output,
found only three row estimates changed. On the fresh clone made before ingest ran `ANALYZE TABLE`,
it reports the three plans that read `articles` first.
