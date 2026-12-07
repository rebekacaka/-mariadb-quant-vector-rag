# QuantRAG: design detail

Behind the [README](README.md#design-decisions)'s design table.

## Code map

Which code does each step (every module starts with a docstring that explains it in more detail):

| Step | Modules | Make target |
|---|---|---|
| Build the corpus (run once, output committed) | [scripts/build_corpus.py](scripts/build_corpus.py) with [quantrag/fetch.py](quantrag/fetch.py) and [quantrag/corpus.py](quantrag/corpus.py); [scripts/build_links.py](scripts/build_links.py) | none: the outputs are in `data_quant/` |
| Create the tables and the database user | [sql/01_schema.sql](sql/01_schema.sql), [sql/02_word_count_index.sql](sql/02_word_count_index.sql), [quantrag/app_user.py](quantrag/app_user.py), [quantrag/db.py](quantrag/db.py) | `make schema`, `make user` |
| Clean, chunk, embed and load | [quantrag/ingest.py](quantrag/ingest.py) with [quantrag/chunking.py](quantrag/chunking.py) and [quantrag/embedding.py](quantrag/embedding.py), or the committed vectors through [quantrag/vector_file.py](quantrag/vector_file.py); [quantrag/links.py](quantrag/links.py); [quantrag/load_questions.py](quantrag/load_questions.py) with [quantrag/labels.py](quantrag/labels.py) | `make setup`, `make setup-sql`, `make questions` |
| Search | [quantrag/search.py](quantrag/search.py) (command line), [quantrag/search_args.py](quantrag/search_args.py) (flags), [quantrag/queries.py](quantrag/queries.py) (every search statement) | `make search` |
| Measure | [quantrag/evaluate.py](quantrag/evaluate.py) and one module per experiment (listed in [SETUP.md](SETUP.md#what-each-experiment-target-does)), scored by [quantrag/metrics.py](quantrag/metrics.py), named by [quantrag/runs.py](quantrag/runs.py) | one target per experiment |
| Report | [scripts/make_charts.py](scripts/make_charts.py), [scripts/check_numbers.py](scripts/check_numbers.py) | `make charts`, `make check-numbers` |

## Index settings: the sweeps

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

## What the vector index costs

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
