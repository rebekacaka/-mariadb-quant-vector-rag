# QuantRAG: what we found

The measurements behind the [README](README.md)'s headline results: every table, chart and caveat.
Each section names the `make` target that reproduces it and the results file it wrote.

## Contents

- [Summary](#summary)
- [The headline figures on five more builds](#the-headline-figures-on-five-more-builds)
- [1. Which questions get confused, and does hybrid search help?](#1-which-questions-get-confused-and-does-hybrid-search-help)
- [2. Filtered search in one statement](#2-filtered-search-in-one-statement)
- [3. The index compared with an exact search](#3-the-index-compared-with-an-exact-search)
- [4. Every index build is a different graph](#4-every-index-build-is-a-different-graph)
- [5. Query traps](#5-query-traps)
- [6. One passage per article finds two more answers, not significantly](#6-one-passage-per-article-finds-two-more-answers-not-significantly)
- [7. Deletes, updates and other sessions](#7-deletes-updates-and-other-sessions)
- [8. Data quality problems in the source text](#8-data-quality-problems-in-the-source-text)
- [9. Passage length and overlap: no clear difference](#9-passage-length-and-overlap-no-clear-difference)
- [10. Twenty times more vectors: the cache decides filtered recall](#10-twenty-times-more-vectors-the-cache-decides-filtered-recall)
- [Reproducing each result](#reproducing-each-result)

## Summary

1. **Hybrid search is no clear gain.** Adding `FULLTEXT` keyword search to vector search fixed 5
   questions and broke 3 (sign test p of about 0.73).
   [More](#1-which-questions-get-confused-and-does-hybrid-search-help)
2. **Put the filter in the vector query.** MariaDB reads the index in distance order and applies
   the `WHERE` as it goes: recall@5 = 1.000 for 13 filters admitting 3% to 93% of the passages.
   Taking the N nearest first and filtering afterwards lost up to 88% of the true top 5. For a
   selective length filter, a B-tree plan was faster than the vector index. These are results at
   5,103 passages; item 10 shows how recall changes on larger tables.
   [More](#2-filtered-search-in-one-statement)
3. **The index was 8.6 to 10 times faster than an exact scan, at recall@10 0.905** (medians of 0.83
   and 0.64 ms against 7.11 and 6.52 ms in two runs on our laptop). [More](#3-the-index-compared-with-an-exact-search)
4. **A recall figure describes one index build.** Twenty builds of the same vectors gave recall@10
   from 0.870 to 0.955, and the same build answers differently right after a restart.
   [More](#4-every-index-build-is-a-different-graph)
5. **Several natural ways of writing the search silently lose the index**, a join sorted by
   distance takes a slower, exact path, and straight after a load the optimizer skips the index
   until the statistics are refreshed. [More](#5-query-traps)
6. **One passage per article** found the correct article for 2 more of 60 questions; not
   significant. [More](#6-one-passage-per-article-finds-two-more-answers-not-significantly)
7. **A foreign-key cascade damages the vector index; a direct delete does not.** This held for a
   cosine and a euclidean index, at `M=6` and `M=16`, on a 46-row table, and in a one-file SQL
   reproduction with random vectors ([sql/cascade_repro.sql](sql/cascade_repro.sql)). Ordinary deletes and
   updates change the index in the same transaction. A REPEATABLE READ session that searches
   again after another session's commit can leave the new row out of every later index search until
   `FLUSH TABLES` (0 of 100 trials found it).
   [More](#7-deletes-updates-and-other-sessions)
8. **The source text has formula residue**, and 194 of 5,103 passages exceed the model's 512
   tokens. [More](#8-data-quality-problems-in-the-source-text)
9. **Passage length and overlap made no clear difference.** Passages of 100 or 400 words, or
   200 with 50 words of overlap, found the correct article for one or two fewer questions than
   ours, none significantly. [More](#9-passage-length-and-overlap-no-clear-difference)
10. **With twenty times more vectors, the cache decides filtered recall.** Grown with synthetic
    copies to 102,060 rows, the filtered search fell to recall@5 0.320 to 0.627 under the default
    16 MiB `mhnsw_max_cache_size`, and stayed at 0.887 to 0.973 with 1 GiB. Up to 25,515 rows, 1 GiB
    kept it at 0.987 to 1.000. Without a filter, the default
    `mhnsw_ef_search` of 20 found only 0.203 to 0.223 of the true top 10 at 102,060 rows, and 640
    found 0.797 to 0.813. A second run with 15,803 real extra passages (20,906 rows) confirmed the
    cache result: 1.000 with 1 GiB, 0.810 to 0.950 with 16 MiB.
    [More](#10-twenty-times-more-vectors-the-cache-decides-filtered-recall)

## Conditions

All numbers are from MariaDB 11.8.9 in Docker on one laptop (Intel i5-1145G7), 5,103 chunks,
vector index `M=6`, `mhnsw_ef_search=20` unless stated. Sections 1 and 3 were measured on the
index built at ingest. Adding the `word_count` index later rebuilt the table and its vector index;
sections 2 and 5 were measured after that, and section 4 on 20 fresh builds. Section 4 explains why
this matters.

## The headline figures on five more builds

Sections 1, 2, 3 and 6 were measured on one index build each. We rebuilt the tables five times in a
scratch database and ran the same modules on each build
([scripts/headline_builds.py](scripts/headline_builds.py), `make headline-builds`,
[results/headline_builds.csv](results/headline_builds.csv)):

| Measure | Over the five builds |
|---|---|
| recall@10 through the index | 0.912 to 0.953 |
| median time, index / exact scan | 0.37 to 0.54 ms / 4.18 to 4.96 ms |
| questions hybrid search fixed / broke | 6 / 3 on every build |
| worst recall@5 of the filtered search over the 13 filters | 0.997 to 1.000 |
| worst recall@5 when filtering afterwards | 0.120 to 0.123 |
| correct article found, plain / one passage per article | 38 to 39 / 40 |

The conclusions hold on every build.

## 1. Which questions get confused, and does hybrid search help?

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

## 2. Filtered search in one statement

The experiment ([quantrag/filters.py](quantrag/filters.py), `make filters`). A filtered search asks
for the 5 nearest passages among those that pass an ordinary condition. Three single statements
([quantrag/queries.py](quantrag/queries.py)) answer it:

- **exact**: the filter in the `WHERE`, vector index switched off with `IGNORE INDEX (embedding)`.
  Exact by construction, so it is the ground truth here.
- **index**: the same statement with the optimizer free to choose. The plan reads `chunks`
  through the vector index (`key = embedding`) and applies the filter to each row it reads. Straight
  after a load, before the table statistics are refreshed, it reads `articles` first instead
  ([query traps](#5-query-traps)).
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
  rows. `ANALYZE` shows why ([tutorial step 5](TUTORIAL.md#5-combine-meaning-with-an-ordinary-filter)): the index is read in distance order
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

So the CLI default (`--strategy auto`) is **index**. That holds while the index fits the cache: at
20,906 real passages with the default 16 MiB, the exact scan was both exact and faster for the
selective `linked from` filter (about 10 ms against 15 to 21 ms at recall 0.810,
[section 10](#10-twenty-times-more-vectors-the-cache-decides-filtered-recall)); pass
`--strategy exact` there, or raise the cache. Limits: one index build, one corpus of 5,103
passages, 13 filters of three kinds; recall is against the exact top 5 of the same filter. The
links include those in Wikipedia's navigation boxes, not only in the prose, and were fetched on
2026-12-03, later than the article text.

### Does the join do the work? The same filter without one

Every statement above joins `articles`, and a join makes MariaDB search the whole graph (section 5).
So we also filtered on `chunks` alone (`word_count >= 50, 100, 150, 200`, admitting 89% to 12%),
with and without the join, at `mhnsw_ef_search` 10 to 100
([quantrag/filter_single.py](quantrag/filter_single.py), `make filter-single`, 2 runs,
[results/filter_single.csv](results/filter_single.csv)).

| Shape | recall@5 at ef 20 | recall@5, ef 10 to 100 | Median time |
|---|---|---|---|
| `chunks` alone | 0.967 to 0.990 | 0.933 to 1.000 | 0.2 to 1.9 ms |
| joined to `articles` | 1.000 | 1.000 | 3.0 to 3.6 ms |

Without the join the filtered search still read the vector index and never returned fewer than 5
rows. It is approximate like any index search, and much faster; the exact 1.000 comes from the
join. Measured at 5,103 passages only, with the index in cache.

## 3. The index compared with an exact search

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

The index was 8.6 to 10 times faster and returned about 90% of the exact top 10 **on this
build**. Over 20 other builds, the same measurement ranged from 0.870 to 0.955 (next section).
Each column is one `make eval NAME=...` run, one row per question.

Two earlier runs, [results/run1.csv](results/run1.csv) and [results/run2.csv](results/run2.csv),
gave the same recall and hit rates, but their exact search took a median of 689 and 701 ms. Back
then the evaluation passed the question vector as text, inside `VEC_FromText(%s)` in the statement,
which makes the exact scan about 100 times slower ([Query traps](#5-query-traps) measures it). We
keep those files as a record and do not use their times; the evaluation now converts the vector
once and binds it as binary.

## 4. Every index build is a different graph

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
([DESIGN.md](DESIGN.md#what-the-vector-index-costs) measures 13.6 MB for ours;
[section 10](#10-twenty-times-more-vectors-the-cache-decides-filtered-recall) shows filtered recall
falling once a larger index outgrows the cache).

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
so the evidence supports the cache as the cause of the restart effect.

How the cache could change recall, from reading `sql/vector_mhnsw.cc` (11.8 branch); this is our
reading of the code, not a measurement. The graph is loaded into the cache node by node, as
searches reach it. When the cache grows past `mhnsw_max_cache_size`, it is dropped whole, not
trimmed (`if (root_size(&root) > mhnsw_max_cache_size) reset(share);`). And the cache keeps two
values learned from earlier searches, `diameter` and `ef_power`, which only ever grow and which the
search uses to decide when to stop. A restart starts with nothing learned; one wide search at
ef 160 teaches the cache at once; and a 1 MiB cache, smaller than our graph, is dropped again and
again, so it keeps forgetting. That matches all three rows of the table. The vectors themselves are
the same bytes in the cache as in the table, so which nodes happen to be loaded should not change
a distance.

## 5. Query traps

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
`ORDER BY` is the rounded value ([tutorial step 4](TUTORIAL.md#4-a-join-can-keep-the-index-rounding-the-sort-key-does-not)). Our first notes blamed the join; isolating the
cases showed it was the rounding.

**A join that sorts by distance takes a slower path that is exact.** In short: when `chunks` is
joined to another table in the same `ORDER BY ... LIMIT`, MariaDB searches the whole HNSW graph,
so the answer was exact, `mhnsw_ef_search` had no effect, and each search cost about 2.5 ms more
(measured at 5,103 passages; at 102,060 rows the joined search was no longer exact, section 10).
Put the vector search in a derived table ([tutorial step 2](TUTORIAL.md#2-find-the-nearest-passages)) to keep the fast approximate path.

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
- The same path is why filtered search in one statement (section 2) lost nothing at 5,103 passages
  with the index in the cache; section 10 shows where it does lose.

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

**Straight after a load, the tutorial's joins skip the index until the statistics are refreshed.**
The fresh clone ([fresh-clone check](checks/fresh-clone-2026-12-06.md)) got a different plan for
[tutorial steps 4 and 5](TUTORIAL.md#4-a-join-can-keep-the-index-rounding-the-sort-key-does-not):
it read `articles` first and computed the distance of every passage of each article. That is an
exact search, so the rows were the same, but the index was not used. The cause is InnoDB's table
statistics. Ingest commits one article at a time, so the statistics of `chunks` were taken while
it held a few rows and said about one passage per article (there are 25). Loaded the same way, a
new container gave the fresh clone's plans line for line, row estimates included.

An experiment ([quantrag/plan_stats.py](quantrag/plan_stats.py), `make plan-stats`, 2 runs) loaded
scratch copies of both tables one article per commit, recorded the plans of the two statements,
did one thing, and recorded them again. Each line is 3 builds per run, 2 statements each:

| After the load | Plans using the vector index, before | after |
|---|---|---|
| wait 30 seconds | 0 of 12 | 0 of 12 |
| read the statistics (`information_schema.STATISTICS`, which `SHOW INDEX` also reads) | 0 of 12 | 12 of 12 |
| `ANALYZE TABLE articles_build, chunks_build` | 0 of 12 | 12 of 12 |

Raw data: [results/plan_stats.csv](results/plan_stats.csv). Every plan returned the exact top 5.
InnoDB's background recalculation did run while we waited (the optimizer's row estimate for
`chunks_build` went from 5,103 to between 4,083 and 4,222), but the plan stayed the same. That
fits the fresh clone, which still had the exact plan minutes after setup. Merely reading the statistics also brings
the index back, which is why our first attempts to reproduce the fresh clone failed: each one
looked at the statistics before running the `EXPLAIN`.

Since then, ingest and the link loader end with `ANALYZE TABLE` ([quantrag/ingest.py](quantrag/ingest.py)).
Two new containers loaded that way ran the whole tutorial with the plans of
[results/examples.txt](results/examples.txt), `r_rows = 168` in step 5 included, and the same
rows; only the optimizer's row estimates differed, as sampled estimates do. So did the Intel Mac
of the [Mac check](checks/mac-check-2026-12-06.md), a second machine. If you loaded your
database before that change, run `ANALYZE TABLE articles, chunks;` once.

## 6. One passage per article finds two more answers, not significantly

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

## 7. Deletes, updates and other sessions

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
  the vector index does. MariaDB already has a confirmed, unresolved bug report for this,
  [MDEV-41227](https://jira.mariadb.org/browse/MDEV-41227), filed by someone outside our team in
  September 2026; it lists 11.8 as affected.
- **Not only cosine, and not only our settings.** MDEV-41227 says a euclidean index is not
  affected. Its euclidean case also differed from ours in two other ways: the index had `M=16`, and
  the table held 25 rows. We tried each distance in three settings
  ([quantrag/cascade_distance.py](quantrag/cascade_distance.py), `make cascade-distance`, 3 builds
  per setting and distance in each of 2 runs,
  [results/cascade_distance.csv](results/cascade_distance.csv)), and the cascade broke both
  indexes in all of them:

  | Setting | Fresh build, recall@10 | After the cascade | After a direct delete |
  |---|---|---|---|
  | `M=6`, 5,103 passages (ours), cosine | 0.923 to 0.962 | 0.737 to 0.768, 4 empty | 0.912 to 0.953, none empty |
  | `M=6`, 5,103 passages, euclidean | 0.928 to 0.950 | 0.732 to 0.762, 4 to 5 empty | 0.923 to 0.942, none empty |
  | `M=16`, 5,103 passages, cosine | 0.980 to 0.995 | 0.775 to 0.787, 4 empty | 0.980 to 0.995, none empty |
  | `M=16`, 5,103 passages, euclidean | 0.977 to 0.997 | 0.770 to 0.787, 4 empty | 0.977 to 0.993, none empty |
  | `M=16`, 46 passages (articles 8 to 10), cosine | 1.000 | 0.318, 14 empty | 0.998 to 1.000, none empty |
  | `M=16`, 46 passages, euclidean | 1.000 | 0.318, 14 empty | 0.998, none empty |

  "Empty" counts the 60 questions that got no row from the index. In the small table, 32 passages
  remain after the delete, and the index returned fewer than 10 for 55 questions. So neither the
  larger `M` nor the small table explains the report's euclidean result; we have not found what
  does.

  The same effect without our corpus, in one SQL file anyone can run
  ([sql/cascade_repro.sql](sql/cascade_repro.sql), `make cascade-repro`, 2 runs,
  [results/cascade_repro.txt](results/cascade_repro.txt)): 1,000 random vectors of 8 numbers,
  `M=16`, 100 of them removed by a cascade. Asked for the 100 nearest (with `mhnsw_ef_search`
  raised to 400), the euclidean index returned 1 and 2 rows and the cosine index 11 and 13. After
  the same rows were deleted directly, both indexes returned all 100.
  Why: in the server source (`sql/handler.cc`, 11.8
  branch), the vector index is updated from `handler::ha_delete_row` (`hlindexes_on_delete`), the
  call a `DELETE` statement goes through. Triggers are known not to fire on cascades because InnoDB
  performs them inside the storage engine; our explanation is that cascades skip the vector
  index for the same reason. Every distance and setting failing fits it; we have not read InnoDB's cascade
  code, so it is not proven.
- **Deleting does not give the space back.** The graph's tablespace stays at 13.6 MB after a tenth
  of the passages are deleted; only rebuilding the index shrinks it, and updating vectors can grow
  it.

**Another session's work stays invisible until it commits.** Integration tests
([tests/test_db.py](tests/test_db.py), two extra connections, `make test-db`) check that a vector
search through the index never returns another session's uncommitted passages, still returns
passages another session has deleted but not committed, and under REPEATABLE READ (InnoDB's
default) gives the same answer within a transaction even after another session commits new
passages.

**A reader that searches again after another session commits can hide the new passage from
everyone.** We first saw this on the small test table, and an experiment on the full corpus
([quantrag/concurrency.py](quantrag/concurrency.py), `make concurrency`, 2 runs,
[results/concurrency.csv](results/concurrency.csv)) did not show it: with a reader holding a
transaction open while 434 passages were inserted, 430 to 434 of them came back in their own top
10 through the index, as with no reader (431 to 434). Its reader searched only *before* the
insert. The step that matters is a second search, after the writer's commit, while the reader's
transaction is still open.

A second experiment ([quantrag/concurrency_size.py](quantrag/concurrency_size.py),
`make concurrency-size`, 2 runs, [results/concurrency_size.csv](results/concurrency_size.csv))
inserts a copy of one passage into a fresh table of 30, 100, 300, 1,000 or 5,103 passages, 10
trials per size and run, then searches for it from a new session:

| The other session | New row found through the index, of 100 trials | by exact scan |
|---|---|---|
| none | 100 | 100 |
| REPEATABLE READ, searched before the insert only | 100 | 100 |
| **REPEATABLE READ, searched before the insert and again after its commit** | **0** | 100 |
| READ COMMITTED, searched before and again | 99 | 100 |
| REPEATABLE READ, searched before and again, then `FLUSH TABLES` | 100 | 100 |

The row is committed and an exact scan finds it, but no later session finds it through the index,
at any size we tried, until the table is flushed. Our reading, not checked in the server source:
the graph is cached once for all sessions, and the reader's second search loads the changed part
of it as its old snapshot sees it, so the cache keeps a graph without the new row. REPEATABLE READ
is InnoDB's default. An application that searches repeatedly inside one transaction while others
write should use READ COMMITTED for its searches, or end the transaction between searches.

## 8. Data quality problems in the source text

| Problem | Measured |
|---|---|
| Formulas arrive as one symbol per line | 71% of non-empty lines had 3 characters or fewer |
| A 200-word limit does not limit tokens (leftover LaTeX) | 194 of 5,103 chunks exceed the model's 512 tokens |
| A whole paragraph wrapped in heading marks | broke ingest for one article until fixed |

The effect of the first two on search quality is not measured yet.

## 9. Passage length and overlap: no clear difference

Every other section uses one chunking: passages of at most 200 words, no overlap. An experiment
([quantrag/chunk_size.py](quantrag/chunk_size.py), `make chunk-size`, 2 runs) changes only that.
It re-chunks the same 204 articles into passages of at most 100, 200 or 400 words, and into
200-word passages that each repeat the last 50 words of the passage before. It embeds them with
the same model into a scratch table with the same index (`M=6`, cosine) and asks the 60
questions. The project's `chunks` table is not touched, and the 200-word variant gives the same
5,103 passages.

The exact scan's top 5 does not depend on the index build, so it shows the effect of the chunking
alone (identical in both runs):

| Passages | Count | Mean words | Over 512 tokens | Correct article in exact top 5 | Found / confused / missed | Fixed / broke vs 200 words |
|---|---|---|---|---|---|---|
| at most 100 words | 8,915 | 80.6 | 30 | 45 of 60 (0.750) | 36 / 14 / 10 | 1 / 2 |
| at most 200 words (ours) | 5,103 | 136.4 | 194 | 46 of 60 (0.767) | 39 / 12 / 9 | |
| at most 400 words | 3,560 | 193.1 | 392 | 44 of 60 (0.733) | 37 / 14 / 9 | 0 / 2 |
| 200 words + 50 words of overlap | 5,103 | 156.5 | 272 | 44 of 60 (0.733) | 37 / 14 / 9 | 0 / 2 |

- **No variant beat ours, and no difference is significant.** The four variants differ by one or
  two questions out of 60. The sign tests against 200 words give p = 0.5 to 1.0. We can say the
  choice did not matter much in this range; we cannot say 200 words is best.
- **Overlap did not help.** Repeating 50 words made 2 questions worse and none better, and pushed
  78 more passages over the model's 512 tokens. Those passages are cut, and the cut part is not
  embedded.
- **Longer passages run into the model's window.** At 400 words, 392 passages exceed 512 tokens.
- **Through the index, shorter passages cost recall.** With 8,915 passages of 100 words, the
  index's recall@10 against the exact scan was 0.817 to 0.870. The other variants gave 0.912 to
  0.962. The search through the index also adds the build's noise: the hit rate of a variant
  changed by up to 0.05 between the two runs, more than the differences in the table above
  (raw data: [results/chunk_size.csv](results/chunk_size.csv), per question:
  [results/chunk_size_questions.csv](results/chunk_size_questions.csv)).

## 10. Twenty times more vectors: the cache decides filtered recall

Our corpus is small: 5,103 passages, an index of 13.6 MB. To see which results hold on a larger
table, an experiment ([quantrag/scale.py](quantrag/scale.py), `make scale`, 2 runs, about 50
minutes) grows it with synthetic vectors. Each passage gets 1, 4 or 19 copies: its vector plus
random noise, normalised again, with a cosine similarity of about 0.89 to the original. A copy
keeps its passage's article and length, so each filter admits the same share of rows at every
size. The 60 questions are asked of 5,103, 10,206, 25,515 and 102,060 rows in a scratch table
with the same index (`M=6`, cosine), at the default `mhnsw_ef_search` of 20. Each size is built
and measured twice: with `mhnsw_max_cache_size` at its default, 16 MiB (16.8 MB), and at 1 GiB.
The project's tables are not touched; the default cache is restored at the end.

Recall@5 of the filtered search in one statement (the **index** strategy of
[section 2](#2-filtered-search-in-one-statement)), against the exact filtered top 5, both runs:

| Rows | Index size | Filter `risk` (8.4% of rows), 16 MiB / 1 GiB | `linked from Market microstructure` (2.7%), 16 MiB / 1 GiB | `words>=150` (50.8%), 16 MiB / 1 GiB |
|---|---|---|---|---|
| 5,103 | 13.6 MB | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 10,206 | 17.8 to 18.9 MB | 0.847 / 1.000 | 0.840 to 0.857 / 0.997 to 1.000 | 0.980 to 0.987 / 0.997 to 1.000 |
| 25,515 | 37.7 MB | 0.683 to 0.690 / 1.000 | 0.690 to 0.730 / 0.987 to 0.997 | 0.903 to 0.943 / 1.000 |
| 102,060 | 113.2 MB | 0.327 to 0.350 / 0.913 to 0.923 | 0.320 to 0.350 / 0.887 to 0.893 | 0.617 to 0.627 / 0.973 |

- **Up to 25,515 rows, the filtered search stayed exact or nearly so while the graph fitted the
  cache.** Once the index is larger
  than the default 16 MiB, recall under a selective filter falls with every size step, and up to
  22% of the results came back with fewer than 5 rows. With a 1 GiB cache the same tables gave
  0.987 to 1.000 up to 25,515 rows, and no short results at any size. This is the measurement
  behind the advice in [section 4](#4-every-index-build-is-a-different-graph) to keep
  `mhnsw_max_cache_size` above the size of the index. Why the cache changes results, and not only
  speed, is our reading of the server code in section 4, not something we measured.
- **At 102,060 rows a large cache is not enough on its own: the search is too narrow.** Filtered
  recall was 0.887 to 0.973, not 1.000, and without a filter recall@10 through the index fell from
  0.868 to 0.935 at 25,515 rows to 0.163 to 0.288 at 102,060, with either cache. A second
  experiment ([quantrag/scale_ef.py](quantrag/scale_ef.py), `make scale-ef`, 2 runs,
  [results/scale_ef.csv](results/scale_ef.csv)) rebuilt the same rows with the 1 GiB cache and
  widened the search:

  | Rows | `mhnsw_ef_search` 20 (default) | 80 | 160 | 640 |
  |---|---|---|---|---|
  | 5,103 | 0.915 to 0.940 | 0.985 to 0.988 | 0.990 to 0.997 | 1.000 |
  | 25,515 | 0.908 to 0.927 | 0.963 to 0.980 | 0.990 | 0.997 to 1.000 |
  | 102,060 | 0.203 to 0.223 | 0.432 to 0.492 | 0.573 to 0.582 | 0.797 to 0.813 |

  So the default width, enough up to 25,515 rows, is far too small at 102,060, and even 640 does
  not bring recall back. We also checked whether the "misses" were only other copies at the same
  distance: counting any returned row no farther than the exact 10th gave the same recall in every
  line, so the rows returned are really farther. The median search took 0.5 to 2.0 ms at 20 and 1.5
  to 1.6 ms at 640 on the largest table.
- **Filtering afterwards gets worse with size.** Taking the 100 nearest first and filtering after
  them found 0.483 to 0.553 of the true top 5 under the `risk` and `linked` filters at 5,103 rows,
  and 0.057 to 0.220 at 102,060.
- **The index still pays at this size.** At 102,060 rows the exact scan took 402 ms to 6.1 s per
  question (median of a pass); the filtered search through the index took 10.8 to 30.7 ms with
  the 1 GiB cache. Building the index while inserting took 22.3 to 27.9 s with the 1 GiB cache and
  34.4 to 54.0 s with the default.
- **Limits.** The copies are synthetic: they share their passage's article and length, and each
  passage has 19 near neighbours at almost the same distance, where a real passage has a few. The test shows how the index and the
  cache behave as the table grows, not how a larger real corpus would rank. Raw data:
  [results/scale.csv](results/scale.csv).

### The same test with real text

The copies above are synthetic, so we ran the test again with real passages
([quantrag/scale_real.py](quantrag/scale_real.py), `make scale-real`, 2 runs,
[results/scale_real.csv](results/scale_real.csv)): 900 more Wikipedia articles that our 204 link
to ([titles and revisions](data_quant/scale_titles.tsv)), chunked and embedded the same way, give
15,803 more passages. The extra rows borrow the corpus passages' `article_id` and `word_count`, as
the copies do, so only the vectors differ. Recall@5 of the filtered search in one statement, with
the 16 MiB cache / the 1 GiB cache:

| Rows (real passages) | Index size | `risk` | `linked from Market microstructure` | `words>=150` |
|---|---|---|---|---|
| 5,103 | 13.6 MB | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| 10,206 | 17.8 to 18.9 MB | 0.893 to 0.907 / 1.000 | 0.887 to 0.897 / 1.000 | 0.970 to 0.980 / 1.000 |
| 20,906 | 29.4 MB | 0.833 to 0.837 / 1.000 | 0.810 / 1.000 | 0.947 to 0.950 / 1.000 |

- **The cache result holds on real text.** Filtered recall fell once the index outgrew the default
  cache, and was 1.000 at every size with 1 GiB.
- **Real text was somewhat easier than the copies.** With 1 GiB, the plain search at
  `mhnsw_ef_search` 20 found 0.945 to 0.957 of the true top 10 at 20,906 rows. With the default
  cache it found 0.860 to 0.888, and 160 raised that to 0.972 to 0.975.
- **We could not test 102,060 rows with real text,** so the collapse seen there is a result about
  the synthetic table only.

## Reproducing each result

Each experiment has its own target (setup and the database are in the README's [Setup](README.md#setup)):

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
| `make filter-single` | `results/filter_single.csv` | the same filter with and without a join, across `mhnsw_ef_search`, 2 runs |
| `make join-path` | `results/join_path.csv` | chunks-only vs join statement on the same index, across `mhnsw_ef_search`, 2 runs |
| `make examples` | `results/examples.txt` | the SQL tutorial ([TUTORIAL.md](TUTORIAL.md)), run as one script |
| `make builds` | `results/builds.csv` | recall and hit rates over 20 fresh index builds in a scratch table (your `chunks` table is not changed) |
| `make m-sweep` | `results/m_sweep.csv` | recall, time, insert cost and size for HNSW `M` 6, 16, 32, 10 scratch builds each |
| `make diversity` | `results/diversity.csv` | plain top 5 vs one passage per article: hit@5, verdicts, fixed/broke, 2 runs |
| `make intervals` | `results/intervals.csv` | 95% bootstrap intervals over the 60 questions (runs 3 and 4) and over the 20 builds; reads the committed files, no database |
| `make charts` | `img/*.png` | redraws the four charts (two here, two in DESIGN.md) from the committed `results/*.csv` |
| `make traps` | `results/traps.csv` | which ways of writing the search lose the index, and the cost of a vector passed as text, 2 runs |
| `make restart-effect` | `results/restart_effect.csv` | recall in consecutive passes after a server restart, plain, after a wide warm-up and with the smallest cache, 2 runs (restarts the container) |
| `make native-cost` | `results/native_cost.csv` | insert time with and without the vector index, index size, embedding vs search time, 5 runs |
| `make deletes` | `results/deletes.csv` | recall, empty results and graph size after deletes (direct and by cascade), updates and re-inserts, 10 builds each |
| `make headline-builds` | `results/headline_builds.csv` | filtered, hybrid, index-vs-exact and diversity figures on 5 fresh builds |
| `make cascade-distance` | `results/cascade_distance.csv` | cascade delete vs direct delete with a cosine and a euclidean index, at `M=6` and `M=16` and on a 46-passage table, 3 builds each, 2 runs |
| `make cascade-repro` | `results/cascade_repro.txt` | the cascade on a euclidean and a cosine index of 1,000 random vectors in plain SQL, with a direct delete as control, 2 runs |
| `make chunk-size` | `results/chunk_size.csv`, `results/chunk_size_questions.csv` | passages of at most 100, 200 and 400 words and 200 with 50 words of overlap, in a scratch table: hit rates and verdicts through the index and by exact scan, recall@10, fixed/broke vs 200 words, 2 runs |
| `make scale` | `results/scale.csv` | 5,103 to 102,060 rows (passages plus synthetic copies) in a scratch table, under the default 16 MiB and a 1 GiB `mhnsw_max_cache_size`: recall and median time without a filter and per filter and strategy, index size, insert time, 2 runs |
| `make scale-ef` | `results/scale_ef.csv` | unfiltered recall@10 at 5,103, 25,515 and 102,060 rows with a 1 GiB cache, `mhnsw_ef_search` 20 to 640, by id and by distance, 2 runs |
| `make scale-real` | `results/scale_real.csv` | the scale test with 15,803 real extra passages (from the committed text of 900 more articles): the same filters, strategies and caches, and a wider `mhnsw_ef_search` at the largest size, 2 runs |
| `make plan-stats` | `results/plan_stats.csv` | the plans of tutorial steps 4 and 5 straight after a load, and after waiting, reading the statistics or `ANALYZE TABLE`, 3 builds each, 2 runs |
| `make concurrency` | `results/concurrency.csv` | passages inserted while another session reads: found through the index, per isolation level, 6 builds each |
| `make concurrency-size` | `results/concurrency_size.csv` | one passage inserted on 30 to 5,103 rows while a reader searches before, or before and after, the commit; REPEATABLE READ, READ COMMITTED and `FLUSH TABLES`, 10 trials, 2 runs |
| `make onnx-check` | `results/onnx_check.csv` | the ONNX export against sentence-transformers: question vectors, their top 10, every stored passage vector, 2 runs |
| `make mechanisms` | `results/mechanisms.csv` | why the join is exact (`ANALYZE` across `mhnsw_ef_search`) and why `VEC_FromText` in `ORDER BY` is slow (cost per row scanned), 2 runs |

Without `NAME`, the experiment targets write the files without a suffix. A run name may
contain only letters, digits, `_` and `-`.

