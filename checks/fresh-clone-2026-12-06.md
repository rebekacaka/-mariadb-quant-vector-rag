# Fresh-clone check, 2026-12-06

Rebeka Caka and Ernisa Hasanaj followed the README's Setup section from a fresh clone of the
public repository, copy-pasting its commands, and recorded the terminal with `script`. The trimmed
terminal log is [fresh-clone-2026-12-06.txt](fresh-clone-2026-12-06.txt).

**Result: every step ran without an error, and nothing in the README or the Makefile had to be
fixed for it to work.** The run showed two things the README did not say, and both are now in it
(see "What changed"):
- the first `make setup` prints two warnings;
- the optimizer chose different query plans on this build for three statements of the tutorial.

## Where it ran

| | |
|---|---|
| Date | Sunday 2026-12-06, 16:21 to 16:35 CET |
| Commit cloned | `26ab879` (`main` as pushed at 16:16) |
| Machine | Rebeka's laptop (Dell Latitude 9420), x86_64, in a **new user account** `t5check`, deleted afterwards |
| OS | Ubuntu 24.04.5 LTS |
| Tools | Docker 29.9.3, Docker Compose v5.7.0, Python 3.12.3, GNU Make 4.3, git 2.43.0 |
| Clean state, checked before the clone | no `quantrag-db` container (`docker ps -a`), port 3307 free (`ss -ltn`), no `~/.cache/huggingface` |

The new account had no Hugging Face cache and no pip cache, so the Python packages and the
embedding model were downloaded from scratch, and no `.env` or `.venv` existed.

## Steps

Wall times are from `time` in the log, one run each, on a home connection: they show what a
reader can expect, not a measurement of the project.

| Step (as in the README) | Result | Wall time |
|---|---|---|
| `git clone https://github.com/rebekacaka/-mariadb-quant-vector-rag.git quantrag` | 687 objects, 9.5 MiB | (in the next row's session) |
| `make setup` | venv and packages (CPU-only PyTorch 2.15.0+cpu), `.env` created, MariaDB healthy in 11 s, application user created, schema loaded, 204 articles and 5,103 passages ingested (194 over the 512-token limit, as in the README), 5,847 links, 60 questions | 9 min 12 s |
| `make search Q="what is value at risk"` | top passage *Value at risk > Introduction*, distance 0.175; same five passages as the README example | 6.0 s |
| `make test` | installs the dev packages; **94 passed** | 12.7 s |
| `make test-db` | **23 passed** | 2.1 s |
| `make questions` | 60 questions loaded again | |
| `make eval NAME=freshclone` | see next table | 6.8 s |
| `make examples` | every statement of `sql/examples.sql` ran; `EXPLAIN` shows `key = embedding` for the plain vector search, as in [results/examples.txt](../results/examples.txt) | |
| `make search-light Q="what is value at risk"` | light environment without PyTorch (`.venv-sql`, onnxruntime); same five passages and distances as `make search` | 31.6 s |

## Evaluation against the README

`make eval NAME=freshclone` on this new index build (summary lines printed in the log; the
`results/freshclone.csv` it wrote stayed in the deleted account):

| | fresh clone | README |
|---|---|---|
| Recall@10 of the index against the exact result | 0.917 | 0.905 on our build; 0.870 to 0.955 over 20 builds ([results/builds.csv](../results/builds.csv)) |
| Correct article in top 5 | 0.717 | 0.767 on our build; 0.717 to 0.767 over 20 builds |
| Correct article in top 1 | 0.483 | 0.500 on our build |

Both recall and hit@5 fall inside the range the README reports across index builds; hit@5 is at
its lower end. As the README explains, every `make setup` builds its own HNSW graph, so these
values are expected to differ from ours. The index and exact-search times printed (0.4 ms and
4.1 ms medians) come from a single run and are not compared.

## Warnings seen (not errors)

- `Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN...`:
  printed by huggingface_hub whenever the model is loaded. No token is needed; the model is public.
- `Token indices sequence length is longer than the specified maximum sequence length for this
  model (832 > 512)`, once during ingest: some passages exceed the model's 512 tokens and only their
  start is embedded. The README counts them (194 of 5,103) under "Known weaknesses".

## Query plans differed from ours

`make examples` returned the same rows as [results/examples.txt](../results/examples.txt), but three
plans differed (the examples section of the log):

| Statement (`sql/examples.sql`) | Our build (results/examples.txt) | This fresh clone |
|---|---|---|
| Step 4, join ordered by the distance | `c` through `key = embedding`, `rows 5`; `a eq_ref` | `a` full scan of the `title` index, `rows 204`, `Using temporary; Using filesort`; `c ref` on `article_id`, `rows 1` |
| Step 4, the same with `ROUND()` in the sort key | `c ALL`, `Using filesort`; `a eq_ref` | same plan as the row above |
| Step 5, `ANALYZE` of the `risk` filter | `c` through `key = embedding`, `r_rows 168`; `a eq_ref`, `r_filtered 2.98` | `a ALL`, `r_rows 204`, `r_filtered 13.24`; `c ref`, `r_rows 15.89` |

On this build the optimizer read the articles first and computed the distance of every passage of
each article: an exact search, which is why the rows were the same. On our build it walks the
vector index in distance order. Both plans give the exact top 5 for the `risk` filter; the index
plan reads fewer rows.

What we tried afterwards on our own server, none of which reproduced the fresh-clone plan:
recomputing the statistics of `articles` and `chunks` with `ANALYZE TABLE`; replaying ingest's
article-by-article commits into scratch copies of both tables; scratch copies with automatic
statistics switched off (empty statistics) or with statistics that say one passage per article;
and a server restart before the first query. Each time `c` was read through the vector index. So
the cause is not known; the difference is reported in the README (tutorial step 4, filtered search,
limitations) instead of a claim that the index plan is always chosen.

## What changed

- README, Setup: "A fresh clone has not been tested yet" replaced by a link to this report, and a
  note that names the two warnings above, so a reader does not take them for a failure.
- README and `sql/examples.sql`: the plans of tutorial steps 4 and 5, the headline on filtered
  search and the description of the **index** strategy now say that they are the plans of our build
  and that this fresh clone got an exact search instead.

## Limits of this check

- Same laptop and the same Ubuntu install as development, in a separate user account: the minimum
  the plan allowed, not another machine. macOS and Windows remain untested.
- Docker's images are shared between accounts, so the MariaDB image was already present and its
  download was not tested.
- One run. A second clean run, on a different machine, would show whether the plan difference above
  is common.

## Follow-up the same evening: why the plans differed

The cause is the table statistics InnoDB had right after the load. We found it on a separate,
throwaway MariaDB 11.8.9 container (port 3399, its own random passwords; our database was not
touched). We loaded it with the README's commands, without the model (`ingest --vectors`), and ran
`sql/examples.sql` straight away. It gave the fresh clone's three plans line for line, `rows 1`,
`r_rows 15.89` and `r_filtered 13.24` included. At that moment `mysql.innodb_table_stats` said
`chunks` had 2 rows, and the `article_id` index 1 distinct value. Those were statistics taken when
the first article was committed.

The attempts listed above failed because each one read the statistics (`SHOW INDEX`) before running
the `EXPLAIN`. Reading them is enough to bring the index plan back. `make plan-stats` measures this
on scratch tables (FINDINGS.md, "Query traps"). Straight after a load the plan read `articles` first in
every build. Waiting 30 seconds did not change it; reading the statistics or `ANALYZE TABLE` did.

Ingest and the link loader now end with `ANALYZE TABLE` (commit "Refresh table statistics at the end
of each load"). We loaded two more new containers that way, and each ran `sql/examples.sql` with the
same plans and rows as `results/examples.txt`, `r_rows = 168` in step 5 included. Only the
optimizer's `rows` estimates differed (4,176 and 3,990 against our 4,361 for `chunks`).
