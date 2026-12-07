.PHONY: setup setup-sql db user schema ingest links questions search eval atlas sweep filters builds m-sweep diversity headline-builds join-path traps restart-effect native-cost deletes cascade-distance plan-stats chunk-size scale scale-ef scale-real cascade-repro concurrency concurrency-size mechanisms search-light onnx-check examples charts check-numbers intervals reproduce reproduce-all test test-db clean compare-repro

# The Python that creates the virtual environments: `python3.12` if it runs, else `python3`, because
# a Mac's default is often older. Override with `make setup PYTHON=...`.
PYTHON ?= $(shell python3.12 -c '' >/dev/null 2>&1 && echo python3.12 || echo python3)
# The machine, for the check below
PLATFORM = $(shell uname -s)-$(shell uname -m)
# we chose to stop with a message over letting `venv` build an environment with an older Python,
# because the packages would then fail later with a less clear error, at the cost of one more line
# per environment
CHECK_PYTHON = @$(PYTHON) -c 'import sys; sys.exit(sys.version_info[:2] < (3, 12))' || { echo "Python 3.12 is needed, but $(PYTHON) is $$($(PYTHON) --version 2>&1). Install 3.12 and run, for example: make $(or $(MAKECMDGOALS),setup) PYTHON=python3.12"; exit 1; }
VENV = .venv
PY = $(VENV)/bin/python
# A second, small environment (PyMySQL only) for `make setup-sql`; kept apart so that
# `make setup` later still installs the full requirements into .venv.
SQL_VENV = .venv-sql
SQL_PY = $(SQL_VENV)/bin/python
SQL = docker compose exec -T db sh -c 'mariadb -uroot -p"$$MARIADB_ROOT_PASSWORD" "$$MARIADB_DATABASE"'

# Run name for experiments: `make eval NAME=run5` writes results/run5.csv,
# `make atlas NAME=run2` writes results/atlas_run2.csv. Empty means the default file.
NAME ?=
# Run name used by `make reproduce`, so it never overwrites the committed results.
REPRO ?= repro

# PyTorch 2.15 has no Intel-Mac build, so there `setup` takes the path without it by itself. We chose
# that over installing an older, untested PyTorch, at the cost of no `make search` or `make eval` there.
ifeq ($(PLATFORM),Darwin-x86_64)
setup: setup-sql
	@echo 'Intel Mac: loaded without PyTorch. Ask questions with: make search-light Q="..."'
else
setup: $(VENV) user ingest links questions
endif

# Load everything without PyTorch or the model: the passage vectors come from the committed
# snapshot data_quant/chunk_vectors.f32.gz. Enough for the SQL tutorial; `make search` needs `make setup`.
setup-sql: $(SQL_VENV) db schema
	$(SQL_PY) -m quantrag.app_user
	$(SQL_PY) -m quantrag.ingest --vectors
	$(SQL_PY) -m quantrag.links
	$(SQL_PY) -m quantrag.load_questions

$(SQL_VENV): requirements-sql.txt
	$(CHECK_PYTHON)
	$(PYTHON) -m venv $(SQL_VENV)
	$(SQL_PY) -m pip install -r requirements-sql.txt
	touch $(SQL_VENV)

$(VENV): requirements.txt
	$(CHECK_PYTHON)
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install -r requirements.txt
	touch $(VENV)

# A new .env gets a random root password in place of the placeholder in .env.example: we chose
# that over asking the reader to edit the file because a skipped step would otherwise leave
# `change-me` as the root password, at the cost of a password the reader has to look up in .env.
.env:
	sed "s/^MARIADB_ROOT_PASSWORD=change-me$$/MARIADB_ROOT_PASSWORD=$$(python3 -c 'import secrets; print(secrets.token_hex(16))')/" .env.example > .env

# An .env from before the application user existed gets a random password for it; the value is
# written to .env, never printed.
db: .env
	@grep -q '^MARIADB_PASSWORD=' .env || printf '\nMARIADB_PASSWORD=%s\n' "$$(python3 -c 'import secrets; print(secrets.token_hex(16))')" >> .env
	docker compose up -d --wait

# The application user every module connects as: rights on the quantrag databases only.
user: db $(VENV)
	$(PY) -m quantrag.app_user

schema: db
	$(SQL) < sql/01_schema.sql
	$(SQL) < sql/02_word_count_index.sql

ingest: schema user $(VENV)
	$(PY) -m quantrag.ingest

# Links between corpus articles, from the committed snapshot data_quant/links.jsonl
links: user $(VENV)
	$(PY) -m quantrag.links

# Load data_quant/questions.csv into the questions table (needs the articles loaded first).
questions: user $(VENV)
	$(PY) -m quantrag.load_questions

# on an Intel Mac (no PyTorch build) the same search runs through `search-light`
ifeq ($(PLATFORM),Darwin-x86_64)
search: search-light
else
search: $(VENV)
	$(PY) -m quantrag.search "$(Q)" $(ARGS)
endif

# the same search without PyTorch, after `make setup-sql`: the model's ONNX export (quantrag/onnx_embedding.py)
search-light: $(SQL_VENV)
	$(SQL_PY) -m pip install -q -r requirements-onnx.txt
	$(SQL_PY) -m quantrag.search --embedder onnx "$(Q)" $(ARGS)

# Recall, hit@1, hit@5 and latency against an exact scan: results/$(NAME).csv
eval: db $(VENV)
	@test -n "$(NAME)" || { echo 'usage: make eval NAME=<run name>, e.g. make eval NAME=run5'; exit 2; }
	$(PY) -m quantrag.evaluate $(NAME)

# Found / confused / missed per question, vector vs hybrid: results/atlas[_$(NAME)].csv
atlas: db $(VENV)
	$(PY) -m quantrag.atlas $(NAME)

# Recall and latency across mhnsw_ef_search values, 5 runs: results/sweep[_$(NAME)].csv
sweep: db $(VENV)
	$(PY) -m quantrag.sweep $(NAME)

# Filtered search: recall and time of exact / index / oversample per filter, 2 runs:
# results/filters[_$(NAME)].csv and results/filters_plans[_$(NAME)].csv
filters: db $(VENV)
	$(PY) -m quantrag.filters $(NAME)

# Index build variance: 10 fresh builds per run in a scratch table, 2 runs:
# results/builds[_$(NAME)].csv. The chunks table is not modified.
builds: db $(VENV)
	$(PY) -m quantrag.builds $(NAME)

# Query traps: which ways of writing the search lose the vector index (EXPLAIN), and the cost
# of converting the query vector inside the statement, 2 runs: results/traps[_$(NAME)].csv
traps: db $(VENV)
	$(PY) -m quantrag.traps $(NAME)

# Restart effect: recall in consecutive passes after `docker compose restart db`, plain, after
# a wide warm-up, and with the smallest mhnsw_max_cache_size, 2 runs: results/restart_effect[_$(NAME)].csv
# Restarts the database container 6 times; the data is not changed.
restart-effect: db $(VENV)
	$(PY) -m quantrag.restart_effect $(NAME)

# HNSW M sweep: M = 6, 16, 32, 5 fresh scratch builds each per run, 2 runs:
# results/m_sweep[_$(NAME)].csv. The chunks table is not modified.
m-sweep: db $(VENV)
	$(PY) -m quantrag.m_sweep $(NAME)

# One passage per article vs plain top 5: hit@5, verdicts, fixed/broke + sign test, 2 runs:
# results/diversity[_$(NAME)].csv
diversity: db $(VENV)
	$(PY) -m quantrag.diversity $(NAME)

# Filtered, hybrid, index-vs-exact and diversity on 5 fresh builds in quantrag_test:
# results/headline_builds.csv
headline-builds: db $(VENV)
	$(PY) -m scripts.headline_builds

# Passages of 100, 200 (ours) and 400 words, and 200 with 50 words of overlap, in a scratch table:
# hit@1, hit@5, verdicts, recall@10, fixed/broke vs 200 words, 2 runs:
# results/chunk_size[_$(NAME)].csv, results/chunk_size_questions[_$(NAME)].csv
chunk-size: db $(VENV)
	$(PY) -m quantrag.chunk_size $(NAME)

# The headline results on 5,103 to 102,060 vectors (each passage plus noisy synthetic copies), in a
# scratch table: recall and time without a filter, and per filter the three strategies, 2 runs:
# results/scale[_$(NAME)].csv. Each size under the default 16 MiB mhnsw_max_cache_size and
# under 1 GiB; reads the index size and sets the cache as root, and restores the default.
scale: db $(VENV)
	$(PY) -m quantrag.scale $(NAME)

# The unfiltered search at 5,103 to 102,060 rows with a 1 GiB cache, mhnsw_ef_search 20 to 640:
# recall@10 by id and by distance (near-ties count), median time, 2 runs: results/scale_ef[_$(NAME)].csv.
# Sets the cache as root and restores the default.
scale-ef: db $(VENV)
	$(PY) -m quantrag.scale_ef $(NAME)

# A copy of a passage inserted while a reader holds the index open, on 30 to 5,103 rows, 10 trials
# per size and isolation level, 2 runs: results/concurrency_size[_$(NAME)].csv
concurrency-size: db $(VENV)
	$(PY) -m quantrag.concurrency_size $(NAME)

# The scale test with real extra Wikipedia passages (committed text) instead of synthetic copies;
# embeds them once: results/scale_real[_$(NAME)].csv. Sets the cache as root.
scale-real: db $(VENV)
	$(PY) -m quantrag.scale_real $(NAME)

# Same index, two statement shapes: recall and time of chunks-only vs join across
# mhnsw_ef_search, 2 runs: results/join_path[_$(NAME)].csv
join-path: db $(VENV)
	$(PY) -m quantrag.join_path $(NAME)

# Filtered recall with and without a join, filter on chunks.word_count, 2 runs:
# results/filter_single[_$(NAME)].csv
filter-single: db $(VENV)
	$(PY) -m quantrag.filter_single $(NAME)

# What the vector index costs: insert time with/without it, build after load, storage,
# embedding vs search time, 5 runs: results/native_cost[_$(NAME)].csv (scratch tables, dropped)
native-cost: db $(VENV)
	$(PY) -m quantrag.native_cost $(NAME)

# Deleting and updating passages: recall, empty results and index size after each change, on
# fresh scratch builds with a real ON DELETE CASCADE, 5 builds per condition, 2 runs:
# results/deletes[_$(NAME)].csv (scratch tables, dropped)
deletes: db $(VENV)
	$(PY) -m quantrag.deletes $(NAME)

# Cascade delete with a cosine and a euclidean vector index, at M=6 and M=16 and on a small table,
# scratch builds:
# results/cascade_distance[_$(NAME)].csv
cascade-distance: db $(VENV)
	$(PY) -m quantrag.cascade_distance $(NAME)

# Plans straight after a load, 30 s later and after ANALYZE TABLE, on scratch tables filled one
# article per commit as ingest does, 3 builds, 2 runs: results/plan_stats[_$(NAME)].csv
plan-stats: db $(SQL_VENV)
	$(SQL_PY) -m quantrag.plan_stats $(NAME)

# Inserts while another session reads: are the new passages found through the index, per
# isolation level of the reader, 3 builds per condition, 2 runs: results/concurrency[_$(NAME)].csv
concurrency: db $(VENV)
	$(PY) -m quantrag.concurrency $(NAME)

# Why the join is exact and why VEC_FromText in ORDER BY is slow: ANALYZE across ef_search, and
# conversion cost vs rows scanned, 2 runs: results/mechanisms[_$(NAME)].csv
mechanisms: db $(VENV)
	$(PY) -m quantrag.mechanisms $(NAME)

# ONNX export vs sentence-transformers: question vectors, top 10, every stored passage, 2 runs:
# results/onnx_check[_$(NAME)].csv
onnx-check: db $(VENV)
	$(PY) -m pip install -q -r requirements-onnx.txt
	$(PY) -m quantrag.onnx_check $(NAME)

# MDEV-41227 in plain SQL: a cascade delete on a euclidean and a cosine index of 1,000 random
# 8-number vectors, and a direct delete as control, 2 runs: results/cascade_repro.txt
cascade-repro: db
	for run in 1 2; do echo "run $$run"; docker compose exec -T db sh -c 'mariadb -u"$$MARIADB_USER" -p"$$MARIADB_PASSWORD" --table "$$MARIADB_DATABASE"' < sql/cascade_repro.sql; done > results/cascade_repro.txt
	cat results/cascade_repro.txt

# The tutorial (TUTORIAL.md) as one script (no Python needed); output kept in results/examples.txt
examples: db
	docker compose exec -T db sh -c 'mariadb -u"$$MARIADB_USER" -p"$$MARIADB_PASSWORD" --default-character-set=utf8mb4 --table --verbose "$$MARIADB_DATABASE"' < sql/examples.sql > results/examples.txt
	cat results/examples.txt

# Regenerate every core result into *_$(REPRO) files next to the committed ones.
reproduce: questions
	$(PY) -m quantrag.evaluate $(REPRO)
	$(PY) -m quantrag.atlas $(REPRO)
	$(PY) -m quantrag.sweep $(REPRO)
	$(PY) -m quantrag.filters $(REPRO)
	$(PY) -m quantrag.join_path $(REPRO)
	$(PY) -m quantrag.diversity $(REPRO)
	$(PY) -m quantrag.traps $(REPRO)
	$(PY) -m quantrag.native_cost $(REPRO)

# Check a rerun's quality figures (recall, hit rates) against the committed results
compare-repro: $(SQL_VENV)
	$(SQL_PY) -m scripts.compare_repro $(REPRO)

# Everything `reproduce` runs, plus fourteen more experiments (scratch builds and server restarts),
# also into *_$(REPRO) files: your quantrag tables are not changed, but the server is restarted.
reproduce-all: reproduce
	$(PY) -m scripts.headline_builds $(REPRO)
	$(PY) -m quantrag.filter_single $(REPRO)
	$(PY) -m quantrag.builds $(REPRO)
	$(PY) -m quantrag.m_sweep $(REPRO)
	$(PY) -m quantrag.deletes $(REPRO)
	$(PY) -m quantrag.cascade_distance $(REPRO)
	$(PY) -m quantrag.plan_stats $(REPRO)
	$(PY) -m quantrag.chunk_size $(REPRO)
	$(PY) -m quantrag.scale $(REPRO)
	$(PY) -m quantrag.scale_ef $(REPRO)
	$(PY) -m quantrag.concurrency $(REPRO)
	$(PY) -m quantrag.concurrency_size $(REPRO)
	$(PY) -m quantrag.mechanisms $(REPRO)
	$(PY) -m quantrag.restart_effect $(REPRO)

clean:
	docker compose down -v

# README charts in img/ from the committed results/*.csv (no database needed)
charts: $(VENV)
	$(PY) -m pip install -q -r requirements-dev.txt
	$(PY) -m scripts.make_charts

# 95% bootstrap intervals for the evaluation figures, from the committed per-question results
# (results/run3.csv, run4.csv, builds.csv): no database, no model
intervals: $(SQL_VENV)
	$(SQL_PY) -m quantrag.intervals

# README numbers that no results value matches directly: a checklist for the proofread
check-numbers: $(VENV)
	$(PY) -m scripts.check_numbers

# Unit tests: no database, no model download. They run in the light environment (PyMySQL plus
# requirements-dev.txt, no PyTorch): we chose that over the full .venv because the tests import no
# model, at the cost of a second small environment next to .venv.
test: $(SQL_VENV)
	$(SQL_PY) -m pip install -r requirements-dev.txt
	$(SQL_PY) -m pytest tests -m "not db" -v

# Integration tests against the running server, in a scratch database quantrag_test built from
# tests/fixtures/mini_corpus.json (the quantrag database is not touched)
test-db: db $(SQL_VENV)
	$(SQL_PY) -m quantrag.app_user
	$(SQL_PY) -m pip install -q -r requirements-dev.txt
	$(SQL_PY) -m pytest tests/test_db.py -m db -v
