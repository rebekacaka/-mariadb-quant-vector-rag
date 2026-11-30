.PHONY: setup db schema ingest search test clean

VENV = .venv
PY = $(VENV)/bin/python
SQL = docker compose exec -T db sh -c 'mariadb -uroot -p"$$MARIADB_ROOT_PASSWORD" "$$MARIADB_DATABASE"'

setup: $(VENV) ingest

$(VENV): requirements.txt
	python3 -m venv $(VENV)
	$(PY) -m pip install -r requirements.txt
	touch $(VENV)

.env:
	cp .env.example .env

db: .env
	docker compose up -d --wait

schema: db
	$(SQL) < sql/01_schema.sql

ingest: schema $(VENV)
	$(PY) -m quantrag.ingest

search: $(VENV)
	$(PY) -m quantrag.search "$(Q)"

clean:
	docker compose down -v

test: $(VENV)
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pytest tests -v
