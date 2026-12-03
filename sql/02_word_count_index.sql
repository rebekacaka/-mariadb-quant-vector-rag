-- Index on chunks(word_count), for the length filter of filtered search (T-4, doc 03 section 7).
--
-- It is a separate file, not a change to 01_schema.sql, because the chunks table already exists in
-- loaded databases and CREATE TABLE IF NOT EXISTS would not add it there. CREATE INDEX IF NOT
-- EXISTS makes the file safe to run again (make schema runs it every time).
--
-- Whether the optimizer uses this index together with the vector index, instead of it, or not at
-- all is measured, not assumed: see quantrag/filters.py and results/filters_plans.csv.

CREATE INDEX IF NOT EXISTS word_count ON chunks (word_count);
