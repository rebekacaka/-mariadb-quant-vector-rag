-- Learn vector search in MariaDB, one statement at a time.
--
-- This file is the tutorial in TUTORIAL.md ("Learn vector search in MariaDB") as one runnable
-- script, all thirteen steps. Every search uses the same question vector, @q:
-- the stored embedding of the introduction of the article "Implied volatility". Using a stored
-- vector means no Python and no embedding model are needed: only the loaded database.
--
-- Run all of it:      make examples      (output of our run: results/examples.txt)
-- Or open the client: docker compose exec db sh -c 'mariadb -u"$MARIADB_USER" -p"$MARIADB_PASSWORD" --default-character-set=utf8mb4 quantrag'
-- and paste one step at a time. Step 2 sets @q; run it before the others.
--
-- How to read a plan (EXPLAIN): `key = embedding` means the HNSW vector index was used.
-- `type = ALL` with `Using filesort` means every row was compared and then sorted.
-- ANALYZE runs the statement and adds r_rows, the number of rows actually read.


-- Step 1. Look at a stored vector: 384 numbers per passage, shown here as text.
SELECT chunk_id, LEFT(VEC_ToText(embedding), 60) AS first_numbers
FROM chunks ORDER BY chunk_id LIMIT 1;


-- Step 2. Find the nearest passages.
-- The nearest chunks are taken first, in a derived table, then joined for their titles.
SET @q = (SELECT c.embedding FROM chunks c
          JOIN articles a ON a.article_id = c.article_id
          WHERE a.title = 'Implied volatility' AND c.chunk_index = 0);

SELECT a.title, n.section, ROUND(n.distance, 3) AS distance
FROM (SELECT article_id, section, VEC_DISTANCE_COSINE(embedding, @q) AS distance
      FROM chunks ORDER BY distance LIMIT 5) AS n
JOIN articles a ON a.article_id = n.article_id
ORDER BY n.distance;


-- Step 3. Check that the index is used: `key` should be `embedding`.
EXPLAIN SELECT chunk_id, VEC_DISTANCE_COSINE(embedding, @q) AS distance
FROM chunks ORDER BY distance LIMIT 5;


-- Step 4. A join can keep the index (key = embedding; straight after a load, before ANALYZE TABLE,
-- the optimizer reads `articles` first and computes every distance exactly: TUTORIAL.md step 4) ...
EXPLAIN SELECT a.title, VEC_DISTANCE_COSINE(c.embedding, @q) AS distance
FROM chunks c JOIN articles a ON a.article_id = c.article_id
ORDER BY distance LIMIT 5;

-- ... but rounding the value the query sorts by does not: type ALL, Using filesort.
EXPLAIN SELECT a.title, ROUND(VEC_DISTANCE_COSINE(c.embedding, @q), 3) AS distance
FROM chunks c JOIN articles a ON a.article_id = c.article_id
ORDER BY distance LIMIT 5;


-- Step 5. Combine meaning with an ordinary filter: only articles in the `risk` theme.
-- Round in the select list, sort by the bare distance function.
SELECT a.title, c.section, ROUND(VEC_DISTANCE_COSINE(c.embedding, @q), 3) AS dist
FROM chunks c JOIN articles a ON a.article_id = c.article_id
WHERE a.category = 'risk'
ORDER BY VEC_DISTANCE_COSINE(c.embedding, @q) LIMIT 5;

-- ANALYZE runs it and shows what was read. c is read through the vector index (key = embedding)
-- in distance order, and r_rows says how many index entries were read before 5 rows passed.
ANALYZE SELECT a.title, c.section, ROUND(VEC_DISTANCE_COSINE(c.embedding, @q), 3) AS dist
FROM chunks c JOIN articles a ON a.article_id = c.article_id
WHERE a.category = 'risk'
ORDER BY VEC_DISTANCE_COSINE(c.embedding, @q) LIMIT 5;


-- Step 6. The workaround a vector store without filters needs, and why it fails here:
-- take the 20 nearest passages, then filter. Most of them are about volatility, not risk,
-- so fewer than 5 survive (compare with the 5 rows of step 5).
SELECT COUNT(*) AS rows_left_of_5
FROM (SELECT a.title, n.distance
      FROM (SELECT article_id, VEC_DISTANCE_COSINE(embedding, @q) AS distance
            FROM chunks ORDER BY distance LIMIT 20) AS n
      JOIN articles a ON a.article_id = n.article_id
      WHERE a.category = 'risk'
      ORDER BY n.distance LIMIT 5) AS oversampled;


-- Step 7. A length filter, two ways. Let the optimizer choose: it reads the vector index ...
EXPLAIN SELECT c.chunk_id, VEC_DISTANCE_COSINE(c.embedding, @q) AS distance
FROM chunks c
WHERE c.word_count >= 200
ORDER BY distance LIMIT 5;

-- ... or switch the vector index off: the B-tree index on word_count then finds the 12% of
-- passages that are long enough, and only those are compared (type range, key word_count).
EXPLAIN SELECT c.chunk_id, VEC_DISTANCE_COSINE(c.embedding, @q) AS distance
FROM chunks c IGNORE INDEX (embedding)
WHERE c.word_count >= 200
ORDER BY distance LIMIT 5;


-- Step 8. Hybrid search in one statement: the 50 nearest passages by meaning and the 50 best by
-- keywords (FULLTEXT), merged by reciprocal rank fusion. A passage scores 1 / (60 + rank) in each
-- list it appears in; 1e0 forces floating-point division.
SET @text = 'implied volatility';

WITH vec AS (
  SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY distance) AS pos
  FROM (SELECT chunk_id, VEC_DISTANCE_COSINE(embedding, @q) AS distance
        FROM chunks ORDER BY distance LIMIT 50) AS v
),
kw AS (
  SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY score DESC, chunk_id) AS pos
  FROM (SELECT chunk_id, MATCH(chunk_text) AGAINST (@text) AS score
        FROM chunks WHERE MATCH(chunk_text) AGAINST (@text)
        ORDER BY score DESC, chunk_id LIMIT 50) AS k
),
fused AS (
  SELECT chunk_id, SUM(1e0 / (60 + pos)) AS rrf
  FROM (SELECT chunk_id, pos FROM vec
        UNION ALL
        SELECT chunk_id, pos FROM kw) AS both_lists
  GROUP BY chunk_id
)
SELECT a.title, c.section, ROUND(fused.rrf, 4) AS rrf
FROM fused
JOIN chunks c ON c.chunk_id = fused.chunk_id
JOIN articles a ON a.article_id = c.article_id
ORDER BY fused.rrf DESC, fused.chunk_id
LIMIT 5;


-- Step 9. A limit of the keyword side: FULLTEXT ignores words shorter than
-- innodb_ft_min_token_size (3 by default), so the acronym "IV" (implied volatility) cannot be
-- found by MATCH, although passages contain it. Hybrid search cannot help two-letter acronyms.
SELECT @@innodb_ft_min_token_size AS min_token_size,
       (SELECT COUNT(*) FROM chunks WHERE MATCH(chunk_text) AGAINST ('IV')) AS match_finds,
       (SELECT COUNT(*) FROM chunks WHERE chunk_text LIKE BINARY '% IV %') AS text_contains;


-- Step 10. One passage per article. The 50 nearest chunks come from the index in a derived table;
-- ROW_NUMBER() numbers the chunks of each article by distance, and only each article's best is
-- kept. Step 2 listed three passages of one article; this lists five different articles.
SELECT a.title, ranked.section, ROUND(ranked.distance, 3) AS distance
FROM (
    SELECT n.*, ROW_NUMBER() OVER (PARTITION BY n.article_id ORDER BY n.distance, n.chunk_id) AS rn
    FROM (SELECT chunk_id, article_id, section, VEC_DISTANCE_COSINE(embedding, @q) AS distance
          FROM chunks ORDER BY distance LIMIT 50) AS n
) AS ranked
JOIN articles a ON a.article_id = ranked.article_id
WHERE ranked.rn = 1
ORDER BY ranked.distance, ranked.chunk_id
LIMIT 5;


-- Step 11. Let the index choose the distance. VEC_DISTANCE() computes the distance the column's
-- vector index was built with (cosine here), so it uses the index and cannot pick the wrong
-- metric. An index declared without DISTANCE or M takes the server defaults shown first: a plain
-- `VECTOR INDEX (embedding)` would be euclidean, and the cosine searches above would skip it.
SELECT @@mhnsw_default_distance AS default_distance, @@mhnsw_default_m AS default_m;

EXPLAIN
SELECT chunk_id, VEC_DISTANCE(embedding, @q) AS distance
FROM chunks ORDER BY distance LIMIT 5;

SELECT chunk_id, ROUND(VEC_DISTANCE(embedding, @q), 3) AS distance,
       ROUND(VEC_DISTANCE_COSINE(embedding, @q), 3) AS cosine
FROM chunks ORDER BY VEC_DISTANCE(embedding, @q) LIMIT 3;


-- Step 12. Only passages close enough. A bare distance cut-off, WHERE distance < x without
-- ORDER BY ... LIMIT, cannot use the vector index (the plan reads every row). Take the K nearest
-- through the index in a derived table first, then apply the cut-off to them.
EXPLAIN
SELECT chunk_id FROM chunks WHERE VEC_DISTANCE_COSINE(embedding, @q) < 0.15;

EXPLAIN
SELECT n.chunk_id, n.distance
FROM (SELECT chunk_id, VEC_DISTANCE_COSINE(embedding, @q) AS distance
      FROM chunks ORDER BY distance LIMIT 20) AS n
WHERE n.distance < 0.15;

SELECT n.chunk_id, ROUND(n.distance, 3) AS distance
FROM (SELECT chunk_id, VEC_DISTANCE_COSINE(embedding, @q) AS distance
      FROM chunks ORDER BY distance LIMIT 20) AS n
WHERE n.distance < 0.15
ORDER BY n.distance;


-- Step 13. Build it yourself, on a toy table you can copy: a vector column with its index, inserts
-- from text, a search, and the one search setting. Four numbers per vector instead of 384.
DROP TABLE IF EXISTS tutorial_toy;
CREATE TABLE tutorial_toy (
  id        INT AUTO_INCREMENT PRIMARY KEY,
  label     VARCHAR(40) NOT NULL,
  embedding VECTOR(4) NOT NULL,            -- the model's dimension: 384 for our passages
  VECTOR INDEX (embedding) M=6 DISTANCE=COSINE
);
INSERT INTO tutorial_toy (label, embedding) VALUES
  ('interest rates', VEC_FromText('[0.9, 0.1, 0.0, 0.1]')),
  ('bond prices',    VEC_FromText('[0.8, 0.3, 0.1, 0.0]')),
  ('stock options',  VEC_FromText('[0.1, 0.9, 0.2, 0.1]')),
  ('order books',    VEC_FromText('[0.0, 0.1, 0.9, 0.3]'));

SET SESSION mhnsw_ef_search = 40;          -- candidates kept per search; default 20
SELECT label, ROUND(VEC_DISTANCE_COSINE(embedding, VEC_FromText('[1, 0.2, 0, 0]')), 3) AS distance
FROM tutorial_toy
ORDER BY VEC_DISTANCE_COSINE(embedding, VEC_FromText('[1, 0.2, 0, 0]'))
LIMIT 2;
SET SESSION mhnsw_ef_search = DEFAULT;

DROP TABLE tutorial_toy;
