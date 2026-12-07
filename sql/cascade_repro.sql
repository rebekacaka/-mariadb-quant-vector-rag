-- A foreign-key cascade and the vector index (MDEV-41227), in plain SQL, without our corpus.
--
-- A parent table and a child table whose rows hold a vector with a VECTOR INDEX, joined by a
-- foreign key ON DELETE CASCADE. Deleting one parent removes 100 of 1,000 children through the
-- cascade. Then the 100 nearest children to a fixed vector are asked for twice: through the index
-- and by an exact scan (IGNORE INDEX). After an ordinary DELETE (the control at the end) both
-- return 100 rows.
-- If the cascade bypasses the index, the index still holds the deleted rows and spends its
-- candidates on them: the search through it returns fewer than 100 rows. Run for a euclidean and a cosine index; the
-- bug report says only cosine is affected.
--
-- The vectors are 8 numbers from RAND(seed), so every run builds the same rows. The tables are
-- created and dropped in the current database. The index build is not deterministic, so the counts
-- change from run to run; `make cascade-repro` runs the file twice into results/cascade_repro.txt.
--
-- Usage: make cascade-repro   (runs this file with the mariadb client in the container)

SET @q = VEC_FromText('[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]');
-- 100 rows are asked for; the index keeps mhnsw_ef_search candidates (20 by default), so it is
-- raised for this session, or even an intact index would not return the true 100
SET SESSION mhnsw_ef_search = 400;

-- euclidean: an index with M=16, 1,000 rows of 8 numbers, 10 parents
DROP TABLE IF EXISTS repro_child;
DROP TABLE IF EXISTS repro_parent;
CREATE TABLE repro_parent (id INT PRIMARY KEY);
CREATE TABLE repro_child (
  id INT AUTO_INCREMENT PRIMARY KEY,
  parent_id INT NOT NULL,
  v VECTOR(8) NOT NULL,
  VECTOR INDEX (v) M=16 DISTANCE=EUCLIDEAN,
  CONSTRAINT repro_fk FOREIGN KEY (parent_id) REFERENCES repro_parent (id) ON DELETE CASCADE
);
INSERT INTO repro_parent SELECT seq FROM seq_1_to_10;
INSERT INTO repro_child (parent_id, v)
SELECT 1 + seq % 10, VEC_FromText(CONCAT('[', ROUND(RAND(seq * 8 + 0), 4), ',', ROUND(RAND(seq * 8 + 1), 4), ',', ROUND(RAND(seq * 8 + 2), 4), ',', ROUND(RAND(seq * 8 + 3), 4), ',', ROUND(RAND(seq * 8 + 4), 4), ',', ROUND(RAND(seq * 8 + 5), 4), ',', ROUND(RAND(seq * 8 + 6), 4), ',', ROUND(RAND(seq * 8 + 7), 4), ']'))
FROM seq_1_to_1000;

-- the 100 children of parent 1 go through the cascade
DELETE FROM repro_parent WHERE id = 1;

SELECT 'euclidean' AS distance,
       (SELECT COUNT(*) FROM repro_child) AS rows_left,
       (SELECT COUNT(*) FROM (SELECT id FROM repro_child
                              ORDER BY VEC_DISTANCE_EUCLIDEAN(v, @q) LIMIT 100) AS t) AS through_index,
       (SELECT COUNT(*) FROM (SELECT id FROM repro_child IGNORE INDEX (v)
                              ORDER BY VEC_DISTANCE_EUCLIDEAN(v, @q) LIMIT 100) AS t) AS exact_scan;

-- cosine: an index with M=16, 1,000 rows of 8 numbers, 10 parents
DROP TABLE IF EXISTS repro_child;
DROP TABLE IF EXISTS repro_parent;
CREATE TABLE repro_parent (id INT PRIMARY KEY);
CREATE TABLE repro_child (
  id INT AUTO_INCREMENT PRIMARY KEY,
  parent_id INT NOT NULL,
  v VECTOR(8) NOT NULL,
  VECTOR INDEX (v) M=16 DISTANCE=COSINE,
  CONSTRAINT repro_fk FOREIGN KEY (parent_id) REFERENCES repro_parent (id) ON DELETE CASCADE
);
INSERT INTO repro_parent SELECT seq FROM seq_1_to_10;
INSERT INTO repro_child (parent_id, v)
SELECT 1 + seq % 10, VEC_FromText(CONCAT('[', ROUND(RAND(seq * 8 + 0), 4), ',', ROUND(RAND(seq * 8 + 1), 4), ',', ROUND(RAND(seq * 8 + 2), 4), ',', ROUND(RAND(seq * 8 + 3), 4), ',', ROUND(RAND(seq * 8 + 4), 4), ',', ROUND(RAND(seq * 8 + 5), 4), ',', ROUND(RAND(seq * 8 + 6), 4), ',', ROUND(RAND(seq * 8 + 7), 4), ']'))
FROM seq_1_to_1000;

-- the 100 children of parent 1 go through the cascade
DELETE FROM repro_parent WHERE id = 1;

SELECT 'cosine' AS distance,
       (SELECT COUNT(*) FROM repro_child) AS rows_left,
       (SELECT COUNT(*) FROM (SELECT id FROM repro_child
                              ORDER BY VEC_DISTANCE_COSINE(v, @q) LIMIT 100) AS t) AS through_index,
       (SELECT COUNT(*) FROM (SELECT id FROM repro_child IGNORE INDEX (v)
                              ORDER BY VEC_DISTANCE_COSINE(v, @q) LIMIT 100) AS t) AS exact_scan;

-- control: a euclidean index with M=16, 1,000 rows of 8 numbers, 10 parents
DROP TABLE IF EXISTS repro_child;
DROP TABLE IF EXISTS repro_parent;
CREATE TABLE repro_parent (id INT PRIMARY KEY);
CREATE TABLE repro_child (
  id INT AUTO_INCREMENT PRIMARY KEY,
  parent_id INT NOT NULL,
  v VECTOR(8) NOT NULL,
  VECTOR INDEX (v) M=16 DISTANCE=EUCLIDEAN,
  CONSTRAINT repro_fk FOREIGN KEY (parent_id) REFERENCES repro_parent (id) ON DELETE CASCADE
);
INSERT INTO repro_parent SELECT seq FROM seq_1_to_10;
INSERT INTO repro_child (parent_id, v)
SELECT 1 + seq % 10, VEC_FromText(CONCAT('[', ROUND(RAND(seq * 8 + 0), 4), ',', ROUND(RAND(seq * 8 + 1), 4), ',', ROUND(RAND(seq * 8 + 2), 4), ',', ROUND(RAND(seq * 8 + 3), 4), ',', ROUND(RAND(seq * 8 + 4), 4), ',', ROUND(RAND(seq * 8 + 5), 4), ',', ROUND(RAND(seq * 8 + 6), 4), ',', ROUND(RAND(seq * 8 + 7), 4), ']'))
FROM seq_1_to_1000;

-- control: the same 100 children deleted directly, before their parent
DELETE FROM repro_child WHERE parent_id = 1;
DELETE FROM repro_parent WHERE id = 1;

SELECT 'euclidean, direct delete' AS distance,
       (SELECT COUNT(*) FROM repro_child) AS rows_left,
       (SELECT COUNT(*) FROM (SELECT id FROM repro_child
                              ORDER BY VEC_DISTANCE_EUCLIDEAN(v, @q) LIMIT 100) AS t) AS through_index,
       (SELECT COUNT(*) FROM (SELECT id FROM repro_child IGNORE INDEX (v)
                              ORDER BY VEC_DISTANCE_EUCLIDEAN(v, @q) LIMIT 100) AS t) AS exact_scan;

-- control: a cosine index with M=16, 1,000 rows of 8 numbers, 10 parents
DROP TABLE IF EXISTS repro_child;
DROP TABLE IF EXISTS repro_parent;
CREATE TABLE repro_parent (id INT PRIMARY KEY);
CREATE TABLE repro_child (
  id INT AUTO_INCREMENT PRIMARY KEY,
  parent_id INT NOT NULL,
  v VECTOR(8) NOT NULL,
  VECTOR INDEX (v) M=16 DISTANCE=COSINE,
  CONSTRAINT repro_fk FOREIGN KEY (parent_id) REFERENCES repro_parent (id) ON DELETE CASCADE
);
INSERT INTO repro_parent SELECT seq FROM seq_1_to_10;
INSERT INTO repro_child (parent_id, v)
SELECT 1 + seq % 10, VEC_FromText(CONCAT('[', ROUND(RAND(seq * 8 + 0), 4), ',', ROUND(RAND(seq * 8 + 1), 4), ',', ROUND(RAND(seq * 8 + 2), 4), ',', ROUND(RAND(seq * 8 + 3), 4), ',', ROUND(RAND(seq * 8 + 4), 4), ',', ROUND(RAND(seq * 8 + 5), 4), ',', ROUND(RAND(seq * 8 + 6), 4), ',', ROUND(RAND(seq * 8 + 7), 4), ']'))
FROM seq_1_to_1000;

-- control: the same 100 children deleted directly, before their parent
DELETE FROM repro_child WHERE parent_id = 1;
DELETE FROM repro_parent WHERE id = 1;

SELECT 'cosine, direct delete' AS distance,
       (SELECT COUNT(*) FROM repro_child) AS rows_left,
       (SELECT COUNT(*) FROM (SELECT id FROM repro_child
                              ORDER BY VEC_DISTANCE_COSINE(v, @q) LIMIT 100) AS t) AS through_index,
       (SELECT COUNT(*) FROM (SELECT id FROM repro_child IGNORE INDEX (v)
                              ORDER BY VEC_DISTANCE_COSINE(v, @q) LIMIT 100) AS t) AS exact_scan;

DROP TABLE IF EXISTS repro_child;
DROP TABLE IF EXISTS repro_parent;
