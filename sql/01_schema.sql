-- Schema for the quantrag database (Wikipedia articles, chunks, links, and eval questions).

-- For questions, we used UNIQUE on question_text so that duplicate test questions cannot be
-- inserted by accident, and NULL on rival_article_id for questions without a rival. For the
-- foreign keys, we put ON DELETE RESTRICT on correct_article_id (it is NOT NULL, and deleting an
-- article must not silently wipe evaluation ground truth) and ON DELETE SET NULL on
-- rival_article_id, so the question survives if only the rival article is removed.


CREATE TABLE IF NOT EXISTS articles (
  article_id  INT PRIMARY KEY AUTO_INCREMENT,
  title       VARCHAR(255) NOT NULL UNIQUE,   -- no duplicates if we re-run ingest
  category    VARCHAR(64)  NOT NULL,
  url         VARCHAR(512) NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
  chunk_id    INT PRIMARY KEY AUTO_INCREMENT,
  article_id  INT NOT NULL,
  section     VARCHAR(255) NOT NULL,
  word_count  INT NOT NULL,
  chunk_text  TEXT NOT NULL,
  chunk_index INT NOT NULL,                   -- position of the passage in its article
  embedding   VECTOR(384) NOT NULL,           -- bge-small-en-v1.5 output size
  UNIQUE KEY (article_id, chunk_index),       -- one passage per position per article
  FULLTEXT KEY (chunk_text),                  -- keyword search for the hybrid experiment
  -- RESTRICT, not CASCADE: a cascade deletes the passages inside InnoDB, past the vector index,
  -- which then returns too few or no rows near them (make deletes, results/deletes.csv). Delete an
  -- article's passages first (DELETE FROM chunks WHERE article_id = ?), then the article.
  CONSTRAINT chunks_article FOREIGN KEY (article_id) REFERENCES articles(article_id) ON DELETE RESTRICT,
  VECTOR INDEX (embedding) M=6 DISTANCE=COSINE -- cosine compares vector direction
);


CREATE TABLE IF NOT EXISTS article_links (
  from_article_id INT NOT NULL,
  to_article_id   INT NOT NULL,
  PRIMARY KEY (from_article_id, to_article_id), -- composite key stops duplicate edges
  FOREIGN KEY (from_article_id) REFERENCES articles(article_id) ON DELETE CASCADE,
  FOREIGN KEY (to_article_id)   REFERENCES articles(article_id) ON DELETE CASCADE -- drop link if either article is deleted
);


CREATE TABLE IF NOT EXISTS questions (
  question_id        INT PRIMARY KEY AUTO_INCREMENT,
  question_text      VARCHAR(500) NOT NULL UNIQUE, -- don't store the same question twice
  category           VARCHAR(32)  NOT NULL,
  correct_article_id INT NOT NULL,
  rival_article_id   INT NULL,                     -- some questions have no rival
  source_url         VARCHAR(512) NULL,            -- link to the original post
  wording            VARCHAR(16)  NULL,            -- adapted (from a named source) or unrecorded
  FOREIGN KEY (correct_article_id) REFERENCES articles(article_id) ON DELETE RESTRICT, -- block delete so hand-written questions aren't wiped
  FOREIGN KEY (rival_article_id)   REFERENCES articles(article_id) ON DELETE SET NULL  -- keep the question if only the rival gets removed
);