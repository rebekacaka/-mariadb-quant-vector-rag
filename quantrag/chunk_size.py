"""Experiment: would smaller or larger passages, or overlapping ones, find more correct articles?

Every result in the README uses one chunking: sections cut into passages of at most
``ingest.MAX_WORDS`` = 200 words, with no overlap. This experiment holds everything else fixed and
changes only that: the same 204 articles, the same cleaning, model, questions and index settings
(``M=6``, cosine), in a scratch table. The project's own ``chunks`` table and chunking are never
changed, so every other result stays valid.

Variants (``VARIANTS``, name: (max words, overlap words)):

- ``w100``, ``w200``, ``w400``: passages of at most 100, 200 or 400 words, no overlap. ``w200`` is
  the project's chunking, so it must give the 5,103 passages of ``chunks`` (checked).
- ``w200_overlap50``: the 200-word passages, each prefixed with the last 50 words of the passage
  before it in the same section (``add_overlap``), so a sentence cut at a boundary appears whole in
  one of them.

Each variant is embedded once with the project's model (embedding is deterministic); then, in each
of ``RUNS`` runs, a fresh scratch table ``chunks_size`` (article id, vector, ``VECTOR INDEX M=6
DISTANCE=COSINE``) is filled and the 60 questions are searched through the index: the 5 nearest
passages become a list of article ids, scored like the rest of the project (hit@1, hit@5, the
verdict found / confused / missed against the rival article, ``metrics.verdict``), and recall@10
against an exact scan of the same table (``IGNORE INDEX``). The exact scan's own top 5 is scored
the same way, in the columns starting ``exact_``: it does not depend on the index build, so it shows
the effect of the chunking alone, while the index figures add the build's noise (FINDINGS.md
section 4). Questions fixed and broken against ``w200`` (through the index) get a two-sided sign
test (``metrics.sign_test``). The runs differ only in the index build.

Writes ``results/chunk_size.csv`` (one row per run and variant: passages, mean words, passages over
the model's 512 tokens; through the index hit@1, hit@5, found, confused, missed, recall@10, fixed
and broken against w200, sign-test p; then the same for the exact scan with the prefix ``exact_``) and ``results/chunk_size_questions.csv`` (one row per
run, variant and question: correct_pos, rival_pos, verdict, exact_correct_pos, exact_verdict,
recall), or ``..._<run>.csv`` with a run name.

Usage: .venv/bin/python -m quantrag.chunk_size [run_name]   (or: make chunk-size)
"""

import csv
import json
import os
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pymysql.cursors import Cursor

from quantrag.chunking import chunk_article
from quantrag.db import connect
from quantrag.embedding import embed, load_model, to_vector_text
from quantrag.ingest import PAGES_FILE, MAX_WORDS
from quantrag.metrics import first_position, overlap_recall, sign_test, verdict
from quantrag.runs import results_path
from quantrag.search import QUERY_PREFIX

RUNS = 2
TOP = 5
RECALL_K = 10
# name: (max words per passage, words repeated from the previous passage)
VARIANTS: Dict[str, Tuple[int, int]] = {
    "w100": (100, 0), "w200": (200, 0), "w400": (400, 0), "w200_overlap50": (200, 50)}
BASELINE = "w200"
EXPECTED_BASELINE_PASSAGES = 5103          # the rows of ``chunks``: the baseline must match them

DROP_SQL = "DROP TABLE IF EXISTS chunks_size"
CREATE_SQL = """
CREATE TABLE chunks_size (
  chunk_id   INT AUTO_INCREMENT PRIMARY KEY,
  article_id INT NOT NULL,
  embedding  VECTOR(384) NOT NULL,
  VECTOR INDEX (embedding) M=6 DISTANCE=COSINE
)
"""
INSERT_SQL = "INSERT INTO chunks_size (article_id, embedding) VALUES (%s, VEC_FromText(%s))"
ARTICLES_SQL = "SELECT title, article_id FROM articles"
QUESTIONS_SQL = ("SELECT question_id, question_text, correct_article_id, rival_article_id "
                 "FROM questions ORDER BY question_id")
VECTOR_SQL = "SELECT VEC_FromText(%s)"
INDEXED_SQL = ("SELECT chunk_id, article_id FROM chunks_size "
               "ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s")
EXACT_SQL = ("SELECT chunk_id, article_id FROM chunks_size IGNORE INDEX (embedding) "
             "ORDER BY VEC_DISTANCE_COSINE(embedding, %s) LIMIT %s")


def add_overlap(chunks: Sequence[Dict[str, str]], overlap: int) -> List[Dict[str, str]]:
    """Prefix each passage with the last ``overlap`` words of the passage before it, when both
    belong to the same article and section; the ``Title > Section`` header stays first.

    Passage text is ``header + "\\n\\n" + body`` (``chunking.chunk_article``).
    """
    result: List[Dict[str, str]] = []
    previous: Optional[Dict[str, str]] = None
    for chunk in chunks:
        header, _, body = chunk["text"].partition("\n\n")
        text = chunk["text"]
        if (overlap > 0 and previous is not None and previous["title"] == chunk["title"]
                and previous["section"] == chunk["section"]):
            carried = previous["text"].partition("\n\n")[2].split()[-overlap:]
            text = header + "\n\n" + " ".join(carried) + "\n\n" + body
        result.append({**chunk, "text": text})
        previous = chunk
    return result


def variant_chunks(pages: Sequence[Tuple[str, str]], max_words: int,
                   overlap: int) -> List[Tuple[str, str]]:
    """(title, passage text) for every passage of every article, chunked as the variant says."""
    result: List[Tuple[str, str]] = []
    for title, text in pages:
        for chunk in add_overlap(chunk_article(title, text, max_words), overlap):
            result.append((title, chunk["text"]))
    return result


def score_question(found: Sequence[Tuple[Any, ...]], truth: Sequence[Tuple[Any, ...]],
                   correct_id: int, rival_id: Optional[int]) -> Dict[str, Any]:
    """Scores of one question from the indexed and exact top ``RECALL_K`` (chunk_id, article_id)."""
    articles = [int(row[1]) for row in found[:TOP]]
    correct_pos = first_position(articles, correct_id)
    rival_pos = first_position(articles, rival_id) if rival_id is not None else None
    exact_articles = [int(row[1]) for row in truth[:TOP]]
    exact_correct = first_position(exact_articles, correct_id)
    exact_rival = first_position(exact_articles, rival_id) if rival_id is not None else None
    return {"correct_pos": correct_pos, "rival_pos": rival_pos,
            "verdict": verdict(correct_pos, rival_pos, TOP),
            "exact_correct_pos": exact_correct,
            "exact_verdict": verdict(exact_correct, exact_rival, TOP),
            "recall": round(overlap_recall([int(r[0]) for r in found], [int(r[0]) for r in truth]), 4)}


def summarise(rows: Sequence[Dict[str, Any]], baseline: Sequence[Dict[str, Any]],
              prefix: str = "") -> Dict[str, Any]:
    """hit@1, hit@5, verdict counts and fixed / broken against the baseline, for one list.

    ``prefix`` chooses the list: ``""`` for the search through the index (``correct_pos``,
    ``verdict``), which also gets the mean recall@10, or ``"exact_"`` for the exact scan
    (``exact_correct_pos``, ``exact_verdict``). Every key returned starts with the prefix.
    """
    pos, verdict_key = prefix + "correct_pos", prefix + "verdict"
    n = len(rows)
    hit = [r[pos] is not None for r in rows]
    base_hit = {b["question_id"]: b[pos] is not None for b in baseline}
    fixed = sum(1 for r, h in zip(rows, hit) if h and not base_hit[r["question_id"]])
    broke = sum(1 for r, h in zip(rows, hit) if not h and base_hit[r["question_id"]])
    result: Dict[str, Any] = {
        "hit1": round(sum(1 for r in rows if r[pos] == 1) / n, 4),
        "hit5": round(sum(hit) / n, 4),
        "found": sum(1 for r in rows if r[verdict_key] == "found"),
        "confused": sum(1 for r in rows if r[verdict_key] == "confused"),
        "missed": sum(1 for r in rows if r[verdict_key] == "missed")}
    if not prefix:
        result["recall10"] = round(statistics.mean(r["recall"] for r in rows), 4)
    result.update({"fixed": fixed, "broke": broke, "sign_p": round(sign_test(fixed, broke), 4)})
    return {prefix + key: value for key, value in result.items()}


def read_pages(path: str = PAGES_FILE) -> List[Tuple[str, str]]:
    """(title, raw text) of every article of pages.jsonl, in file order."""
    with open(path, encoding="utf-8") as f:
        return [(page["title"], page["text"]) for page in (json.loads(line) for line in f)]


def to_binary(cursor: Cursor, vector_text: str) -> bytes:
    """The query vector in MariaDB's binary format, converted once, outside the searches."""
    cursor.execute(VECTOR_SQL, (vector_text,))
    row = cursor.fetchone()
    assert row is not None
    return bytes(row[0])


def fill(cursor: Cursor, conn: Any, rows: Sequence[Tuple[int, str]]) -> None:
    """A fresh scratch table holding the given (article_id, vector text) rows."""
    cursor.execute(DROP_SQL)
    cursor.execute(CREATE_SQL)
    for start in range(0, len(rows), 500):
        cursor.executemany(INSERT_SQL, rows[start:start + 500])
        conn.commit()


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else None
    summary_path = results_path("chunk_size", name)
    questions_path = results_path("chunk_size_questions", name)
    assert VARIANTS[BASELINE] == (MAX_WORDS, 0), "the baseline must be the project's chunking"
    model = load_model()
    assert model.max_seq_length is not None
    pages = read_pages()

    conn = connect()
    cursor = conn.cursor()
    try:
        cursor.execute(ARTICLES_SQL)
        article_of = {str(title): int(article_id) for title, article_id in cursor.fetchall()}
        cursor.execute(QUESTIONS_SQL)
        questions = cursor.fetchall()
        question_vectors = [to_binary(cursor, to_vector_text(v)) for v in
                            embed(model, [QUERY_PREFIX + str(q[1]) for q in questions])]

        prepared: Dict[str, Tuple[List[Tuple[int, str]], Dict[str, Any]]] = {}
        for variant, (max_words, overlap) in VARIANTS.items():
            passages = variant_chunks(pages, max_words, overlap)
            texts = [text for _title, text in passages]
            if variant == BASELINE:
                assert len(texts) == EXPECTED_BASELINE_PASSAGES, len(texts)
            vectors = [to_vector_text(v) for v in embed(model, texts)]
            too_long = sum(1 for t in texts
                           if len(model.tokenizer(t)["input_ids"]) > model.max_seq_length)
            info = {"passages": len(texts),
                    "mean_words": round(statistics.mean(len(t.split()) for t in texts), 1),
                    "over_512_tokens": too_long}
            prepared[variant] = ([(article_of[title], vec) for (title, _t), vec
                                  in zip(passages, vectors)], info)
            print(variant, info, flush=True)

        summary: List[Dict[str, Any]] = []
        per_question: List[Dict[str, Any]] = []
        for run in range(1, RUNS + 1):
            by_variant: Dict[str, List[Dict[str, Any]]] = {}
            for variant, (rows, info) in prepared.items():
                fill(cursor, conn, rows)
                scored: List[Dict[str, Any]] = []
                for q, vector in zip(questions, question_vectors):
                    cursor.execute(INDEXED_SQL, (vector, RECALL_K))
                    found = cursor.fetchall()
                    cursor.execute(EXACT_SQL, (vector, RECALL_K))
                    truth = cursor.fetchall()
                    rival = int(q[3]) if q[3] is not None else None
                    scored.append({"run": run, "variant": variant, "question_id": int(q[0]),
                                   **score_question(found, truth, int(q[2]), rival)})
                by_variant[variant] = scored
                per_question.extend(scored)
            for variant, (rows, info) in prepared.items():
                row = {"run": run, "variant": variant, **info,
                       **summarise(by_variant[variant], by_variant[BASELINE]),
                       **summarise(by_variant[variant], by_variant[BASELINE], "exact_")}
                summary.append(row)
                print(row, flush=True)
    finally:
        cursor.execute(DROP_SQL)                    # never leave the scratch table behind
        cursor.close()
        conn.close()

    os.makedirs("results", exist_ok=True)
    for path, rows_out in ((summary_path, summary), (questions_path, per_question)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            writer.writeheader()
            writer.writerows(rows_out)
        print("wrote", path)


if __name__ == "__main__":
    main()
