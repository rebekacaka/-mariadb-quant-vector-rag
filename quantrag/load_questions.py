"""Load the ground-truth questions from ``data_quant/questions.csv`` into the ``questions`` table.

Each CSV row holds a question, its category (definition, near_synonym, polysemy, acronym,
direction), the title of the article that answers it, optionally the title of a rival article it
is easily confused with, and where the question came from (``source_url``, ``wording``). Titles
are turned into ``article_id`` foreign keys by looking them up in ``articles``, so the corpus must
be ingested first. An unknown title stops the load, with its CSV line number, before anything is
written.

The old questions are removed with DELETE, not TRUNCATE, in the same transaction as the inserts:
TRUNCATE commits on its own, so a failed insert after it would leave the table empty.

Rows that the label review marked ``review=removed`` are skipped (``quantrag.labels``) and
counted in the output, so the evaluation set is exactly the reviewed questions that were kept.
DELETE does not reset AUTO_INCREMENT, so ``question_id`` values change after a reload: compare
runs by question text, not by id.

The evaluation scripts read the questions from this table, not from the CSV.

Usage: .venv/bin/python -m quantrag.load_questions
"""

import csv

from quantrag.db import connect_or_exit
from quantrag.labels import is_removed

QUESTIONS_FILE = "data_quant/questions.csv"


# reads our evaluation questions from questions.csv and loads them into MariaDB
def main() -> None:
    conn = connect_or_exit()
    cursor = conn.cursor()

    # build a dictionary of title -> article_id so we can look up the foreign keys
    cursor.execute("SELECT title, article_id FROM articles")
    ids = {}
    for title, article_id in cursor.fetchall():
        ids[title] = article_id

    rows = []
    skipped = 0
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        # start at 2 because line 1 in the csv is the header; counted for every row, kept or not
        for line_num, row in enumerate(reader, start=2):
            if is_removed(row):
                skipped = skipped + 1
                continue
            question = row["question"].strip()
            category = row["category"].strip()
            correct = row["correct_title"].strip()
            rival = row["rival_title"].strip()

            if correct not in ids:
                raise ValueError(f"line {line_num}: unknown title '{correct}'")
            if rival != "" and rival not in ids:
                raise ValueError(f"line {line_num}: unknown title '{rival}'")

            correct_id = ids[correct]
            if rival != "":
                rival_id = ids[rival]
            else:
                rival_id = None  # some questions dont have a rival so store NULL

            source_url = (row.get("source_url") or "").strip() or None
            wording = (row.get("wording") or "").strip() or None

            rows.append((question, category, correct_id, rival_id, source_url, wording))

    # use DELETE instead of TRUNCATE so it stays inside the transaction and rolls back if insert fails
    cursor.execute("DELETE FROM questions")
    cursor.executemany(
        "INSERT INTO questions (question_text, category, correct_article_id, "
        "rival_article_id, source_url, wording) VALUES (%s, %s, %s, %s, %s, %s)",
        rows,
    )

    conn.commit()
    cursor.close()
    conn.close()
    print("questions loaded:", len(rows), "| skipped (review=removed):", skipped)


if __name__ == "__main__":
    main()
