import csv

from quantrag.db import connect

QUESTIONS_FILE = "data_quant/questions.csv"


# reads our evaluation questions from questions.csv and loads them into MariaDB
def main() -> None:
    conn = connect()
    cursor = conn.cursor()

    # build a dictionary of title -> article_id so we can look up the foreign keys
    cursor.execute("SELECT title, article_id FROM articles")
    ids = {}
    for title, article_id in cursor.fetchall():
        ids[title] = article_id

    rows = []
    line_num = 2  # start at 2 because line 1 in the csv is the header
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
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
            line_num = line_num + 1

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
    print("questions loaded:", len(rows))


if __name__ == "__main__":
    main()
