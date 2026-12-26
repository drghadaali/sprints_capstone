import csv

from db import ROOT, get_connection

CSV_PATH = ROOT / "data" / "sprints_learner_data_clean.csv"
SQL_PATH = ROOT / "database" / "setup_and_queries.sql"


def to_number(value):
    """Convert an empty string to NULL."""
    return float(value) if value else None


def load_data(conn):
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            learner_id = row["learner_id"]
            conn.execute(
                "INSERT INTO learners VALUES (?, ?, ?, ?)",
                (learner_id, row["cohort_city"],
                 to_number(row["project_score"]),
                 int(row["dropped_out"] == "True")),
            )
            for week in range(1, 6):
                conn.execute(
                    "INSERT INTO grades VALUES (?, ?, ?)",
                    (learner_id, week, to_number(row[f"week_{week}_quiz"])),
                )
            conn.execute(
                "INSERT INTO support_tickets (learner_id, message) VALUES (?, ?)",
                (learner_id, row["forum_feedback_text"]),
            )


if __name__ == "__main__":
    setup, queries = SQL_PATH.read_text(encoding="utf-8").split("-- QUERIES")
    conn = get_connection()
    conn.executescript(setup)
    load_data(conn)
    conn.commit()

    for table in ["learners", "modules", "grades", "support_tickets"]:
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(table, count)

    for query in queries.split(";"):
        if query.strip():
            print(query.strip().splitlines()[0])
            for result in conn.execute(query).fetchall():
                print(result)
    conn.close()
