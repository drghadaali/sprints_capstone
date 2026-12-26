import csv
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_PATH = DATA_DIR / "sprints_learner_data.csv"
CLEAN_PATH = DATA_DIR / "sprints_learner_data_clean.csv"


def fix_rows(raw_path, clean_path):
    """Remove the extra empty field from malformed rows."""
    with open(raw_path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    header, fixed = rows[0], 0
    for row in rows[1:]:
        if len(row) == len(header) + 1 and row[-3] == "":
            del row[-3]
            fixed += 1
        if len(row) != len(header):
            raise ValueError(f"Unexpected row: {row[0]}")

    with open(clean_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)
    return fixed


if __name__ == "__main__":
    print("Fixed rows:", fix_rows(RAW_PATH, CLEAN_PATH))
    df = pd.read_csv(CLEAN_PATH)
    print("Shape:", df.shape)
    print(df.isna().sum())
    print(df["dropped_out"].value_counts())