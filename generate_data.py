import numpy as np
import pandas as pd

from db import ROOT

REAL_PATH = ROOT / "data" / "sprints_learner_data_clean.csv"
OUT_PATH = ROOT / "data" / "sprints_learner_data_synthetic.csv"

rng = np.random.default_rng(42)


def make_learner(number, real):
    """Create one synthetic learner."""
    dropped = rng.random() < 0.32
    silent = dropped and rng.random() < 0.2  # starts well, then fades

    if silent:
        start, slope = rng.normal(78, 8), rng.normal(-9, 3)
    elif dropped:
        start, slope = rng.normal(55, 15), rng.normal(-5, 4)
    else:
        start, slope = rng.normal(80, 10), rng.normal(0, 2)

    scores = np.clip(start + slope * np.arange(5) + rng.normal(0, 8, 5), 0, 100)
    project = np.clip(scores.mean() + rng.normal(0, 8), 0, 100)
    missing = [0.02, 0.13, 0.25, 0.50, 0.63] if dropped else [0.10] * 5

    row = {
        "learner_id": f"SYN-{number:04d}",
        "cohort_city": rng.choice(real["cohort_city"]),
    }
    for week in range(5):
        is_missing = rng.random() < missing[week]
        row[f"week_{week + 1}_quiz"] = np.nan if is_missing else round(scores[week])

    project_missing = rng.random() < (0.63 if dropped else 0.12)
    row["project_score"] = np.nan if project_missing else round(project)
    row["forum_feedback_text"] = rng.choice(real["forum_feedback_text"])
    row["dropped_out"] = dropped
    return row


if __name__ == "__main__":
    real = pd.read_csv(REAL_PATH)
    data = pd.DataFrame([make_learner(i, real) for i in range(1, 2001)])
    data.to_csv(OUT_PATH, index=False)
    print("Shape:", data.shape)
    print("Dropout rate:", round(data["dropped_out"].mean(), 3))

    