import time

import numpy as np
import torch
from fastapi import FastAPI
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
from pydantic import BaseModel
from textblob import TextBlob

from db import ROOT, get_connection
from models import RiskClassifier
from nlp_pipeline import CORPUS_PATH, MODEL_PATH, build_ner, extract_entities

RISK_WORDS = ["quit", "give up", "lost", "drop out", "can't keep up", "struggling"]

app = FastAPI()
nlp = build_ner()
w2v = Word2Vec.load(str(MODEL_PATH))
corpus = CORPUS_PATH.read_text(encoding="utf-8-sig").splitlines()

checkpoint = torch.load(ROOT / "models" / "risk_classifier.pth")
risk_model = RiskClassifier(2 * len(checkpoint["columns"]))
risk_model.load_state_dict(checkpoint["state_dict"])
risk_model.eval()
early_checkpoint = torch.load(
    ROOT / "models" / "risk_classifier_early.pth",
    map_location="cpu"
)

early_risk_model = RiskClassifier(
    2 * len(early_checkpoint["columns"])
)

early_risk_model.load_state_dict(
    early_checkpoint["state_dict"]
)

early_risk_model.eval()


class Query(BaseModel):
    learner_id: str
    message: str


def keywords(text):
    return {w for w in simple_preprocess(text) if w not in nlp.Defaults.stop_words}


def embed(words):
    vectors = [w2v.wv[w] for w in words if w in w2v.wv]
    return np.mean(vectors, axis=0) if vectors else np.zeros(w2v.vector_size)


def retrieve(message):
    """Rank by shared keywords, then by embedding similarity."""
    words = keywords(message)
    query = embed(words)

    def score(line):
        vector = embed(keywords(line))
        norm = np.linalg.norm(query) * np.linalg.norm(vector)
        similarity = float(query @ vector / norm) if norm else 0.0
        return len(words & keywords(line)), similarity

    best = max(corpus, key=score)
    return best if score(best)[0] > 0 else None


def learner_risk(learner_id):
    conn = get_connection()
    rows = dict(conn.execute(
        "SELECT week_number, quiz_score FROM grades WHERE learner_id = ?",
        (learner_id,)).fetchall())
    conn.close()
    if not rows:
        return "Unknown"

    weeks = [int(c.split("_")[1]) for c in checkpoint["columns"]]
    scores = np.array([np.nan if rows.get(w) is None else rows[w] for w in weeks],
                      dtype=np.float32)
    missing = np.isnan(scores)
    filled = np.where(missing, checkpoint["medians"].numpy(), scores)
    features = np.concatenate([filled, missing.astype(np.float32)])
    scaled = (features - checkpoint["mean"].numpy()) / checkpoint["std"].numpy()

    with torch.no_grad():
        x = torch.tensor(scaled, dtype=torch.float32).unsqueeze(0)
        probability = torch.sigmoid(risk_model(x)).item()
    return "High Risk" if probability >= checkpoint["threshold"] else "Low Risk"


def learner_early_risk(learner_id):
    conn = get_connection()

    try:
        rows = dict(conn.execute(
            """
            SELECT week_number, quiz_score
            FROM grades
            WHERE learner_id = ?
            """,
            (learner_id,)
        ).fetchall())
    finally:
        conn.close()

    if not rows:
        return "Unknown"

    weeks = [
        int(c.split("_")[1])
        for c in early_checkpoint["columns"]
    ]

    scores = np.array([
        np.nan if rows.get(w) is None else rows[w]
        for w in weeks
    ], dtype=np.float32)

    missing = np.isnan(scores)

    medians = early_checkpoint["medians"].numpy()

    filled = np.where(missing, medians, scores)

    features = np.concatenate([
        filled,
        missing.astype(np.float32)
    ])

    scaled = (
        features - early_checkpoint["mean"].numpy()
    ) / early_checkpoint["std"].numpy()

    with torch.no_grad():
        x = torch.tensor(
            scaled,
            dtype=torch.float32
        ).unsqueeze(0)

        probability = torch.sigmoid(
            early_risk_model(x)
        ).item()

    threshold = early_checkpoint["threshold"]

    return (
        "High Risk"
        if probability >= threshold
        else "Low Risk"
    )
@app.post("/query")
def handle_query(query: Query):
    start = time.perf_counter()
    text = query.message.replace("’", "'").lower()
    polarity = TextBlob(text).sentiment.polarity
    risk = learner_risk(query.learner_id)
    answer = retrieve(query.message)

    reasons = []
    if polarity < 0:
        reasons.append("negative sentiment")
    if any(word in text for word in RISK_WORDS):
        reasons.append("risk keywords")
    if risk == "High Risk" and polarity <= 0:
        reasons.append("high risk learner")
    if answer is None:
        reasons.append("no matching content")
        
    return {
        "route": "human" if reasons else "auto_reply",
        "reasons": reasons,
        "answer": None if reasons else answer,
        "sentiment": round(polarity, 3),
        "risk": risk,
        "entities": extract_entities(nlp, query.message),
        "latency_seconds": round(time.perf_counter() - start, 3),
    }

@app.get("/at-risk")
def at_risk():

    conn = get_connection()

    try:
        ids = [
            row[0]
            for row in conn.execute(
                "SELECT learner_id FROM learners"
            ).fetchall()
        ]
    finally:
        conn.close()

    flagged = [
        learner_id
        for learner_id in ids
        if learner_early_risk(learner_id) == "High Risk"
    ]

    return {
        "model": "Early Warning - Weeks 1 to 3",
        "checked_learners": len(ids),
        "count": len(flagged),
        "learners": flagged
    }