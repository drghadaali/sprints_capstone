from sklearn.metrics import f1_score

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from db import ROOT
from models import SequencePredictor
from train_pytorch import DATA_PATH, REAL_PATH, choose_threshold, report

MODEL_PATH = ROOT / "models" / "sequence_predictor.pth"
COLUMNS = [f"week_{i}_quiz" for i in range(1, 6)]


def load(path):
    df = pd.read_csv(path).dropna(subset=["project_score"])
    labels = (df["project_score"] < 60).astype(int).values
    return df, labels


def to_sequences(df, mean, std):
    """Shape: (learners, 5 weeks, [score, missing flag])."""
    scores = df[COLUMNS].values.astype(np.float32)
    missing = np.isnan(scores)
    scaled = np.where(missing, 0, (scores - mean) / std)
    stacked = np.stack([scaled, missing], axis=2)
    return torch.tensor(stacked, dtype=torch.float32)


if __name__ == "__main__":
    torch.manual_seed(42)
    df, labels = load(DATA_PATH)
    real, y_real = load(REAL_PATH)

    train, rest, y_train, y_rest = train_test_split(
        df, labels, test_size=0.3, stratify=labels, random_state=42)
    val, test, y_val, y_test = train_test_split(
        rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)

    mean = float(np.nanmean(train[COLUMNS].values))
    std = float(np.nanstd(train[COLUMNS].values))
    x_train, x_val, x_test, x_real = [
        to_sequences(part, mean, std) for part in (train, val, test, real)]

    model = SequencePredictor()
    t_train = torch.tensor(y_train, dtype=torch.float32)
    t_val = torch.tensor(y_val, dtype=torch.float32)
    pos_weight = (t_train == 0).sum() / (t_train == 1).sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    best_loss, best_state = float("inf"), None

    for _ in range(200):
        model.train()
        optimizer.zero_grad()
        loss_fn(model(x_train), t_train).backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), t_val).item()
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_val, p_test, p_real = [
            torch.sigmoid(model(x)).numpy() for x in (x_val, x_test, x_real)]

        candidates = np.arange(0.05, 0.96, 0.01)
    threshold = float(max(candidates, key=lambda t: f1_score(y_val, p_val >= t)))
    report("LSTM validation", y_val, p_val, threshold)
    print(f"Threshold: {threshold:.2f}")
    report("LSTM test", y_test, p_test, threshold)
    report("LSTM real", y_real, p_real, threshold)

    torch.save({"state_dict": model.state_dict(), "mean": mean,
                "std": std, "threshold": threshold}, MODEL_PATH)
    print("Model saved to", MODEL_PATH)




    def average_risk(part):
        return 1 - part[COLUMNS].mean(axis=1).fillna(0).values / 100

    t_avg = float(max(candidates, key=lambda t: f1_score(y_val, average_risk(val) >= t)))
    report("Average baseline test", y_test, average_risk(test), t_avg)