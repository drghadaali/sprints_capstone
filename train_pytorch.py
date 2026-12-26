import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn

from db import ROOT
from models import RiskClassifier

DATA_PATH = ROOT / "data" / "sprints_learner_data_synthetic.csv"
REAL_PATH = ROOT / "data" / "sprints_learner_data_clean.csv"
MODEL_PATH = ROOT / "models" / "risk_classifier.pth"


def build_features(df, columns, medians):
    """Impute missing scores and add one missing flag per week."""
    scores = df[columns]
    flags = scores.isna().astype(float)
    return np.hstack([scores.fillna(medians).values, flags.values])


def choose_threshold(y_true, probs):
    """Highest recall with F1 >= 0.84 on validation, otherwise best F1."""
    results = []
    for t in np.arange(0.05, 0.96, 0.01):
        pred = probs >= t
        results.append((float(t), f1_score(y_true, pred), recall_score(y_true, pred)))
    good = [r for r in results if r[1] >= 0.84]
    if good:
        return max(good, key=lambda r: (r[2], r[1]))[0]
    return max(results, key=lambda r: r[1])[0]


def report(name, y_true, probs, threshold):
    pred = probs >= threshold
    print(f"{name}: precision={precision_score(y_true, pred):.3f} "
          f"recall={recall_score(y_true, pred):.3f} f1={f1_score(y_true, pred):.3f}")
    print(confusion_matrix(y_true, pred))


def train_network(x_train, y_train, x_val, y_val):
    model = RiskClassifier(x_train.shape[1])
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    best_loss, best_state = float("inf"), None

    for _ in range(300):
        model.train()
        optimizer.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_val).item()
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model


def run_experiment(n_weeks, save_path=None):
    torch.manual_seed(42)
    columns = [f"week_{i}_quiz" for i in range(1, n_weeks + 1)]
    df = pd.read_csv(DATA_PATH)
    real = pd.read_csv(REAL_PATH)

    train, rest = train_test_split(
        df, test_size=0.3, stratify=df["dropped_out"], random_state=42)
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest["dropped_out"], random_state=42)

    # Fit preprocessing on the training set only
    medians = train[columns].median()
    x_train = build_features(train, columns, medians)
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    std[std == 0] = 1

    def scale(part):
        return (build_features(part, columns, medians) - mean) / std

    def to_tensor(values):
        return torch.tensor(np.asarray(values, dtype=np.float32))

    y_train = train["dropped_out"].astype(int).values
    y_val = val["dropped_out"].astype(int).values
    y_test = test["dropped_out"].astype(int).values
    y_real = real["dropped_out"].astype(int).values

    print(f"\n=== Weeks 1 to {n_weeks} ===")

    baseline = LogisticRegression().fit(scale(train), y_train)
    t = choose_threshold(y_val, baseline.predict_proba(scale(val))[:, 1])
    report("Baseline test", y_test, baseline.predict_proba(scale(test))[:, 1], t)

    model = train_network(to_tensor(scale(train)), to_tensor(y_train),
                          to_tensor(scale(val)), to_tensor(y_val))

    def predict(part):
        with torch.no_grad():
            return torch.sigmoid(model(to_tensor(scale(part)))).numpy()

    threshold = choose_threshold(y_val, predict(val))
    print(f"Threshold: {threshold:.2f}")
    report("Network test", y_test, predict(test), threshold)
    report("Network real 25", y_real, predict(real), threshold)

    if save_path:
        torch.save({
            "state_dict": model.state_dict(),
            "columns": columns,
            "medians": to_tensor(medians.values),
            "mean": to_tensor(mean),
            "std": to_tensor(std),
            "threshold": threshold,
        }, save_path)
        print("Model saved to", save_path)

if __name__ == "__main__":
    run_experiment(3, save_path=ROOT / "models" / "risk_classifier_early.pth")
    run_experiment(5, save_path=MODEL_PATH)

