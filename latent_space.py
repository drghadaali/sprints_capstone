import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from db import ROOT
from models import RiskClassifier
from train_pytorch import DATA_PATH, MODEL_PATH, build_features

checkpoint = torch.load(MODEL_PATH)
columns = checkpoint["columns"]
df = pd.read_csv(DATA_PATH)
medians = pd.Series(checkpoint["medians"].numpy(), index=columns)
features = build_features(df, columns, medians)
scaled = (features - checkpoint["mean"].numpy()) / checkpoint["std"].numpy()

model = RiskClassifier(scaled.shape[1])
model.load_state_dict(checkpoint["state_dict"])
model.eval()
with torch.no_grad():
    latent = model.encoder(torch.tensor(scaled, dtype=torch.float32)).numpy()

points = PCA(n_components=2).fit_transform(latent)
df["cluster"] = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(latent)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, column, title in [(axes[0], "cluster", "Behavioral clusters"),
                          (axes[1], "dropped_out", "Actual dropout")]:
    for value in sorted(df[column].unique()):
        mask = (df[column] == value).values
        ax.scatter(points[mask, 0], points[mask, 1], s=8, alpha=0.5, label=str(value))
    ax.set_title(title)
    ax.legend()
plt.tight_layout()
plt.savefig(ROOT / "docs" / "latent_space.png", dpi=150)

print(df.groupby("cluster")[columns + ["dropped_out"]].mean().round(2).T)
print(df["cluster"].value_counts())