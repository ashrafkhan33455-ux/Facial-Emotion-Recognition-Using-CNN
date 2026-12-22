"""Regenerate figures from the supplied original CSV result files."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "results"
with (results / "training-history.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
epochs = range(1, len(rows) + 1)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ax, metric, title in zip(axes, ["accuracy", "loss"], ["Accuracy", "Loss"]):
    ax.plot(epochs, [float(r[metric]) for r in rows], label="Training", color="#2878b5")
    ax.plot(epochs, [float(r["val_" + metric]) for r in rows], label="Validation", color="#e07a33")
    ax.set(title=title, xlabel="Epoch")
    ax.legend()
    ax.grid(alpha=.25)
fig.savefig(results / "training-curves.png", dpi=140)
plt.close(fig)

with (results / "classification-report.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
classes = [r for r in rows if r[""] not in ("accuracy", "macro avg", "weighted avg")]
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.barh([r[""] for r in classes], [float(r["f1-score"]) for r in classes], color="#2878b5")
ax.set(xlim=(0, 1), xlabel="F1 score", title="Test performance by expression class")
ax.invert_yaxis()
for i, r in enumerate(classes):
    ax.text(float(r["f1-score"]) + .015, i, f'{float(r["f1-score"]):.3f}', va="center")
fig.savefig(results / "class-f1.png", dpi=140)
plt.close(fig)
