"""Nuage coût total / CRPS à partir de results.csv (mêmes plis pour les modèles)."""
import csv
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("results.csv", newline="")))
by_model = defaultdict(list)
for row in rows:
    if "leak" in row["model"] or row["model"].endswith("-ref") or row["model"].endswith("-cpu"):
        continue
    by_model[row["model"]].append(row)

fig, ax = plt.subplots(figsize=(8, 5))
for model, group in sorted(by_model.items()):
    crps = mean(float(r["CRPS"]) for r in group)
    # Coût total mesuré : entraînement des plis + 1 000 prévisions (moyenne des plis).
    cost = sum(float(r["train_s"]) for r in group) + mean(float(r["infer_s_per_1k"]) for r in group)
    ax.scatter(cost, crps, s=35)
    ax.annotate(model, (cost, crps), xytext=(4, 4), textcoords="offset points", fontsize=8)
ax.set_xlabel("Coût mesuré (s) : entraînement des plis + 1 000 prévisions")
ax.set_ylabel("CRPS (WQL), moyenne des plis")
ax.set_xscale("symlog", linthresh=1)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("figs/cout_crps.png", dpi=140)
print("figs/cout_crps.png")
