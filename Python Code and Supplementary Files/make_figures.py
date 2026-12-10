"""Builds the paper figures from results.json (run after rule_based_income.py).
Uses matplotlib and NumPy only. Writes fig1_workflow.png, fig2_rule_count.png, fig3_gender.png."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

r = json.load(open("results.json"))
plt.rcParams.update({"font.family": "serif", "font.size": 8})
n = r["data"]["n"]

# Figure 1: experimental workflow
fig, ax = plt.subplots(figsize=(3.3, 4.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 14)
steps = [f"adult.csv ({n:,} records, unmodified)",
         "Map features: raw columns, '?' kept as a value;\nrule conditions become a record-by-rule matrix",
         "Stratified 80/20 split (5 seeds)\n80% reference set, 20% test set",
         "Algorithm A: expert rules (11)\nAlgorithm B: learned rules\n(sequential covering, reference set only)",
         "Inference: forward chaining and\nbackward chaining (test records)",
         "Metrics: accuracy, precision, recall,\nF1, balanced accuracy",
         "Fairness: SPD, DI, EOD by gender;\nRQ2 rule-count curve; RQ4 cost"]
for i, s in enumerate(steps):
    y = 13 - i * 2.0
    ax.add_patch(FancyBboxPatch((0.4, y - 0.75), 9.2, 1.5, boxstyle="round,pad=0.05", fc="#eef3fa", ec="#3b5b8c"))
    ax.text(5, y, s, ha="center", va="center", fontsize=7)
    if i < len(steps) - 1:
        ax.annotate("", xy=(5, y - 1.25), xytext=(5, y - 0.8), arrowprops=dict(arrowstyle="->", color="#3b5b8c"))
fig.savefig("fig1_workflow.png", dpi=250, bbox_inches="tight"); plt.close(fig)

# Figure 2: precision, recall and F1 against the number of learned rules (RQ2)
ks = [int(k) for k in r["k_curve"]]
fig, ax = plt.subplots(figsize=(3.3, 2.5))
for m, lab, st in [("prec", "Precision", "s--"), ("rec", "Recall", "o-"), ("f1", "F1", "^-")]:
    mu = [np.mean([x[m] for x in r["k_curve"][str(k)]]) for k in ks]
    sd = [np.std([x[m] for x in r["k_curve"][str(k)]], ddof=1) for k in ks]
    ax.errorbar(range(len(ks)), mu, yerr=sd, fmt=st, ms=3, lw=1, capsize=2, label=lab)
ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks); ax.set_xlabel("Number of learned rules (K)")
ax.set_ylabel("Test score (>50K class)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.savefig("fig2_rule_count.png", dpi=250, bbox_inches="tight"); plt.close(fig)

# Figure 3: share of each gender classed >50K
fig, ax = plt.subplots(figsize=(3.3, 2.5))
labs = ["Actual", "A", "B", "B-blind"]
f = [r["data"]["female_pos"]] + [np.mean([x[m]["sel_f"] for x in r["runs"]]) for m in labs[1:]]
m_ = [r["data"]["male_pos"]] + [np.mean([x[m]["sel_m"] for x in r["runs"]]) for m in labs[1:]]
w = 0.38; xs = np.arange(4)
ax.bar(xs - w / 2, f, w, label="Female"); ax.bar(xs + w / 2, m_, w, label="Male")
ax.set_xticks(xs); ax.set_xticklabels(labs); ax.set_ylabel("Proportion classed >50K"); ax.legend(fontsize=7)
ax.grid(axis="y", alpha=.3)
fig.savefig("fig3_gender.png", dpi=250, bbox_inches="tight"); plt.close(fig)
