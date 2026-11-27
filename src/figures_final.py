import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from common import BASE, RES, evaluate, segments

FIG = os.path.join(os.path.dirname(RES), "figures", "final")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white"})
COL = {"Threshold baseline": "#6b6b6b", "Isolation Forest": "#e08a1e", "LSTM autoencoder": "#1f5fa8"}
SHORT = {"Threshold baseline": "Z-score baseline", "Isolation Forest": "Isolation Forest", "LSTM autoencoder": "LSTM autoencoder"}

Y = [pd.read_csv(os.path.join(BASE, f"label-test{i}.csv"))["label"].astype(int).values for i in (1, 2)]
seed_counts = {}
def ens(path, key):
    z = np.load(path)
    seeds = sorted({k.split("_")[0] for k in z.files})
    seed_counts[key] = len(seeds)
    return [np.mean([z[f"{s}_test{i}"] for s in seeds], axis=0) for i in (1, 2)]
S = {"Threshold baseline": [np.load(os.path.join(RES, f"baseline_scores_test{i}.npy")) for i in (1, 2)],
     "Isolation Forest": ens(os.path.join(RES, "iforest_scores.npz"), "Isolation Forest"),
     "LSTM autoencoder": ens(os.path.join(RES, "lstm_scores.npz"), "LSTM autoencoder")}

def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", name, flush=True)

# 1) detection by attack type (horizontal bars, no label overlap)
df = pd.read_csv(os.path.join(RES, "detection_by_category.csv"), dtype=str)
df = df[(df.budget.astype(float) == 0.5) & (~df.category.str.startswith("Test set"))].reset_index(drop=True)
def pct(s):
    a, b = s.split("/")
    return 100.0 * int(a) / int(b), int(b)
fig, ax = plt.subplots(figsize=(8, 5))
h = 0.26
ypos = np.arange(len(df))
for j, m in enumerate(S):
    vals = [pct(v)[0] for v in df[m]]
    ax.barh(ypos + (j - 1) * h, vals, h, color=COL[m], label=SHORT[m])
    for yb, v in zip(ypos + (j - 1) * h, vals):
        ax.text(v + 1, yb, f"{v:.0f}%", va="center", fontsize=7)
ax.set_yticks(ypos)
ax.set_yticklabels([f"{c} (n={pct(df[list(S)[0]][i])[1]})" for i, c in enumerate(df.category)], fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, 105)
ax.set_xlabel("Attack windows detected (%)")
ax.legend(fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.27), frameon=False)
ax.grid(axis="x", alpha=0.3)
save(fig, "fig_detection_by_attack_type.png")

# 2) label timeline (test1, test2)
fig, axs = plt.subplots(2, 1, figsize=(10, 2.8))
for t, ax in enumerate(axs):
    segs = segments(Y[t] > 0)
    ax.broken_barh([(s / 3600, (e - s) / 3600) for s, e in segs], (0, 1), facecolors="#c0392b")
    ax.set_xlim(0, len(Y[t]) / 3600)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_ylabel(f"Test {t+1}\n({len(segs)} attacks)", rotation=0, ha="right", va="center", fontsize=9)
    ax.spines["left"].set_visible(False)
axs[-1].set_xlabel("Time since start of test set (hours)")
fig.tight_layout()
save(fig, "fig_label_timeline.png")

# 3) ROC / PR / event recall vs false alarms
def two_panel(plot_fn, xlabel, ylabel, name):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for t in (0, 1):
        for m in S:
            plot_fn(axs[t], m, t)
        axs[t].set_title(f"Test set {t+1}", fontsize=10)
        axs[t].set_xlabel(xlabel)
        axs[t].set_ylabel(ylabel)
        axs[t].grid(alpha=0.3)
    for a in axs: a.legend(loc="best", fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, name)
def roc_plot(ax, m, t):
    fpr, tpr, _ = roc_curve(Y[t], S[m][t])
    ax.plot(fpr, tpr, color=COL[m], label=f"{SHORT[m]} (AUC={roc_auc_score(Y[t], S[m][t]):.3f})")
    if m == "LSTM autoencoder":
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
def pr_plot(ax, m, t):
    p, r, _ = precision_recall_curve(Y[t], S[m][t])
    ax.plot(r, p, color=COL[m], label=f"{SHORT[m]} (AP={average_precision_score(Y[t], S[m][t]):.3f})")
def op_plot(ax, m, t):
    s = S[m][t]
    thr = np.unique(np.quantile(s, np.linspace(0.9, 0.99995, 120)))
    pts = np.array([(e["false_alarms_per_hour"], e["event_recall"]) for e in (evaluate(s > th, Y[t]) for th in thr)])
    o = np.argsort(pts[:, 0])
    ax.plot(pts[o, 0], pts[o, 1], color=COL[m], label=SHORT[m])
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 1.02)
two_panel(roc_plot, "False positive rate", "True positive rate", "fig_roc.png")
two_panel(pr_plot, "Recall", "Precision", "fig_pr.png")
two_panel(op_plot, "False alarm events per hour", "Event recall (attack windows detected)", "fig_event_recall_vs_false_alarms.png")

# 4) score timelines
for t in (0, 1):
    fig, axs = plt.subplots(len(S), 1, figsize=(10, 5.5), sharex=True)
    hrs = np.arange(len(Y[t])) / 3600
    for ax, m in zip(axs, S):
        ax.plot(hrs, S[m][t], color=COL[m], lw=0.5)
        ax.fill_between(hrs, 0, 1, where=Y[t] > 0, color="#c0392b", alpha=0.25, transform=ax.get_xaxis_transform())
        ax.set_ylabel(SHORT[m], fontsize=8)
        ax.grid(alpha=0.2)
    axs[-1].set_xlabel("Time since start of test set (hours)")
    fig.tight_layout()
    save(fig, f"fig_score_timeline_test{t+1}.png")

caps = f"""Draft figure captions (HAI 23.05 dataset; author's analysis)

fig_detection_by_attack_type: Share of labeled attack windows detected, by attack type, at an alert budget of 0.5 false-alarm events per hour. Thresholds were set using test labels for analysis only. n is the number of attacks in each category.
fig_label_timeline: Labeled attack windows in the two HAI 23.05 test sets (14 attacks in test set 1, 38 in test set 2).
fig_roc: ROC curves on the two test sets. The Isolation Forest curve is the average score over {seed_counts['Isolation Forest']} seeds and the LSTM autoencoder curve the average over {seed_counts['LSTM autoencoder']} seeds; the z-score baseline is deterministic.
fig_pr: Precision-recall curves on the two test sets (same score averaging as the ROC figure). Average precision is the more informative summary because attack samples are a small share of the data.
fig_event_recall_vs_false_alarms: Share of attack windows detected against false-alarm events per hour, per test set, across a sweep of thresholds.
fig_score_timeline_test1 / test2: Anomaly scores over time. Red shading marks labeled attacks. Scores are seed-averaged as described above.
"""
open(os.path.join(FIG, "figure_captions.txt"), "w", encoding="utf-8").write(caps)
print("Saved 7 figures + figure_captions.txt in", FIG)
print("Seeds averaged:", seed_counts)
