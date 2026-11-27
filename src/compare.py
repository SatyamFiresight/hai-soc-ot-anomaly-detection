import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from common import BASE, RES, evaluate
FIG = os.path.join(os.path.dirname(RES), "figures")
os.makedirs(FIG, exist_ok=True)
rng = np.random.RandomState(42)
COL = {"Threshold baseline": "tab:gray", "Isolation Forest": "tab:orange", "LSTM autoencoder": "tab:blue"}
Y = [pd.read_csv(os.path.join(BASE, f"label-test{i}.csv"))["label"].astype(int).values for i in (1, 2)]
def ens(path):
    z = np.load(path)
    seeds = sorted({k.split("_")[0] for k in z.files})
    print(f"{os.path.basename(path)}: {len(seeds)} seeds averaged")
    return [np.mean([z[f"{s}_test{i}"] for s in seeds], axis=0) for i in (1, 2)]
S = {
    "Threshold baseline": [np.load(os.path.join(RES, f"baseline_scores_test{i}.npy")) for i in (1, 2)],
    "Isolation Forest": ens(os.path.join(RES, "iforest_scores.npz")),
    "LSTM autoencoder": ens(os.path.join(RES, "lstm_scores.npz")),
}
def pm(g, c):
    v = g[c].astype(float)
    return f"{v.mean():.3f} +/- {v.std():.3f}"
rows = []
with open(os.path.join(RES, "baseline_metrics.json")) as f:
    bj = json.load(f)
for q in ("0.99", "0.999"):
    for t in (1, 2):
        m = bj[q][f"test{t}"]
        rows.append(dict(model="Threshold baseline", threshold=f"train q={q}", test=t, point_f1=f"{m['point_f1']:.3f}",
                         event_recall=f"{m['event_recall']:.3f}", false_alarms_per_hour=f"{m['false_alarms_per_hour']:.3f}", roc_auc="", avg_precision=""))
for t in (1, 2):
    a = bj["auc"][f"test{t}"]
    rows.append(dict(model="Threshold baseline", threshold="threshold-free", test=t, point_f1="", event_recall="", false_alarms_per_hour="",
                     roc_auc=f"{a['roc_auc']:.3f}", avg_precision=f"{a['avg_precision']:.3f}"))
for name, fn in (("Isolation Forest", "iforest_all_runs.csv"), ("LSTM autoencoder", "lstm_all_runs.csv")):
    df = pd.read_csv(os.path.join(RES, fn), dtype={"q": str})
    for (q, t), g in df[df.q != "auc"].groupby(["q", "test"]):
        rows.append(dict(model=name, threshold=f"train q={q}", test=t, point_f1=pm(g, "point_f1"), event_recall=pm(g, "event_recall"),
                         false_alarms_per_hour=pm(g, "false_alarms_per_hour"), roc_auc="", avg_precision=""))
    for t, g in df[df.q == "auc"].groupby("test"):
        rows.append(dict(model=name, threshold="threshold-free", test=t, point_f1="", event_recall="", false_alarms_per_hour="",
                         roc_auc=pm(g, "roc_auc"), avg_precision=pm(g, "avg_precision")))
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(RES, "results_table.csv"), index=False)
print("\n=== RESULTS TABLE ===")
print(tab.to_string(index=False))
def block_boot(sa, sb, y, metric, B=300, block=600):
    n = len(y)
    nb = int(np.ceil(n / block))
    blocks = [np.arange(i * block, min((i + 1) * block, n)) for i in range(nb)]
    d = []
    for _ in range(B):
        idx = np.concatenate([blocks[p] for p in rng.randint(0, nb, nb)])
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        d.append(metric(yy, sa[idx]) - metric(yy, sb[idx]))
    d = np.array(d)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return metric(y, sa) - metric(y, sb), np.percentile(d, 2.5), np.percentile(d, 97.5), p
pairs = [("LSTM autoencoder", "Threshold baseline"), ("LSTM autoencoder", "Isolation Forest"), ("Isolation Forest", "Threshold baseline")]
srows = []
print("\n=== BLOCK-BOOTSTRAP TESTS (600 s blocks, 300 resamples, seed-averaged scores) ===")
for a, b in pairs:
    for t in (0, 1):
        for mname, fn in (("ROC-AUC", roc_auc_score), ("Avg Precision", average_precision_score)):
            diff, lo, hi, p = block_boot(S[a][t], S[b][t], Y[t], fn)
            srows.append(dict(A=a, B=b, test=t + 1, metric=mname, diff=round(diff, 4), ci95_low=round(lo, 4), ci95_high=round(hi, 4), p_value=round(p, 4)))
            print(f"{a} - {b} | test{t+1} | {mname}: diff={diff:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}", flush=True)
pd.DataFrame(srows).to_csv(os.path.join(RES, "stats_table.csv"), index=False)
plt.rcParams.update({"font.family": "serif", "font.size": 10})
def two_panel(fn, title_fn, xlabel, ylabel, plot_fn, name):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for t in (0, 1):
        for m in S:
            plot_fn(axs[t], m, t)
        axs[t].set_title(f"Test set {t+1}")
        axs[t].set_xlabel(xlabel)
        axs[t].set_ylabel(ylabel)
        axs[t].grid(alpha=0.3)
    axs[0].legend(loc="best", fontsize=8)
    fig.suptitle(title_fn)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=200)
    plt.close(fig)
def roc_plot(ax, m, t):
    fpr, tpr, _ = roc_curve(Y[t], S[m][t])
    ax.plot(fpr, tpr, color=COL[m], label=f"{m} (AUC={roc_auc_score(Y[t], S[m][t]):.3f})")
    if m == "LSTM autoencoder":
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
two_panel(None, "ROC curves on HAI 23.05 test data", "False positive rate", "True positive rate", roc_plot, "fig_roc.png")
def pr_plot(ax, m, t):
    p, r, _ = precision_recall_curve(Y[t], S[m][t])
    ax.plot(r, p, color=COL[m], label=f"{m} (AP={average_precision_score(Y[t], S[m][t]):.3f})")
two_panel(None, "Precision-recall curves on HAI 23.05 test data", "Recall", "Precision", pr_plot, "fig_pr.png")
def op_plot(ax, m, t):
    s = S[m][t]
    thr = np.unique(np.quantile(s, np.linspace(0.9, 0.99995, 120)))
    ev = [evaluate(s > th, Y[t]) for th in thr]
    pts = np.array([(e["false_alarms_per_hour"], e["event_recall"]) for e in ev])
    o = np.argsort(pts[:, 0])
    ax.plot(pts[o, 0], pts[o, 1], color=COL[m], label=m)
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 1.02)
two_panel(None, "Attack windows detected vs false alarms per hour", "False alarm events per hour", "Event recall (attack windows detected)", op_plot, "fig_event_recall_vs_false_alarms.png")
for t in (0, 1):
    fig, axs = plt.subplots(len(S), 1, figsize=(10, 6), sharex=True)
    for ax, m in zip(axs, S):
        ax.plot(S[m][t], color=COL[m], lw=0.5)
        ax.fill_between(np.arange(len(Y[t])), 0, 1, where=Y[t] > 0, color="red", alpha=0.25, transform=ax.get_xaxis_transform())
        ax.set_ylabel(m, fontsize=8)
    axs[-1].set_xlabel("Time (seconds from start of test set)")
    fig.suptitle(f"Anomaly scores on test set {t+1} (red = labeled attack)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"fig_score_timeline_test{t+1}.png"), dpi=200)
    plt.close(fig)
print("\nFigures saved in", FIG)
print("Tables saved: results_table.csv, stats_table.csv in", RES)
