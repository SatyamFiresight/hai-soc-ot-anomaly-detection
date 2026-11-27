import os, time
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score
from common import load_all, evaluate, RES
W = 30
SEEDS = [0, 1, 2, 3, 4]
QS = (0.99, 0.999)
keep, tr, te, lb = load_all()
trc = np.concatenate(tr)
mu = trc.mean(0)
sd = trc.std(0) + 1e-6
def feats(X):
    Z = (X - mu) / sd
    df = pd.DataFrame(Z)
    m = df.rolling(W, min_periods=1).mean().to_numpy()
    s = df.rolling(W, min_periods=1).std().fillna(0).to_numpy()
    return np.hstack([Z, m, s]).astype(np.float32)
def smooth(a, win=10):
    return pd.Series(a).rolling(win, min_periods=1).median().to_numpy()
Ftr = [feats(x) for x in tr]
Fte = [feats(x) for x in te]
Ftrc = np.concatenate(Ftr)
print("feature matrix:", Ftrc.shape)
all_scores, rows = {}, []
for seed in SEEDS:
    t0 = time.time()
    m = IsolationForest(n_estimators=200, max_samples=1024, random_state=seed, n_jobs=-1).fit(Ftrc)
    trs = np.concatenate([smooth(-m.score_samples(f)) for f in Ftr])
    tes = [smooth(-m.score_samples(f)) for f in Fte]
    for i, s in enumerate(tes, 1):
        all_scores[f"seed{seed}_test{i}"] = s.astype(np.float32)
    for q in QS:
        thr = float(np.quantile(trs, q))
        for i, (s, y) in enumerate(zip(tes, lb), 1):
            r = evaluate(s > thr, y)
            r.update(seed=seed, q=q, test=i)
            rows.append(r)
    for i, (s, y) in enumerate(zip(tes, lb), 1):
        rows.append(dict(seed=seed, q="auc", test=i, roc_auc=roc_auc_score(y, s), avg_precision=average_precision_score(y, s)))
    print(f"seed {seed} done in {time.time()-t0:.0f}s")
df = pd.DataFrame(rows)
np.savez_compressed(os.path.join(RES, "iforest_scores.npz"), **all_scores)
df.to_csv(os.path.join(RES, "iforest_all_runs.csv"), index=False)
cols = ["point_precision", "point_recall", "point_f1", "event_recall", "false_alarms_per_hour"]
thr_df = df[df.q != "auc"].copy()
print("\n=== Isolation Forest, mean +/- std over 5 seeds ===")
for (q, t), g in thr_df.groupby(["q", "test"]):
    print(f"q={q} test{t}: " + " | ".join(f"{c}={g[c].astype(float).mean():.3f}+/-{g[c].astype(float).std():.3f}" for c in cols))
auc = df[df.q == "auc"]
for t, g in auc.groupby("test"):
    print(f"AUC test{t}: ROC-AUC={g.roc_auc.astype(float).mean():.4f}+/-{g.roc_auc.astype(float).std():.4f}  AP={g.avg_precision.astype(float).mean():.4f}+/-{g.avg_precision.astype(float).std():.4f}")
print("\nSaved results in", RES)
