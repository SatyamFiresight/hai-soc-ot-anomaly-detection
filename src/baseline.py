import json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from common import load_all, evaluate, RES
import os
keep, tr, te, lb = load_all()
print("features used:", len(keep))
trc = np.concatenate(tr)
mu = trc.mean(0)
sd = trc.std(0) + 1e-6
def score(X, k=3, win=10):
    z = np.abs((X - mu) / sd)
    top = np.partition(z, -k, axis=1)[:, -k:].mean(axis=1)
    return pd.Series(top).rolling(win, min_periods=1).median().to_numpy()
train_scores = np.concatenate([score(x) for x in tr])
test_scores = [score(x) for x in te]
for i, s in enumerate(test_scores, 1):
    np.save(os.path.join(RES, f"baseline_scores_test{i}.npy"), s)
results = {}
for q in (0.99, 0.999, 0.9999):
    thr = float(np.quantile(train_scores, q))
    print(f"\n=== Threshold = train score quantile {q} (thr={thr:.3f}) ===")
    results[str(q)] = {"thr": thr}
    for i, (s, y) in enumerate(zip(test_scores, lb), 1):
        m = evaluate(s > thr, y)
        results[str(q)][f"test{i}"] = m
        print(f"test{i}:", m)
print("\n=== Threshold-free ===")
results["auc"] = {}
for i, (s, y) in enumerate(zip(test_scores, lb), 1):
    a, ap = roc_auc_score(y, s), average_precision_score(y, s)
    results["auc"][f"test{i}"] = {"roc_auc": round(a, 4), "avg_precision": round(ap, 4)}
    print(f"test{i}: ROC-AUC={a:.4f}  AvgPrecision={ap:.4f}")
with open(os.path.join(RES, "baseline_metrics.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved:", os.path.join(RES, "baseline_metrics.json"))
