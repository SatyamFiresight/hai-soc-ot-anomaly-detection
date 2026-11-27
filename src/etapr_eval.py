import os, numpy as np, pandas as pd
import faster_etapr
from common import RES, load_all, segments
GAP = 10
BUDGETS = [0.5, 1.0]
keep, tr, te, lb = load_all()
HOURS = sum(len(y) for y in lb) / 3600.0
def groups_from_npz(path):
    z = np.load(path)
    print(os.path.basename(path), "keys:", z.files[:8], "...")
    pre = {}
    for k in z.files:
        if "_test" in k:
            p, t = k.rsplit("_test", 1)
            pre.setdefault(p, {})[int(t)] = z[k]
    return [np.mean([pre[p][i] for p in pre], axis=0) for i in (1, 2)]
models = {
    "Z-score baseline": [np.load(os.path.join(RES, f"baseline_scores_test{i}.npy")) for i in (1, 2)],
    "Isolation Forest": groups_from_npz(os.path.join(RES, "iforest_scores.npz")),
    "LSTM autoencoder": groups_from_npz(os.path.join(RES, "lstm_scores.npz")),
}
def merge(pred):
    out = np.zeros(len(pred), dtype=np.int8)
    cur = None
    for s, e in segments(pred > 0):
        if cur and s - cur[1] <= GAP:
            cur[1] = e
        else:
            if cur: out[cur[0]:cur[1]] = 1
            cur = [s, e]
    if cur: out[cur[0]:cur[1]] = 1
    return out
def fa_events(m, y):
    return sum(1 for s, e in segments(m > 0) if y[s:e].sum() == 0)
rows = []
for name, SC in models.items():
    allsc = np.concatenate(SC)
    cand = np.unique(np.quantile(allsc, np.linspace(0.9, 0.99999, 300)))
    for b in BUDGETS:
        thr = float(cand[-1])
        for c in cand:
            if sum(fa_events(merge(SC[t] > c), lb[t]) for t in (0, 1)) / HOURS <= b:
                thr = float(c); break
        yh = np.concatenate([merge(SC[t] > thr) for t in (0, 1)])
        y = np.concatenate(lb).astype(int)
        r = faster_etapr.evaluate_from_preds(y_hat=yh, y=y, theta_p=0.5, theta_r=0.1)
        rows.append(dict(model=name, budget_FA_per_h=b, eTaP=r["eta/precision"], eTaR=r["eta/recall"], eTaF1=r["eta/f1"],
                         detected=int(r["eta/detected_anomalies"]), anomalies=int(r["eta/anomalies"]),
                         point_F1=r["point/f1"], point_adjust_F1=r["point_adjust/f1"]))
df = pd.DataFrame(rows).round(3)
df.to_csv(os.path.join(RES, "etapr_results.csv"), index=False)
txt = df.to_string(index=False)
print("\n=== eTaPR (theta_p=0.5, theta_r=0.1), test1+test2 combined, gap-merge 10 s ===")
print(txt)
open(os.path.join(RES, "etapr_summary.txt"), "w", encoding="utf-8").write(txt)
