import os, numpy as np, pandas as pd
from common import load_all, RES
D22 = r"D:\major_project\data\archive\hai-22.04"
keep, tr, te, lb = load_all()
hdr = list(pd.read_csv(os.path.join(D22, "test1.csv"), nrows=1).columns)
common = [c for c in keep if c in hdr]
idx = [keep.index(c) for c in common]
tr = [x[:, idx] for x in tr]
Te = [np.nan_to_num(pd.read_csv(os.path.join(D22, f"test{i}.csv"))[common].to_numpy(np.float32)) for i in (1, 2, 3, 4)]
mu = np.concatenate(tr).mean(0); sd = np.concatenate(tr).std(0) + 1e-6
def smooth(a, w=10): return pd.Series(a).rolling(w, min_periods=1).median().to_numpy()
def zs(X, k=3):
    z = np.abs((X - mu) / sd)
    return smooth(np.partition(z, -k, axis=1)[:, -k:].mean(axis=1))
Z_tr = np.concatenate([zs(x) for x in tr]); Z_te = [zs(x) for x in Te]
c = np.load(os.path.join(RES, "cross_lstm_scores.npz"))
L_tr = c["train"]; L_te = [c[f"test{i}"] for i in (1, 2, 3, 4)]
print("Fraction of test time with alarm ON (threshold from train quantile)")
for name, a, b in (("Z-score", Z_tr, Z_te), ("LSTM AE", L_tr, L_te)):
    for q in (0.99, 0.999):
        thr = np.quantile(a, q)
        print(f"{name} q={q}:", [f"{(s > thr).mean()*100:.0f}%" for s in b], "| train alarm-on 0 by design ~", f"{(1-q)*100:.1f}%")
