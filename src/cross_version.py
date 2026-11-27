import os, time, copy
import numpy as np, pandas as pd
import torch, torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view as swv
from sklearn.metrics import roc_auc_score, average_precision_score
import faster_etapr
from common import load_all, evaluate, segments, RES
D22 = r"D:\major_project\data\archive\hai-22.04"
W, SEEDS = 30, [0, 1, 2]
EPOCHS, PATIENCE, BATCH, STRIDE = 8, 2, 256, 5
BUDGETS, GAP, QS = [0.5, 1.0], 10, (0.99, 0.999)
torch.set_num_threads(os.cpu_count())
keep, tr, te, lb = load_all()
hdr = list(pd.read_csv(os.path.join(D22, "test1.csv"), nrows=1).columns)
common = [c for c in keep if c in hdr]
idx = [keep.index(c) for c in common]
print("23.05 non-constant features:", len(keep), "| common with 22.04:", len(common))
print("dropped (not in 22.04):", [c for c in keep if c not in hdr])
tr = [x[:, idx] for x in tr]
T22 = [pd.read_csv(os.path.join(D22, f"test{i}.csv")) for i in (1, 2, 3, 4)]
Te_raw = [np.nan_to_num(d[common].to_numpy(np.float32)) for d in T22]
Y = [d["Attack"].astype(int).values for d in T22]
HOURS = sum(len(y) for y in Y) / 3600.0
print("22.04 test files: rows", [len(y) for y in Y], "| attack events", [len(segments(y > 0)) for y in Y], "| hours", round(HOURS, 1))
trc = np.concatenate(tr)
mu = trc.mean(0)
sd = trc.std(0) + 1e-6
def prep(X):
    return np.clip((X - mu) / sd, -10, 10).astype(np.float32)
Tr = [prep(x) for x in tr]
Te = [prep(x) for x in Te_raw]
F = Tr[0].shape[1]
def smooth(a, win=10):
    return pd.Series(a).rolling(win, min_periods=1).median().to_numpy()
# ---------- z-score baseline (top-3 mean |z|, rolling median 10) ----------
def zscore(X, k=3):
    z = np.abs((X - mu) / sd)
    return smooth(np.partition(z, -k, axis=1)[:, -k:].mean(axis=1))
Z_tr = np.concatenate([zscore(x) for x in tr])
Z_te = [zscore(x) for x in Te_raw]
# ---------- LSTM autoencoder ----------
class AE(nn.Module):
    def __init__(s, F, H=64, L=16):
        super().__init__()
        s.enc = nn.LSTM(F, H, batch_first=True)
        s.to_lat = nn.Linear(H, L)
        s.from_lat = nn.Linear(L, H)
        s.dec = nn.LSTM(H, H, batch_first=True)
        s.out = nn.Linear(H, F)
    def forward(s, x):
        _, (h, _) = s.enc(x)
        z = s.to_lat(h[-1])
        d = s.from_lat(z).unsqueeze(1).repeat(1, x.size(1), 1)
        o, _ = s.dec(d)
        return s.out(o)
def raw_scores(model, X, bs=2048):
    sw = swv(X, W, axis=0)
    out = np.empty(sw.shape[0], dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, sw.shape[0], bs):
            xb = torch.from_numpy(np.ascontiguousarray(sw[i:i + bs].transpose(0, 2, 1)))
            out[i:i + bs] = ((model(xb) - xb) ** 2).mean((1, 2)).numpy()
    return np.r_[np.full(W - 1, out[0], dtype=np.float32), out]
cache = os.path.join(RES, "cross_lstm_scores.npz")
if os.path.exists(cache):
    zc = np.load(cache)
    L_tr = zc["train"]
    L_te = [zc[f"test{i}"] for i in (1, 2, 3, 4)]
    print("loaded cached LSTM scores")
else:
    train_w = np.concatenate([np.ascontiguousarray(swv(x, W, axis=0)[::STRIDE].transpose(0, 2, 1)) for x in Tr])
    print("train windows:", train_w.shape, flush=True)
    tr_runs, te_runs = [], []
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(train_w))
        nv = len(perm) // 10
        va = torch.from_numpy(train_w[perm[:nv]])
        tri = perm[nv:].copy()
        model = AE(F)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        best, best_state, bad = float("inf"), None, 0
        for ep in range(EPOCHS):
            model.train()
            rng.shuffle(tri)
            for i in range(0, len(tri), BATCH):
                xb = torch.from_numpy(train_w[tri[i:i + BATCH]])
                opt.zero_grad()
                loss = ((model(xb) - xb) ** 2).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                vl = sum(((model(va[j:j + 4096]) - va[j:j + 4096]) ** 2).mean().item() * len(va[j:j + 4096]) for j in range(0, len(va), 4096)) / len(va)
            print(f"seed {seed} epoch {ep+1}: val {vl:.4f} | {time.time()-t0:.0f}s", flush=True)
            if vl < best - 1e-5:
                best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    print("early stop"); break
        model.load_state_dict(best_state)
        torch.save(best_state, os.path.join(RES, f"cross_lstm_seed{seed}.pt"))
        tr_runs.append(np.concatenate([smooth(raw_scores(model, x)) for x in Tr]))
        te_runs.append([smooth(raw_scores(model, x)) for x in Te])
        print(f"seed {seed} finished in {time.time()-t0:.0f}s", flush=True)
    L_tr = np.mean(tr_runs, axis=0)
    L_te = [np.mean([r[i] for r in te_runs], axis=0) for i in range(4)]
    np.savez_compressed(cache, train=L_tr, **{f"test{i+1}": s for i, s in enumerate(L_te)})
# ---------- evaluation ----------
yall = np.concatenate(Y)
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
for name, trs, tes in (("Z-score baseline", Z_tr, Z_te), ("LSTM autoencoder", L_tr, L_te)):
    allsc = np.concatenate(tes)
    auc, ap = roc_auc_score(yall, allsc), average_precision_score(yall, allsc)
    for q in QS:
        thr = float(np.quantile(trs, q))
        ev = [evaluate(s > thr, y) for s, y in zip(tes, Y)]
        det = sum(e["attacks_detected"] for e in ev)
        tot = sum(e["attacks_total"] for e in ev)
        fa = sum(e["false_alarm_events"] for e in ev)
        rows.append(dict(model=name, threshold=f"train q={q}", ROC_AUC=auc, AP=ap, detected=f"{det}/{tot}",
                         FA_per_hour=fa / HOURS, eTaP=None, eTaR=None, eTaF1=None))
    cand = np.unique(np.quantile(allsc, np.linspace(0.9, 0.99999, 300)))
    for b in BUDGETS:
        thr = float(cand[-1])
        for c in cand:
            if sum(fa_events(merge(s > c), y) for s, y in zip(tes, Y)) / HOURS <= b:
                thr = float(c); break
        yh = np.concatenate([merge(s > thr) for s in tes])
        r = faster_etapr.evaluate_from_preds(y_hat=yh, y=yall, theta_p=0.5, theta_r=0.1)
        ev = [evaluate(s > thr, y) for s, y in zip(tes, Y)]
        det = sum(e["attacks_detected"] for e in ev)
        tot = sum(e["attacks_total"] for e in ev)
        rows.append(dict(model=name, threshold=f"budget {b}/h", ROC_AUC=auc, AP=ap, detected=f"{det}/{tot}",
                         FA_per_hour=sum(fa_events(merge(s > thr), y) for s, y in zip(tes, Y)) / HOURS,
                         eTaP=r["eta/precision"], eTaR=r["eta/recall"], eTaF1=r["eta/f1"]))
df = pd.DataFrame(rows)
df = df.round(3)
df.to_csv(os.path.join(RES, "cross_version_results.csv"), index=False)
txt = df.to_string(index=False)
print("\n=== Cross-version: train HAI 23.05 -> test HAI 22.04 (common sensors) ===")
print(txt)
open(os.path.join(RES, "cross_version_summary.txt"), "w", encoding="utf-8").write(txt)
