import os, time, copy
import numpy as np, pandas as pd
import torch, torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view as swv
from sklearn.metrics import roc_auc_score, average_precision_score
from common import load_all, evaluate, RES
W = 30
SEEDS = [0, 1, 2]
QS = (0.99, 0.999)
EPOCHS, PATIENCE, BATCH, STRIDE = 8, 2, 256, 5
torch.set_num_threads(os.cpu_count())
keep, tr, te, lb = load_all()
trc = np.concatenate(tr)
mu = trc.mean(0)
sd = trc.std(0) + 1e-6
def prep(X):
    return np.clip((X - mu) / sd, -10, 10).astype(np.float32)
Tr = [prep(x) for x in tr]
Te = [prep(x) for x in te]
F = Tr[0].shape[1]
train_w = np.concatenate([np.ascontiguousarray(swv(x, W, axis=0)[::STRIDE].transpose(0, 2, 1)) for x in Tr])
print("train windows:", train_w.shape, "| features:", F)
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
def smooth(a, win=10):
    return pd.Series(a).rolling(win, min_periods=1).median().to_numpy()
all_scores, rows = {}, []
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
        tot, cnt = 0.0, 0
        for i in range(0, len(tri), BATCH):
            xb = torch.from_numpy(train_w[tri[i:i + BATCH]])
            opt.zero_grad()
            loss = ((model(xb) - xb) ** 2).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(xb)
            cnt += len(xb)
        model.eval()
        with torch.no_grad():
            vl = sum(((model(va[j:j + 4096]) - va[j:j + 4096]) ** 2).mean().item() * len(va[j:j + 4096]) for j in range(0, len(va), 4096)) / len(va)
        print(f"seed {seed} epoch {ep+1}: train {tot/cnt:.4f} | val {vl:.4f} | {time.time()-t0:.0f}s", flush=True)
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print("early stop")
                break
    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(RES, f"lstm_ae_seed{seed}.pt"))
    trs = np.concatenate([smooth(raw_scores(model, x)) for x in Tr])
    tes = [smooth(raw_scores(model, x)) for x in Te]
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
    print(f"seed {seed} finished in {time.time()-t0:.0f}s", flush=True)
df = pd.DataFrame(rows)
np.savez_compressed(os.path.join(RES, "lstm_scores.npz"), **all_scores)
df.to_csv(os.path.join(RES, "lstm_all_runs.csv"), index=False)
cols = ["point_precision", "point_recall", "point_f1", "event_recall", "false_alarms_per_hour"]
thr_df = df[df.q != "auc"].copy()
print("\n=== LSTM autoencoder, mean +/- std over seeds ===")
for (q, t), g in thr_df.groupby(["q", "test"]):
    print(f"q={q} test{t}: " + " | ".join(f"{c}={g[c].astype(float).mean():.3f}+/-{g[c].astype(float).std():.3f}" for c in cols))
auc = df[df.q == "auc"]
for t, g in auc.groupby("test"):
    print(f"AUC test{t}: ROC-AUC={g.roc_auc.astype(float).mean():.4f}+/-{g.roc_auc.astype(float).std():.4f}  AP={g.avg_precision.astype(float).mean():.4f}+/-{g.avg_precision.astype(float).std():.4f}")
print("\nSaved results in", RES)
