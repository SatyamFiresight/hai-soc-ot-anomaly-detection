import os, time, copy
import numpy as np, pandas as pd
import torch, torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view as swv
from sklearn.metrics import roc_auc_score, average_precision_score
import faster_etapr
from common import load_all, evaluate, segments, RES
WINS = [10, 60]
SEEDS = [0, 1, 2]
EPOCHS, PATIENCE, BATCH, STRIDE = 8, 2, 256, 5
BUDGETS, GAP = [0.5, 1.0], 10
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
def raw_scores(model, X, W, bs=2048):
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
def train_window(W):
    out_path = os.path.join(RES, f"lstm_w{W}_scores.npz")
    if os.path.exists(out_path):
        print(f"W={W}: scores already exist, skipping training")
        return
    train_w = np.concatenate([np.ascontiguousarray(swv(x, W, axis=0)[::STRIDE].transpose(0, 2, 1)) for x in Tr])
    print(f"W={W}: train windows {train_w.shape}", flush=True)
    scores = {}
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
            print(f"W={W} seed {seed} epoch {ep+1}: train {tot/cnt:.4f} | val {vl:.4f} | {time.time()-t0:.0f}s", flush=True)
            if vl < best - 1e-5:
                best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    print("early stop")
                    break
        model.load_state_dict(best_state)
        torch.save(best_state, os.path.join(RES, f"lstm_w{W}_seed{seed}.pt"))
        for i, x in enumerate(Te, 1):
            scores[f"seed{seed}_test{i}"] = smooth(raw_scores(model, x, W)).astype(np.float32)
        print(f"W={W} seed {seed} finished in {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(out_path, **scores)
for W in WINS:
    train_window(W)
# ---------- evaluation at same alert budgets ----------
def ens(path):
    z = np.load(path)
    pre = {}
    for k in z.files:
        p, t = k.rsplit("_test", 1)
        pre.setdefault(p, {})[int(t)] = z[k]
    return [np.mean([pre[p][i] for p in pre], axis=0) for i in (1, 2)]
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
HOURS = sum(len(y) for y in lb) / 3600.0
paths = {10: "lstm_w10_scores.npz", 30: "lstm_scores.npz", 60: "lstm_w60_scores.npz"}
rows = []
for W, p in paths.items():
    SC = ens(os.path.join(RES, p))
    allsc = np.concatenate(SC)
    yall = np.concatenate(lb).astype(int)
    auc = roc_auc_score(yall, allsc)
    ap = average_precision_score(yall, allsc)
    cand = np.unique(np.quantile(allsc, np.linspace(0.9, 0.99999, 300)))
    for b in BUDGETS:
        thr = float(cand[-1])
        for c in cand:
            if sum(fa_events(merge(SC[t] > c), lb[t]) for t in (0, 1)) / HOURS <= b:
                thr = float(c); break
        yh = np.concatenate([merge(SC[t] > thr) for t in (0, 1)])
        r = faster_etapr.evaluate_from_preds(y_hat=yh, y=yall, theta_p=0.5, theta_r=0.1)
        ev = [evaluate(SC[t] > thr, lb[t]) for t in (0, 1)]
        det = sum(e["attacks_detected"] for e in ev)
        rows.append(dict(window_s=W, budget_FA_per_h=b, ROC_AUC=auc, AP=ap, eTaP=r["eta/precision"], eTaR=r["eta/recall"],
                         eTaF1=r["eta/f1"], eta_detected=int(r["eta/detected_anomalies"]), overlap_detected=det))
df = pd.DataFrame(rows).round(3)
df.to_csv(os.path.join(RES, "window_ablation.csv"), index=False)
txt = df.to_string(index=False)
print("\n=== Window-size ablation (LSTM AE, 3-seed ensemble, test1+test2) ===")
print(txt)
open(os.path.join(RES, "window_ablation.txt"), "w", encoding="utf-8").write(txt)
