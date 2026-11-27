import os, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BASE = r"D:\major_project\data\archive\hai-23.05"
OUT = r"D:\major_project\explore_report.txt"
FIG = r"D:\major_project\figures"
os.makedirs(FIG, exist_ok=True)
lines = []
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)
def sniff(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        head = f.readline()
    for sep in [";", ",", "\t"]:
        if head.count(sep) >= 2:
            return sep
    return ","
def load(path):
    return pd.read_csv(path, sep=sniff(path), low_memory=False)
def runs(mask):
    m = np.asarray(mask, dtype=int)
    d = np.diff(np.r_[0, m, 0])
    st = np.where(d == 1)[0]
    en = np.where(d == -1)[0]
    return list(zip(st, en))
log("=== HAI 23.05 exploration ===")
data = {}
for p in sorted(glob.glob(os.path.join(BASE, "*.csv"))):
    n = os.path.basename(p)
    df = load(p)
    data[n] = df
    log(f"\n[{n}] sep='{sniff(p)}' shape={df.shape}")
    log("  first cols:", list(df.columns[:6]), "... last cols:", list(df.columns[-4:]))
    log("  NaN cells:", int(df.isna().sum().sum()))
    if n.startswith("hai-"):
        c0 = df.columns[0]
        t = pd.to_datetime(df[c0], errors="coerce")
        if t.notna().mean() > 0.9:
            dt = t.diff().dt.total_seconds().median()
            log(f"  time: {t.iloc[0]} -> {t.iloc[-1]} | median step {dt}s | hours {len(df)*dt/3600:.1f}")
    if n.startswith("label"):
        log("  head:\n" + df.head(3).to_string())
tr = [k for k in data if k.startswith("hai-train")]
if tr:
    cat = pd.concat([data[k] for k in tr], ignore_index=True)
    num = cat.select_dtypes("number")
    const = [c for c in num.columns if num[c].nunique() <= 1]
    log(f"\nTRAIN total rows {len(cat)}, numeric sensors {num.shape[1]}, constant sensors {len(const)}")
    log("  constant sensors:", const[:30])
for i in (1, 2):
    tn, ln = f"hai-test{i}.csv", f"label-test{i}.csv"
    if tn in data and ln in data:
        te, lb = data[tn], data[ln]
        lcol = [c for c in lb.columns if "label" in c.lower() or "attack" in c.lower()]
        lcol = lcol[-1] if lcol else lb.columns[-1]
        y = pd.to_numeric(lb[lcol], errors="coerce").fillna(0).astype(int).values
        log(f"\nTEST{i}: rows {len(te)}, label rows {len(y)}, label col '{lcol}', length match={len(te)==len(y)}")
        log(f"  attack rows {int(y.sum())} ({100*y.mean():.2f}%)")
        rs = runs(y > 0)
        d = [e - s for s, e in rs]
        if d:
            log(f"  attack windows {len(rs)} | length sec min/median/max = {min(d)}/{int(np.median(d))}/{max(d)}")
        fig, ax = plt.subplots(figsize=(10, 2))
        ax.fill_between(range(len(y)), y, step="pre", color="tab:red")
        ax.set_title(f"HAI 23.05 test{i}: attack label timeline")
        ax.set_xlabel("row (seconds)")
        ax.set_yticks([0, 1])
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"label_timeline_test{i}.png"), dpi=150)
        plt.close(fig)
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\nSaved:", OUT)
