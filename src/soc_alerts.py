import os, glob, json
import numpy as np, pandas as pd
import torch, torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view as swv
from common import BASE, RES, load_all, segments
W, BUDGET, GAP = 30, 0.5, 10
SEV_TIERS = [(3.0, "High"), (1.5, "Medium"), (0.0, "Low")]   # peak score / threshold
keep, tr, te, lb = load_all()
trc = np.concatenate(tr)
mu = trc.mean(0)
sd = trc.std(0) + 1e-6
def prep(X):
    return np.clip((X - mu) / sd, -10, 10).astype(np.float32)
Tr = [prep(x) for x in tr]
Te = [prep(x) for x in te]
F = Tr[0].shape[1]
TS = [pd.read_csv(os.path.join(BASE, f"hai-test{i}.csv"), usecols=["timestamp"])["timestamp"].astype(str).values for i in (1, 2)]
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
models = []
for p in sorted(glob.glob(os.path.join(RES, "lstm_ae_seed*.pt"))):
    m = AE(F)
    m.load_state_dict(torch.load(p, map_location="cpu"))
    m.eval()
    models.append(m)
print("LSTM models loaded:", len(models))
def feat_err(X, ends, bs=1024):
    """mean per-feature squared reconstruction error over windows ending at rows `ends`, averaged over models"""
    sw = swv(X, W, axis=0)
    tot = np.zeros(F)
    n = 0
    for i in range(0, len(ends), bs):
        idx = ends[i:i + bs] - (W - 1)
        xb = torch.from_numpy(np.ascontiguousarray(sw[idx].transpose(0, 2, 1)))
        with torch.no_grad():
            e = np.mean([((m(xb) - xb) ** 2).mean(1).numpy() for m in models], axis=0)
        tot += e.sum(0)
        n += len(idx)
    return tot / max(n, 1)
# baseline per-sensor error on normal training windows (to rank sensors by *excess* error)
base = np.zeros(F)
cnt = 0
for X in Tr:
    ends = np.arange(W - 1, len(X), 25)
    base += feat_err(X, ends) * len(ends)
    cnt += len(ends)
base = np.maximum(base / cnt, 1e-6)
# ensemble LSTM scores (same as used for the earlier analysis)
z = np.load(os.path.join(RES, "lstm_scores.npz"))
seeds = sorted({k.split("_")[0] for k in z.files})
SC = [np.mean([z[f"{s}_test{i}"] for s in seeds], axis=0) for i in (1, 2)]
def fa_events(pred, y, gap=GAP):
    merged = []
    for s, e in segments(pred > 0):
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return sum(1 for s, e in merged if y[s:e].sum() == 0)
HOURS = sum(len(y) for y in lb) / 3600.0
allsc = np.concatenate(SC)
cand = np.unique(np.quantile(allsc, np.linspace(0.9, 0.99999, 300)))
thr = float(cand[-1])
for c in cand:
    if sum(fa_events(SC[t] > c, lb[t]) for t in (0, 1)) / HOURS <= BUDGET:
        thr = float(c)
        break
print(f"Alert budget {BUDGET}/h -> LSTM threshold {thr:.4f}")
att = pd.read_csv(os.path.join(RES, "attack_detection_table.csv"))
LOOP_TAGS = {
    "P1-PC": {"P1_B2016", "P1_PIT01", "P1_FIT01", "P1_FT01", "P1_PCV01D", "P1_PCV01Z"},
    "P1-FC": {"P1_B3005", "P1_FT03", "P1_FT03Z", "P1_FCV03D", "P1_FCV03Z"},
    "P1-LC": {"P1_B3004", "P1_LIT01", "P1_LCV01D", "P1_LCV01Z"},
    "P1-TC": {"P1_B4002", "P1_FCV01D", "P1_FCV01Z", "P1_TIT01"},
    "P1-CC": {"P1_PP04", "P1_PP04SP", "P1_PP04_SP", "P1_TIT03"},
    "P2-SC": {"P2_AutoSD", "P2_SIT01", "P2_SCO", "P2_ManualSD", "P2_SD01"},
    "P2-TC": {"P2_VTR01", "P2_VTR02", "P2_RTR"},
    "P3-LC": {"P3_LCP01D", "P3_LCV01D", "P3_LIT01"},
}
AREA = {"P1": "P1 Boiler", "P2": "P2 Turbine", "P3": "P3 Water treatment", "P4": "P4 HIL simulation"}
def area_of(tag):
    if tag.startswith("x10"):
        return "P1 Boiler (DCS point)"
    return AREA.get(tag.split("_")[0], "Other")
def severity(ratio):
    for lim, name in SEV_TIERS:
        if ratio >= lim:
            return name
alerts = []
for t in (0, 1):
    merged = []
    for s, e in segments(SC[t] > thr):
        if merged and s - merged[-1][1] <= GAP:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    arow = att[att.test == t + 1]
    for s, e in merged:
        peak = float(SC[t][s:e].max())
        ratio = peak / thr
        lo = max(s, W - 1)
        ends = np.arange(lo, max(e, lo + 1), max(1, (e - lo) // 200))
        err = feat_err(Te[t], ends)
        excess = err / base
        top = np.argsort(-excess)[:3]
        top_tags = [keep[i] for i in top]
        ov = arow[(arow.start < e) & (arow.end > s)]
        tp = len(ov) > 0
        rec = dict(alert_id=f"ALR-{len(alerts)+1:03d}", test=t + 1, start_time=TS[t][s], start_row=int(s), duration_s=int(e - s),
                   peak_ratio=round(ratio, 2), severity=severity(ratio), top_sensors=" | ".join(top_tags),
                   process_area=area_of(top_tags[0]), verdict="True positive" if tp else "False positive",
                   attack_id="", attack_targets="", mitre="", delay_s="", process_hit="", loop_hit="")
        if tp:
            a = ov.iloc[0]
            rec.update(attack_id=" + ".join(ov.attack), attack_targets=" || ".join(ov.targets), mitre=" || ".join(ov.mitre),
                       delay_s=int(max(s - a.start, 0)))
            internal = bool(ov.internal.all())
            if not internal:
                procs = set("+".join(ov.processes).split("+"))
                loops = set()
                for tg in " + ".join(ov.targets).split(" + "):
                    loops.add("-".join(tg.split("-")[:2]))
                tags = set().union(*[LOOP_TAGS.get(l, set()) for l in loops])
                rec["process_hit"] = any(x.split("_")[0] in procs for x in top_tags if not x.startswith("x10"))
                rec["loop_hit"] = any(x in tags for x in top_tags)
        alerts.append(rec)
df = pd.DataFrame(alerts)
df.to_csv(os.path.join(RES, "soc_alerts.csv"), index=False)
with open(os.path.join(RES, "soc_alerts.json"), "w") as f:
    json.dump(json.loads(df.to_json(orient="records")), f, indent=1)
raw_sec = int(sum((SC[t] > thr).sum() for t in (0, 1)))
tpn = int((df.verdict == "True positive").sum())
lines = []
def log(s=""):
    print(s)
    lines.append(s)
log(f"\n=== SOC alert summary (LSTM autoencoder, budget {BUDGET} false-alarm events/hour) ===")
log(f"Raw anomalous seconds: {raw_sec}  ->  grouped into {len(df)} alerts (compression x{raw_sec/max(len(df),1):.0f})")
log(f"True-positive alerts: {tpn}   False-positive alerts: {len(df)-tpn}   Alert precision: {tpn/max(len(df),1):.2f}")
tpd = df[df.verdict == "True positive"]
if len(tpd):
    d = pd.to_numeric(tpd.delay_s, errors="coerce")
    log(f"Detection delay after attack start (TP alerts): median {d.median():.0f}s, max {d.max():.0f}s")
    ph = tpd.process_hit.replace("", np.nan).dropna().astype(bool)
    lh = tpd.loop_hit.replace("", np.nan).dropna().astype(bool)
    log(f"Localization (top-3 sensors) on {len(ph)} non-internal TP alerts: process area hit {ph.sum()}/{len(ph)}, control-loop hit {lh.sum()}/{len(lh)}")
log("\nSeverity tier vs outcome (peak score / threshold: High>=3, Medium>=1.5, Low<1.5):")
log(pd.crosstab(df.severity, df.verdict).to_string())
log("\nFirst 15 alerts:")
log(df[["alert_id", "test", "start_time", "duration_s", "severity", "process_area", "verdict", "attack_id", "top_sensors"]].head(15).to_string(index=False))
with open(os.path.join(RES, "soc_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\nSaved: soc_alerts.csv, soc_alerts.json, soc_summary.txt in", RES)
