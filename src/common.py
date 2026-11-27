import os
import numpy as np, pandas as pd
BASE = r"D:\major_project\data\archive\hai-23.05"
RES = r"D:\major_project\results"
os.makedirs(RES, exist_ok=True)
def load_all():
    tr = [pd.read_csv(os.path.join(BASE, f"hai-train{i}.csv")) for i in (1, 2, 3, 4)]
    te = [pd.read_csv(os.path.join(BASE, f"hai-test{i}.csv")) for i in (1, 2)]
    lb = [pd.read_csv(os.path.join(BASE, f"label-test{i}.csv"))["label"].astype(int).values for i in (1, 2)]
    feats = [c for c in tr[0].columns if c != "timestamp"]
    cat = pd.concat(tr, ignore_index=True)
    keep = [c for c in feats if cat[c].nunique() > 1]
    tr = [d[keep].to_numpy(np.float32) for d in tr]
    te = [d[keep].to_numpy(np.float32) for d in te]
    return keep, tr, te, lb
def segments(mask):
    m = np.asarray(mask, dtype=int)
    d = np.diff(np.r_[0, m, 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
def evaluate(pred, y, merge_gap=10):
    pred = np.asarray(pred).astype(int)
    y = np.asarray(y).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    atk = segments(y > 0)
    det, delays = 0, []
    for s, e in atk:
        hit = np.where(pred[s:e] > 0)[0]
        if len(hit):
            det += 1
            delays.append(int(hit[0]))
    merged = []
    for s, e in segments(pred > 0):
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    fa = sum(1 for s, e in merged if y[s:e].sum() == 0)
    hours = len(y) / 3600.0
    return {
        "point_precision": round(p, 4), "point_recall": round(r, 4), "point_f1": round(f1, 4),
        "attacks_total": len(atk), "attacks_detected": det,
        "event_recall": round(det / max(len(atk), 1), 4),
        "median_delay_s": float(np.median(delays)) if delays else None,
        "false_alarm_events": fa, "false_alarms_per_hour": round(fa / hours, 3),
    }
