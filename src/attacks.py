import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import BASE, RES, segments
FIG = os.path.join(os.path.dirname(RES), "figures")
os.makedirs(FIG, exist_ok=True)
# Attack timetable from the HAI technical manual (v4.0, HAI/HAIEnd 23.05 section).
# (attack id, doc duration in sec, [target strings])
T1 = [("A101",237,["P1-PC-SP1"]),("A102",198,["P1-PC-SP1PV1"]),("A103",156,["P1-PC-CO1"]),("A104",164,["P1-PC-CO1PV1"]),
      ("A105",161,["P1-PC-CO1-ST"]),("A106",197,["P1-PC-SP1PV1PV2"]),("A107",604,["P1-PC-SP1-LT"]),("A108",96,["P1-FC-SP1"]),
      ("A109",130,["P1-FC-SP1PV1"]),("A110",55,["P1-FC-CO1"]),("A111",131,["P1-FC-CO1PV1"]),("A112",78,["P1-FC-CO1-ST"]),
      ("A113",133,["P1-FC-SP1PV1PV2"]),("A114",627,["P1-FC-SP1-LT"])]
T2 = [("A201",132,["P1-LC-SP1"]),("A202",131,["P1-LC-SP1PV1"]),("A203",68,["P1-LC-CO1"]),("A204",122,["P1-LC-CO1PV1"]),
      ("A205",85,["P1-LC-CO1-ST"]),("A206",196,["P1-PC-SP1PV1PV2"]),("A207",614,["P1-LC-CO1-LT"]),("A208",133,["P1-LC-CO1PV1PV2"]),
      ("A209",85,["P1-CC-CO1"]),("A210",88,["P1-CC-CO1"]),("A211",204,["P1-CC-CO1PV1"]),("A212",127,["P1-CC-CO1-ST"]),
      ("A213",539,["P1-CC-SP1-LT"]),("A214",61,["P1-TC-CO1"]),("A215",147,["P1-TC-CO1PV1"]),("A216",95,["P1-TC-CO1-ST"]),
      ("A217",505,["P1-TC-SP1-LT"]),("A218",214,["P1-PC-CO1-ST"]),("A219",131,["P1-FC-CO1-ST"]),
      ("A220",131,["P1-LC-CO-AVALGEN"]),("A221",82,["P1-HC-SP-LOWMON"]),("A222",211,["P1-PC-CO-AVALGEN"]),("A223",79,["P1-CC-CO-FUNCTION"]),
      ("A224",107,["P1-LC-SP1","P2-SC-SP1"]),("A225",60,["P1-LC-CO1","P2-TC-SP1"]),("A226",118,["P1-PC-CO1","P1-FC-CO1"]),
      ("A227",132,["P1-FC-SP1PV1","P1-LC-SP1"]),("A228",155,["P1-PC-CO1PV1","P2-SC-CO1PV1"]),("A229",115,["P1-TC-SP1","P1-PC-SP1"]),
      ("A230",154,["P1-TC-CO1","P1-PC-SP1PV1"]),("A231",95,["P1-FC-SP1","P3-LC-CO1"]),("A232",153,["P1-TC-SP1","P2-SC-SP1PV1"]),
      ("A233",2051,["P1-LC-CO1PV1-LT","P2-TC-SP2-LT"]),("A234",529,["P1-CC-SP1-LT"]),
      ("A235",86,["P1-TC-PV_FUNCTION1"]),("A236",119,["P1-TC-PV_FUNCTION2"]),("A237",189,["P1-PC-CO_FUNCTION"]),("A238",122,["P1-LC-CO_FUNCTION"])]
INTERNAL_IDS = {"A220","A221","A222","A223","A235","A236","A237","A238"}
META = [(1, *a) for a in T1] + [(2, *a) for a in T2]
TECH = {"T0836": "Modify Parameter", "T0831": "Manipulation of Control", "T0832": "Manipulation of View",
        "T1692.002": "Unauthorized Message: Reporting Message", "T0838": "Modify Alarm Settings"}
def flags(aid, targets):
    internal = aid in INTERNAL_IDS
    toks = [t.split("-", 2)[2] if t.count("-") >= 2 else t for t in targets]
    sp = (not internal) and any(t.startswith("SP") for t in toks)
    cv = (not internal) and any(t.startswith("CO") for t in toks)
    pv = (not internal) and any("PV" in t for t in toks)
    st = any(t.endswith("-ST") for t in toks)
    lt = any(t.endswith("-LT") for t in toks)
    procs = sorted({t.split("-")[0] for t in targets})
    techs = []
    if sp: techs += ["T0836", "T0832"]
    if cv: techs += ["T0831"]
    if pv: techs += ["T1692.002"]
    if internal: techs += ["T0838"] if aid == "A221" else ["T0836"]
    techs = list(dict.fromkeys(techs))
    return internal, sp, cv, pv, st, lt, procs, techs
# ---- load labels and scores ----
Y = [pd.read_csv(os.path.join(BASE, f"label-test{i}.csv"))["label"].astype(int).values for i in (1, 2)]
WIN = [segments(y > 0) for y in Y]
assert [len(w) for w in WIN] == [14, 38], f"unexpected number of attack windows: {[len(w) for w in WIN]}"
def ens(path):
    z = np.load(path)
    seeds = sorted({k.split("_")[0] for k in z.files})
    return [np.mean([z[f"{s}_test{i}"] for s in seeds], axis=0) for i in (1, 2)]
S = {"Threshold baseline": [np.load(os.path.join(RES, f"baseline_scores_test{i}.npy")) for i in (1, 2)],
     "Isolation Forest": ens(os.path.join(RES, "iforest_scores.npz")),
     "LSTM autoencoder": ens(os.path.join(RES, "lstm_scores.npz"))}
# ---- alignment check: label window length vs documented duration ----
bad = 0
rows = []
k = {1: 0, 2: 0}
for t, aid, dur, targets in META:
    s, e = WIN[t - 1][k[t]]
    k[t] += 1
    if abs((e - s) - dur) > 2:
        bad += 1
        print(f"  mismatch: {aid} label {e-s}s vs doc {dur}s")
    internal, sp, cv, pv, st, lt, procs, techs = flags(aid, targets)
    rows.append(dict(attack=aid, test=t, start=int(s), end=int(e), label_sec=int(e - s), doc_sec=dur, targets=" + ".join(targets),
                     processes="+".join(procs), internal=internal, setpoint=sp, control_var=cv, sensor_spoof=pv, short_term=st, long_term=lt,
                     multi_process=len(procs) > 1, mitre="; ".join(f"{x} {TECH[x]}" for x in techs), techs=techs))
print(f"Alignment check: {len(rows) - bad}/{len(rows)} attack windows match the documented duration (+/-2 s)")
meta = pd.DataFrame(rows)
# ---- alert-budget operating points ----
def fa_events(pred, y, gap=10):
    merged = []
    for s, e in segments(pred > 0):
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return sum(1 for s, e in merged if y[s:e].sum() == 0)
HOURS = sum(len(y) for y in Y) / 3600.0
BUDGETS = (0.5, 1.0)   # false alarm events per hour the SOC can tolerate
thr = {}
for m in S:
    allsc = np.concatenate(S[m])
    cand = np.unique(np.quantile(allsc, np.linspace(0.9, 0.99999, 300)))
    rates = [sum(fa_events(S[m][t] > c, Y[t]) for t in (0, 1)) / HOURS for c in cand]
    for b in BUDGETS:
        ok = [c for c, r in zip(cand, rates) if r <= b]
        thr[(m, b)] = float(ok[0]) if ok else float(cand[-1])
for (m, b), v in thr.items():
    print(f"{m} | budget {b}/h -> threshold {v:.4f}")
for m in S:
    for b in BUDGETS:
        det = []
        for _, r in meta.iterrows():
            sc = S[m][r.test - 1][r.start:r.end]
            det.append(bool((sc > thr[(m, b)]).any()))
        meta[f"{m}|{b}"] = det
# ---- summaries ----
def frac(mask, col):
    n = int(mask.sum())
    return f"{int(meta.loc[mask, col].sum())}/{n}" if n else "-"
cats = [("All attacks", meta.attack.notna()), ("Setpoint attacks (SP)", meta.setpoint & ~meta.control_var),
        ("Control-variable attacks (CV)", meta.control_var & ~meta.setpoint), ("With sensor spoofing (PV)", meta.sensor_spoof),
        ("Short-term (ST)", meta.short_term), ("Long-term (LT)", meta.long_term), ("Internal logic (AE)", meta.internal),
        ("Multi-process combos", meta.multi_process), ("Test set 1", meta.test == 1), ("Test set 2", meta.test == 2)]
out = []
for b in BUDGETS:
    print(f"\n=== Attacks detected at alert budget {b} false-alarm events/hour ===")
    print(f"{'Category':34s}" + "".join(f"{m:>22s}" for m in S))
    for name, mask in cats:
        line = f"{name:34s}" + "".join(f"{frac(mask, f'{m}|{b}'):>22s}" for m in S)
        print(line)
        out.append(dict(budget=b, category=name, **{m: frac(mask, f"{m}|{b}") for m in S}))
pd.DataFrame(out).to_csv(os.path.join(RES, "detection_by_category.csv"), index=False)
print("\n=== Detection by MITRE ATT&CK for ICS technique (draft mapping), budget 0.5/h ===")
trows = []
for tid, name in TECH.items():
    mask = meta.techs.apply(lambda x: tid in x)
    trows.append(dict(technique=f"{tid} {name}", attacks=int(mask.sum()), **{m: frac(mask, f"{m}|0.5") for m in S}))
tt = pd.DataFrame(trows)
print(tt.to_string(index=False))
tt.to_csv(os.path.join(RES, "detection_by_mitre.csv"), index=False)
missed = meta[~meta["LSTM autoencoder|0.5"]]
print(f"\n=== Attacks missed by LSTM autoencoder at 0.5/h: {len(missed)} of {len(meta)} ===")
print(missed[["attack", "test", "targets", "doc_sec"]].to_string(index=False))
meta.drop(columns=["techs"]).to_csv(os.path.join(RES, "attack_detection_table.csv"), index=False)
# ---- figure ----
plt.rcParams.update({"font.family": "serif", "font.size": 9})
names = [c[0] for c in cats[:8]]
COL = {"Threshold baseline": "tab:gray", "Isolation Forest": "tab:orange", "LSTM autoencoder": "tab:blue"}
fig, ax = plt.subplots(figsize=(10, 4))
w = 0.27
for j, m in enumerate(S):
    vals = []
    for name, mask in cats[:8]:
        n = int(mask.sum())
        vals.append(100.0 * meta.loc[mask, f"{m}|0.5"].sum() / n if n else 0)
    ax.bar(np.arange(len(names)) + (j - 1) * w, vals, w, label=m, color=COL[m])
ax.set_xticks(np.arange(len(names)))
ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8)
ax.set_ylabel("Attacks detected (%)")
ax.set_ylim(0, 100)
ax.set_title("Share of HAI 23.05 test attacks detected by attack type (budget: 0.5 false-alarm events/hour)")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_detection_by_attack_type.png"), dpi=200)
print("\nSaved: attack_detection_table.csv, detection_by_category.csv, detection_by_mitre.csv in", RES)
print("Figure: fig_detection_by_attack_type.png in", FIG)
