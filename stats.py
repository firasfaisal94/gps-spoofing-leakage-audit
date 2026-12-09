"""Uncertainty and significance for leave-recording-out (LRO), plus a non-ML threshold baseline.

Writes results/stats_lro.json, results/stats_per_recording.csv, results/threshold_baseline.csv
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from exp import RAW_NOTIME, SMOOTH, SEED, load_channels, models

cd = load_channels(dedup=True).reset_index(drop=True)
y, g, camp = cd.y.values, cd.recording.values, cd.campaign.values
sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(sgk.split(cd[SMOOTH].values, y, g))

# ---------- out-of-fold scores
oof = {}
for fname, feats in [("raw", RAW_NOTIME), ("proposed", SMOOTH)]:
    X = cd[feats].values
    for mname in ("LR", "LGBM"):
        s = np.zeros(len(cd))
        for tr, te in folds:
            m = models(fast=True)[mname]
            m.fit(X[tr], y[tr])
            s[te] = m.predict_proba(X[te])[:, 1]
        oof[(fname, mname)] = s
        print(fname, mname, "AUC", round(roc_auc_score(y, s), 4),
              "BA", round(balanced_accuracy_score(y, s >= .5), 4), flush=True)

# ---------- cluster bootstrap over recordings
rng = np.random.default_rng(SEED)
recs = np.unique(g)
idx_by_rec = {r: np.where(g == r)[0] for r in recs}
B = 1000
boot = {k: {"auc": [], "ba": []} for k in oof}
diff = {m: {"auc": [], "ba": []} for m in ("LR", "LGBM")}
for b in range(B):
    pick = rng.choice(recs, len(recs), replace=True)
    ii = np.concatenate([idx_by_rec[r] for r in pick])
    yy = y[ii]
    if len(np.unique(yy)) < 2:
        continue
    vals = {}
    for k, s in oof.items():
        a, ba = roc_auc_score(yy, s[ii]), balanced_accuracy_score(yy, s[ii] >= .5)
        boot[k]["auc"].append(a); boot[k]["ba"].append(ba); vals[k] = (a, ba)
    for m in ("LR", "LGBM"):
        diff[m]["auc"].append(vals[("proposed", m)][0] - vals[("raw", m)][0])
        diff[m]["ba"].append(vals[("proposed", m)][1] - vals[("raw", m)][1])

ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
out = {"B": B, "n_recordings": int(len(recs)), "point": {}, "ci95": {}, "diff_ci95": {}, "wilcoxon": {}}
for k, s in oof.items():
    key = f"{k[0]}_{k[1]}"
    out["point"][key] = {"auc": float(roc_auc_score(y, s)), "ba": float(balanced_accuracy_score(y, s >= .5))}
    out["ci95"][key] = {"auc": ci(boot[k]["auc"]), "ba": ci(boot[k]["ba"])}
for m in ("LR", "LGBM"):
    out["diff_ci95"][m] = {"auc": ci(diff[m]["auc"]), "ba": ci(diff[m]["ba"])}

# ---------- per-recording balanced accuracy, paired Wilcoxon
rows = []
for r in recs:
    ii = idx_by_rec[r]
    if len(np.unique(y[ii])) < 2:
        continue
    row = {"recording": r, "n": len(ii), "attack_share": float(y[ii].mean())}
    for k, s in oof.items():
        row[f"ba_{k[0]}_{k[1]}"] = balanced_accuracy_score(y[ii], s[ii] >= .5)
    rows.append(row)
pr = pd.DataFrame(rows)
pr.to_csv("results/stats_per_recording.csv", index=False)
for m in ("LR", "LGBM"):
    a, b = pr[f"ba_proposed_{m}"], pr[f"ba_raw_{m}"]
    w = wilcoxon(a, b, alternative="greater")
    out["wilcoxon"][m] = {"n_recordings_with_both_classes": int(len(pr)), "wins": int((a > b).sum()),
                          "median_gain": float(np.median(a - b)), "p": float(w.pvalue)}
json.dump(out, open("results/stats_lro.json", "w"), indent=1)
print(json.dumps(out, indent=1))

# ---------- non-ML baseline: single smoothness feature + threshold at 5% training false alarms
def thr_eval(tr, te):
    best = None
    for f in SMOOTH:
        x = cd[f].values
        xa = x[tr][y[tr] == 0]
        t = np.nanpercentile(xa, 95)
        ba_tr = balanced_accuracy_score(y[tr], np.nan_to_num(x[tr]) > t)
        if best is None or ba_tr > best[1]:
            best = (f, ba_tr, t)
    f, _, t = best
    x = np.nan_to_num(cd[f].values)
    p = x[te] > t
    yt = y[te]
    return {"feature": f, "bal_acc": balanced_accuracy_score(yt, p), "auc": roc_auc_score(yt, x[te]),
            "pd": float(p[yt == 1].mean()), "pfa": float(p[yt == 0].mean())}

res = []
for c in sorted(np.unique(camp)):
    te = np.where(camp == c)[0]; tr = np.where(camp != c)[0]
    res.append({"protocol": "LOCO", "fold": c, **thr_eval(tr, te)})
for k, (tr, te) in enumerate(folds):
    res.append({"protocol": "LRO", "fold": k, **thr_eval(tr, te)})
tb = pd.DataFrame(res)
tb.to_csv("results/threshold_baseline.csv", index=False)
print(tb.to_string())
print(tb.groupby("protocol")[["bal_acc", "auc", "pd", "pfa"]].agg(["mean", "min", "max"]))
