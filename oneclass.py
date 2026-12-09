"""Authentic-only detectors (no attack examples in training), leave-one-campaign-out.
Threshold set at 5% false-alarm rate on the training campaigns' authentic samples."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

import exp

cd = exp.load_channels(dedup=True)
F = exp.SMOOTH
X = np.log1p(np.abs(cd[F].values))          # heavy-tailed magnitudes -> log scale
rows = []
for g in ["A", "B", "C"]:
    tr = (cd.campaign != g).values & (cd.label.values == 0)
    te = (cd.campaign == g).values
    Xtr = X[tr]
    rng = np.random.default_rng(0)
    if len(Xtr) > 150_000:
        Xtr = Xtr[rng.choice(len(Xtr), 150_000, replace=False)]
    # (a) robust z-score: max over features of (x - median) / MAD, from authentic training data
    med = np.median(Xtr, 0)
    mad = np.median(np.abs(Xtr - med), 0) + 1e-9
    z_tr = ((Xtr - med) / mad).max(1)
    z_te = ((X[te] - med) / mad).max(1)
    # (b) isolation forest
    iso = IsolationForest(n_estimators=200, random_state=0, n_jobs=2).fit(Xtr)
    i_tr = -iso.score_samples(Xtr)
    i_te = -iso.score_samples(X[te])
    y = cd.y.values[te]
    lab = cd.label.values[te]
    for name, s_tr, s_te in (("robust z-score", z_tr, z_te), ("isolation forest", i_tr, i_te)):
        thr = np.quantile(s_tr, 0.95)
        p = s_te > thr
        r = {"model": name, "test_campaign": g, "auc": roc_auc_score(y, s_te),
             "pfa": p[y == 0].mean(), "pd": p[y == 1].mean(),
             "bal_acc": 0.5 * (p[y == 1].mean() + 1 - p[y == 0].mean())}
        for t in (1, 2, 3):
            r[f"pd_attack{t}"] = p[lab == t].mean() if (lab == t).any() else np.nan
            r[f"auc_attack{t}"] = roc_auc_score(np.r_[np.zeros((lab == 0).sum()), np.ones((lab == t).sum())],
                                                np.r_[s_te[lab == 0], s_te[lab == t]]) if (lab == t).any() else np.nan
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
pd.DataFrame(rows).to_csv("results/oneclass.csv", index=False)
