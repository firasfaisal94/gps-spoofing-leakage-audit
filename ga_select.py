"""Nested, campaign-robust GA feature selection (CA-GA).

Outer loop: leave one campaign out for testing.
Inner loop (inside the two training campaigns only): leave one campaign out for fitness.
Fitness(mask) = max over inner folds of (1 - AUC) + lam * |mask| / K   (lower is better)
The test campaign is never seen during selection.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

import exp

LAM = 0.02
POP, GENS, ELITE, TOUR = 16, 12, 2, 3
SUB = 120_000
rng = np.random.default_rng(0)

cd = exp.load_channels(dedup=True)
FEATS = exp.SMOOTH
K = len(FEATS)
X_all = cd[FEATS].values.astype(np.float32)
y_all = cd.y.values
camp = cd.campaign.values


def lgbm():
    return LGBMClassifier(n_estimators=80, num_leaves=31, learning_rate=0.1, n_jobs=2,
                          random_state=0, verbose=-1)


def sub_idx(idx, n=SUB):
    if len(idx) <= n:
        return idx
    return np.sort(rng.choice(idx, n, replace=False))


def inner_fitness(mask, train_camps, cache):
    key = tuple(int(b) for b in mask)
    if key in cache:
        return cache[key]
    cols = np.flatnonzero(mask)
    if len(cols) == 0:
        cache[key] = (1.0, [])
        return cache[key]
    aucs = []
    for v in train_camps:
        tr = np.flatnonzero(np.isin(camp, [c for c in train_camps if c != v]))
        va = np.flatnonzero(camp == v)
        tr, va = sub_idx(tr), sub_idx(va, 60_000)
        m = lgbm().fit(X_all[tr][:, cols], y_all[tr])
        aucs.append(roc_auc_score(y_all[va], m.predict_proba(X_all[va][:, cols])[:, 1]))
    f = max(1 - a for a in aucs) + LAM * len(cols) / K
    cache[key] = (f, aucs)
    return cache[key]


def ga(train_camps):
    cache = {}
    pop = [np.ones(K, int)] + [(rng.random(K) < 0.5).astype(int) for _ in range(POP - 1)]
    hist = []
    for gen in range(GENS):
        fit = np.array([inner_fitness(p, train_camps, cache)[0] for p in pop])
        order = np.argsort(fit)
        best = pop[order[0]]
        hist.append({"gen": gen, "best": float(fit[order[0]]), "mean": float(fit.mean()),
                     "n_feats": int(best.sum())})
        print(f"  gen {gen} best {fit[order[0]]:.4f} feats {best.sum()} evals {len(cache)}", flush=True)
        new = [pop[i].copy() for i in order[:ELITE]]
        while len(new) < POP:
            def pick():
                idx = rng.choice(POP, TOUR, replace=False)
                return pop[idx[np.argmin(fit[idx])]]
            a, b = pick(), pick()
            child = np.where(rng.random(K) < 0.5, a, b)
            flip = rng.random(K) < 1.0 / K
            child[flip] = 1 - child[flip]
            new.append(child)
        pop = new
    key, (f, aucs) = min(cache.items(), key=lambda kv: kv[1][0])
    return np.array(key), f, aucs, hist, len(cache)


results = []
for test_c in ["A", "B", "C"]:
    train_camps = [c for c in ["A", "B", "C"] if c != test_c]
    t0 = time.time()
    print(f"outer test={test_c}", flush=True)
    mask, f, aucs, hist, nev = ga(train_camps)
    cols = np.flatnonzero(mask)
    tr = np.flatnonzero(camp != test_c)
    te = np.flatnonzero(camp == test_c)
    row = {"test_campaign": test_c, "selected": [FEATS[i] for i in cols], "n_selected": len(cols),
           "inner_fitness": f, "inner_aucs": aucs, "evaluations": nev, "history": hist,
           "minutes": (time.time() - t0) / 60}
    for name, use in (("all_proposed", np.arange(K)), ("ga_selected", cols)):
        m = exp.models(fast=True)["LGBM"]
        r = exp.fit_eval(m, X_all[tr][:, use], y_all[tr], X_all[te][:, use], y_all[te])
        row[name] = r
        print(f"  {name}: {len(use)} feats  AUC {r['auc']:.4f} bal_acc {r['bal_acc']:.4f}", flush=True)
    results.append(row)
    json.dump(results, open("results/ga_select.json", "w"), indent=2, default=float)
