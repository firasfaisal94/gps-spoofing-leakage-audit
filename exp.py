"""Experiments: literature protocol vs leakage-free protocols vs proposed features.

Usage: python exp.py <experiment> ; results appended to results/*.csv
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

SEED = 0
OUT = Path("results")
OUT.mkdir(exist_ok=True)

RAW13 = ["PRN", "Carrier_Doppler_hz", "Pseudorange_m", "RX_time", "TOW_at_current_symbol_s",
         "Carrier_phase_cycles", "EC", "LC", "PC", "PIP", "PQP", "TCD", "CN0"]
TIME = ["RX_time", "TOW_at_current_symbol_s"]
RAW_NOTIME = [f for f in RAW13 if f not in TIME]
PHYS = ["CN0", "TCD", "sqm_delta", "sqm_ratio", "ec_pc", "lc_pc", "phase_err", "q_ratio",
        "cn0_minus_med", "cn0_sky_std", "n_active",
        "code_carrier_div", "phase_doppler_div", "d_cn0", "d_doppler",
        "CN0_rstd10", "sqm_delta_rstd10", "phase_err_rstd10"]


SMOOTH = ["dd_Carrier_phase_cycles", "dd_Carrier_phase_cycles_rmed", "dd_Pseudorange_m",
          "dd_Pseudorange_m_rmed", "dd_CN0", "dd_CN0_rmed", "dd_Carrier_Doppler_hz",
          "dd_Carrier_Doppler_hz_rmed", "dd_TCD", "dd_TCD_rmed", "CN0_rstd10", "d_cn0",
          "d1_ec_pc_rmax", "d1_ec_pc_rmed", "d1_lc_pc_rmax", "d1_lc_pc_rmed",
          "d1_q_ratio_rmax", "d1_q_ratio_rmed", "d1_sqm_ratio_rmax", "d1_sqm_ratio_rmed",
          "code_carrier_div", "phase_doppler_div"]


def models(fast=False):
    m = {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "DT": DecisionTreeClassifier(random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=100, n_jobs=2, random_state=SEED),
        "XGB": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, n_jobs=2,
                             random_state=SEED, tree_method="hist", verbosity=0),
        "LGBM": LGBMClassifier(n_estimators=200, num_leaves=63, n_jobs=2, random_state=SEED,
                               verbose=-1),
    }
    if not fast:
        m["kNN"] = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=2))
        m["MLP"] = make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=60,
                                                                early_stopping=True,
                                                                random_state=SEED))
    return m


def metrics(y, p, s=None):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    out = {"acc": accuracy_score(y, p), "bal_acc": balanced_accuracy_score(y, p),
           "f1": f1_score(y, p, zero_division=0),
           "pd": tp / max(tp + fn, 1), "pfa": fp / max(fp + tn, 1)}
    if s is not None and len(np.unique(y)) == 2:
        out["auc"] = roc_auc_score(y, s)
    return out


def fit_eval(model, Xtr, ytr, Xte, yte, max_train=None):
    if max_train and len(Xtr) > max_train:
        idx = np.random.default_rng(SEED).choice(len(Xtr), max_train, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    t0 = time.time()
    model.fit(Xtr, ytr)
    t_fit = time.time() - t0
    t0 = time.time()
    s = model.predict_proba(Xte)[:, 1]
    t_pred = (time.time() - t0) / len(Xte) * 1e6
    m = metrics(yte, (s >= 0.5).astype(int), s)
    m.update(fit_s=t_fit, pred_us_per_sample=t_pred, n_train=len(Xtr), n_test=len(Xte))
    return m


def save(rows, name):
    df = pd.DataFrame(rows)
    f = OUT / f"{name}.csv"
    df.to_csv(f, index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def load_channels(dedup=False):
    c = pd.read_parquet("data/channels.parquet")
    c["y"] = (c.label > 0).astype(int)
    if dedup:
        c = c.drop_duplicates(subset=RAW13 + ["label"])
    return c


# ------------------------------------------------------------------------------------------
def exp_literature():
    """P0: the protocol used in prior work: row-level (8 channels x 13 features = 104),
    empty rows and duplicates kept, random stratified 70/30 split."""
    d = pd.read_parquet("data/rows.parquet")
    fc = [c for c in d.columns if c.split("|")[0] in RAW13]
    X, y = d[fc].values, (d.row_label > 0).astype(int).values
    rows = []
    for variant, keep in [("all rows", np.ones(len(d), bool)),
                          ("empty rows removed", ~d["is_empty"].values)]:
        Xtr, Xte, ytr, yte = train_test_split(X[keep], y[keep], test_size=0.3, stratify=y[keep],
                                              random_state=SEED)
        for name, m in models().items():
            r = fit_eval(m, Xtr, ytr, Xte, yte, max_train=60000 if name in ("kNN", "MLP") else None)
            rows.append({"protocol": "P0 row-level random split", "variant": variant,
                         "model": name, **r})
            print(rows[-1]["variant"], name, f"{r['acc']:.4f}", flush=True)
    # trivial baseline: predict authentic when the row is empty, else majority of non-empty
    save(rows, "p0_literature")


def exp_protocols():
    """Channel-level: how much each leakage source contributes."""
    c = load_channels()
    cd = load_channels(dedup=True)
    rows = []

    def run(protocol, data, feats, split, fast=True):
        X, y = data[feats].values, data.y.values
        if split == "random":
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y,
                                                  random_state=SEED)
            folds = [(Xtr, ytr, Xte, yte, "random")]
        else:
            folds = []
            key = data[split].values
            for g in sorted(np.unique(key)):
                te = key == g
                if len(np.unique(y[te])) < 2:
                    continue
                folds.append((X[~te], y[~te], X[te], y[te], f"{split}={g}"))
        for name, m in models(fast=fast).items():
            res = []
            for Xtr, ytr, Xte, yte, fold in folds:
                r = fit_eval(m, Xtr, ytr, Xte, yte, max_train=60000 if name in ("kNN", "MLP") else None)
                r.update(protocol=protocol, model=name, fold=fold, features=len(feats))
                rows.append(r)
                res.append(r["bal_acc"])
            print(protocol, name, f"bal_acc mean {np.mean(res):.4f}", flush=True)

    run("P1 random split, 13 raw features", c, RAW13, "random")
    run("P2 random split, no time features", c, RAW_NOTIME, "random")
    run("P3 random split, no time, deduplicated", cd, RAW_NOTIME, "random")
    run("P4 leave-one-campaign-out, no time, dedup", cd, RAW_NOTIME, "campaign")
    run("P4 leave-one-campaign-out, proposed features", cd, SMOOTH, "campaign")
    run("P3 random split, proposed features, dedup", cd, SMOOTH, "random")
    save(rows, "protocols")


def exp_recording():
    """Leave-recording-out (group 5-fold over 23 recordings), raw vs proposed."""
    from sklearn.model_selection import StratifiedGroupKFold
    cd = load_channels(dedup=True)
    rows = []
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for feats_name, feats in [("raw no-time", RAW_NOTIME), ("raw with time", RAW13), ("proposed", SMOOTH)]:
        X, y, g = cd[feats].values, cd.y.values, cd.recording.values
        for name, m in models(fast=True).items():
            for k, (tr, te) in enumerate(sgk.split(X, y, g)):
                r = fit_eval(m, X[tr], y[tr], X[te], y[te])
                r.update(features=feats_name, model=name, fold=k)
                rows.append(r)
            sub = [r["bal_acc"] for r in rows if r["features"] == feats_name and r["model"] == name]
            print(feats_name, name, f"{np.mean(sub):.4f} ± {np.std(sub):.4f}", flush=True)
    save(rows, "leave_recording_out")


def exp_unseen_attack():
    """Train on authentic + two attack types, test on authentic + the held-out type,
    with recordings disjoint between train and test (zero-day attack)."""
    from sklearn.model_selection import StratifiedGroupKFold
    cd = load_channels(dedup=True)
    rows = []
    for held in (1, 2, 3):
        for feats_name, feats in [("raw no-time", RAW_NOTIME), ("proposed", SMOOTH)]:
            sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
            X, y, g, lab = cd[feats].values, cd.y.values, cd.recording.values, cd.label.values
            for name in ("XGB", "LGBM"):
                res = []
                for k, (tr, te) in enumerate(sgk.split(X, lab, g)):
                    tr = tr[lab[tr] != held]
                    te = te[(lab[te] == 0) | (lab[te] == held)]
                    if len(np.unique(y[te])) < 2:
                        continue
                    r = fit_eval(models(fast=True)[name], X[tr], y[tr], X[te], y[te])
                    r.update(held_out_attack=held, features=feats_name, model=name, fold=k)
                    rows.append(r)
                    res.append(r["pd"])
                print("held", held, feats_name, name, f"Pd {np.mean(res):.4f}", flush=True)
    save(rows, "unseen_attack")


if __name__ == "__main__":
    {"literature": exp_literature, "protocols": exp_protocols, "recording": exp_recording,
     "unseen": exp_unseen_attack, "extra": lambda: None}[sys.argv[1]]()


def exp_extra():
    """(a) Literature unit (epoch, 104 raw features) under leave-one-campaign-out.
    (b) Per-attack detection rate of the proposed detector under leave-one-campaign-out.
    (c) Epoch-level alarm from channel scores (max over channels), proposed features."""
    rows = []
    d = pd.read_parquet("data/rows.parquet")
    d = d[~d["is_empty"]]
    fc = [c for c in d.columns if c.split("|")[0] in RAW13]
    X, y = d[fc].values, (d.row_label > 0).astype(int).values
    for g in ["A", "B", "C"]:
        te = (d.campaign == g).values
        for name in ["LR", "RF", "XGB", "LGBM"]:
            r = fit_eval(models(fast=True)[name], X[~te], y[~te], X[te], y[te])
            rows.append({"exp": "P0 epoch-level 104 raw features, leave-one-campaign-out",
                         "fold": g, "model": name, **r})
            print("P0-LOCO", g, name, round(r["bal_acc"], 3), flush=True)
    cd = load_channels(dedup=True)
    for name in ["LR", "RF"]:
        for g in ["A", "B", "C"]:
            te = (cd.campaign == g).values
            m = models(fast=True)[name].fit(cd.loc[~te, SMOOTH].values, cd.y.values[~te])
            s = m.predict_proba(cd.loc[te, SMOOTH].values)[:, 1]
            sub = cd.loc[te].assign(score=s, pred=(s >= 0.5).astype(int))
            for t in (1, 2, 3):
                st = sub[sub.label == t]
                if len(st):
                    rows.append({"exp": "proposed per-attack Pd, LOCO", "fold": g, "model": name,
                                 "attack": t, "pd": st.pred.mean(), "n": len(st)})
            rows.append({"exp": "proposed Pfa, LOCO", "fold": g, "model": name,
                         "pfa": sub[sub.label == 0].pred.mean(), "n": int((sub.label == 0).sum())})
            ep = sub.groupby("epoch").agg(y=("y", "max"), score=("score", "max"))
            r = metrics(ep.y.values, (ep.score.values >= 0.5).astype(int), ep.score.values)
            rows.append({"exp": "proposed epoch-level alarm (max over channels), LOCO",
                         "fold": g, "model": name, **r, "n": len(ep)})
            print("proposed", g, name, "epoch bal_acc", round(r["bal_acc"], 3), flush=True)
    save(rows, "extra")


if __name__ == "__main__" and sys.argv[1] == "extra":
    exp_extra()
