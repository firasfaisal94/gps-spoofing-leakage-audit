"""Paper figures -> figs/*.png (300 dpi) and *.pdf"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

Path("figs").mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150})
MODELS = ["LR", "DT", "RF", "XGB", "LGBM"]
COL = {"LR": "#4C72B0", "DT": "#DD8452", "RF": "#55A868", "XGB": "#C44E52", "LGBM": "#8172B3"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"figs/{name}.png", dpi=300)
    fig.savefig(f"figs/{name}.pdf")
    plt.close(fig)
    print("saved", name)


# Fig 1: how performance collapses as leakage sources are removed ---------------------------
def fig_collapse():
    p0 = pd.read_csv("results/p0_literature.csv")
    pr = pd.read_csv("results/protocols.csv")
    stages = [("P0\nepoch, random", p0[p0.variant == "empty rows removed"].set_index("model").bal_acc),
              ("P1\nchannel, random", pr[pr.protocol.str.startswith("P1 random split, 13")].groupby("model").bal_acc.mean()),
              ("P2\nno time stamps", pr[pr.protocol.str.startswith("P2")].groupby("model").bal_acc.mean()),
              ("P3\ndeduplicated", pr[pr.protocol == "P3 random split, no time, deduplicated"].groupby("model").bal_acc.mean()),
              ("P4\nunseen campaign", pr[pr.protocol == "P4 leave-one-campaign-out, no time, dedup"].groupby("model").bal_acc.mean()),
              ("P4 + proposed\nfeatures", pr[pr.protocol == "P4 leave-one-campaign-out, proposed features"].groupby("model").bal_acc.mean())]
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    w = 0.15
    x = np.arange(len(stages))
    for i, m in enumerate(MODELS):
        ax.bar(x + (i - 2) * w, [s[1].get(m, np.nan) for s in stages], w, label=m, color=COL[m])
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.text(-0.45, 0.51, "chance", color="gray", ha="left", va="bottom", fontsize=8)
    ax.axvspan(len(stages) - 1.5, len(stages) - 0.5, color="#f1f1f1", zorder=0)
    ax.set_xticks(x, [s[0] for s in stages])
    ax.set_ylabel("Balanced accuracy")
    ax.set_ylim(0.3, 1.02)
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    save(fig, "fig1_collapse")


# Fig 2: what a simulated attack changes, from a twin recording ------------------------------
def fig_twin():
    d = pd.read_parquet("data/rows.parquet")
    A = d[d.session == 11].reset_index(drop=True)
    B = d[d.session == 25].reset_index(drop=True)
    ch = 0
    t = A[f"RX_time|ch{ch}"] - A[f"RX_time|ch{ch}"].iloc[0]
    diff = B[f"Carrier_phase_cycles|ch{ch}"] - A[f"Carrier_phase_cycles|ch{ch}"]
    att = B[f"Output|ch{ch}"] > 0
    ddA = A[f"Carrier_phase_cycles|ch{ch}"].diff().diff().abs()
    ddB = B[f"Carrier_phase_cycles|ch{ch}"].diff().diff().abs()
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    ax[0].plot(t[att], diff[att], ".", ms=1, color="#C44E52")
    ax[0].set_xlabel("Time (s)")
    ax[0].set_ylabel("Attacked − authentic\ncarrier phase (cycles)")
    ax[0].set_title("(a) Injected perturbation", fontsize=9)
    bins = np.logspace(-4, 1, 60)
    ax[1].hist(ddA[att].dropna() + 1e-5, bins=bins, alpha=0.7, label="authentic twin", color="#4C72B0")
    ax[1].hist(ddB[att].dropna() + 1e-5, bins=bins, alpha=0.7, label="attacked", color="#C44E52")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("|2nd difference of carrier phase| (cycles)")
    ax[1].set_ylabel("Samples")
    ax[1].set_title("(b) Smoothness feature", fontsize=9)
    ax[1].legend(fontsize=8, frameon=False)
    save(fig, "fig2_twin")


# Fig 3: single-feature AUC across campaigns and attack types -------------------------------
def fig_feature_auc():
    import exp
    c = exp.load_channels(dedup=True)
    feats = exp.SMOOTH + ["CN0", "Carrier_Doppler_hz", "Pseudorange_m", "PC"]
    rows = {}
    for camp in ["A", "B", "C"]:
        for t in (1, 2, 3):
            s = c[(c.campaign == camp) & ((c.label == 0) | (c.label == t))]
            col = []
            for f in feats:
                a = roc_auc_score(s.label > 0, s[f])
                col.append(max(a, 1 - a))
            rows[f"{camp}·{t}"] = col
    m = pd.DataFrame(rows, index=feats)
    m.to_csv("results/single_feature_auc.csv")
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    im = ax.imshow(m.values, cmap="viridis", vmin=0.5, vmax=1.0, aspect="auto")
    ax.set_yticks(range(len(feats)), feats, fontsize=7)
    ax.set_xticks(range(m.shape[1]), m.columns, fontsize=8)
    ax.set_xlabel("Campaign · attack type (1 simplistic, 2 intermediate, 3 sophisticated)")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m.values[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if m.values[i, j] < 0.8 else "black")
    ax.axhline(len(exp.SMOOTH) - 0.5, color="white", lw=2)
    fig.colorbar(im, ax=ax, fraction=0.04, label="AUC (orientation-free)")
    save(fig, "fig3_feature_auc")


# Fig 4: GA convergence -----------------------------------------------------------------------
def fig_ga():
    f = Path("results/ga_select.json")
    if not f.exists():
        print("no GA results yet")
        return
    res = json.load(open(f))
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for r in res:
        h = pd.DataFrame(r["history"])
        ax.plot(h.gen, h.best, marker="o", ms=3, label=f"test campaign {r['test_campaign']}")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best inner fitness F(m)")
    ax.legend(fontsize=7, frameon=False)
    save(fig, "fig4_ga")


if __name__ == "__main__":
    import sys
    for name in (sys.argv[1:] or ["collapse", "twin", "feature_auc", "ga"]):
        {"collapse": fig_collapse, "twin": fig_twin, "feature_auc": fig_feature_auc, "ga": fig_ga}[name]()
