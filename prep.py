"""Build analysis tables from the Aissou et al. (2022) 3D 8-channel GPS spoofing dataset.

Outputs (data/):
  rows.parquet      one row per epoch: 13 features x 8 channels, row label, ids
  channels.parquet  one row per active (epoch, channel): raw 13 features, channel label,
                    ids, and the proposed physics features
"""
import numpy as np
import pandas as pd

FEATS = ["PRN", "Carrier_Doppler_hz", "Pseudorange_m", "RX_time", "TOW_at_current_symbol_s",
         "Carrier_phase_cycles", "EC", "LC", "PC", "PIP", "PQP", "TCD", "CN0"]
C = 299_792_458.0
L1 = 1575.42e6
LAMBDA = C / L1

d = pd.read_parquet("data/gps3d.parquet")
n = len(d)
d["epoch"] = np.arange(n)
lab_cols = [f"Output|ch{i}" for i in range(8)]
d["row_label"] = d[lab_cols].max(axis=1)
feat_cols = [c for c in d.columns if c.split("|")[0] in FEATS]
d["is_empty"] = (d[feat_cols] == 0).all(axis=1)

# ---- sessions: contiguous blocks separated by a jump in receiver time --------------------
rx = d["RX_time|ch0"]
d["session"] = (rx.diff().abs() > 5).cumsum()
# ---- recordings: sessions that share the same receiver-time span are the SAME authentic
# recording with different simulated attacks on top, so they must share a group id.
sess = d[~d["is_empty"] & (rx > 0)].groupby("session")["RX_time|ch0"].agg(["min", "max"])
rec_id, recs = {}, []
for s, (lo, hi) in sess.iterrows():
    match = next((i for i, (a, b) in enumerate(recs) if abs(a - lo) < 1 and abs(b - hi) < 1), None)
    if match is None:
        recs.append((lo, hi))
        match = len(recs) - 1
    rec_id[s] = match
d["recording"] = d["session"].map(rec_id).fillna(-1).astype(int)
# campaign = recording day/epoch (receiver time-of-week band)
band = pd.cut(d["RX_time|ch0"], [-1, 1, 200_000, 300_000, 600_000], labels=["none", "B", "C", "A"])
d["campaign"] = band.astype(str)
d.to_parquet("data/rows.parquet")

# ---- channel-level table ----------------------------------------------------------------
parts = []
for ch in range(8):
    p = pd.DataFrame({f: d[f"{f}|ch{ch}"].values for f in FEATS})
    p["label"] = d[f"Output|ch{ch}"].values
    p["channel"] = ch
    for k in ("epoch", "session", "recording", "campaign", "row_label"):
        p[k] = d[k].values
    parts.append(p)
cdf = pd.concat(parts, ignore_index=True)
cdf = cdf[cdf.PRN > 0].sort_values(["session", "channel", "epoch"]).reset_index(drop=True)

# ---- proposed time-invariant physics features ---------------------------------------------
eps = 1e-9
cdf["sqm_delta"] = (cdf.EC - cdf.LC) / (cdf.PC + eps)          # early-late asymmetry
cdf["sqm_ratio"] = (cdf.EC + cdf.LC) / (2 * cdf.PC + eps)       # correlation peak sharpness
cdf["ec_pc"] = cdf.EC / (cdf.PC + eps)
cdf["lc_pc"] = cdf.LC / (cdf.PC + eps)
cdf["phase_err"] = np.arctan2(cdf.PQP, cdf.PIP.abs() + eps)     # carrier phase tracking error
cdf["q_ratio"] = cdf.PQP.abs() / (cdf.PC + eps)

# Cross-channel power consistency within the same epoch (spoofed signals tend to arrive
# with similar or abnormal power compared with the rest of the sky).
grp = cdf.groupby("epoch")["CN0"]
cdf["cn0_minus_med"] = cdf.CN0 - grp.transform("median")
cdf["cn0_sky_std"] = grp.transform("std").fillna(0)
cdf["n_active"] = grp.transform("size")

# Temporal (causal) consistency along each channel track: same session, channel slot, PRN.
track = (cdf.session.astype(str) + "_" + cdf.channel.astype(str) + "_" + cdf.PRN.astype(str))
cdf["track"] = track
g = cdf.groupby("track", sort=False)
dt = g.RX_time.diff().where(lambda s: s > 0)
pr_rate = g.Pseudorange_m.diff() / dt                     # m/s from code
cp_rate = g.Carrier_phase_cycles.diff() / dt              # cycles/s from carrier
cdf["code_carrier_div"] = pr_rate + LAMBDA * cdf.Carrier_Doppler_hz   # ~0 when code & Doppler agree
cdf["phase_doppler_div"] = cp_rate - cdf.Carrier_Doppler_hz           # carrier phase vs Doppler
cdf["d_cn0"] = g.CN0.diff()
cdf["d_doppler"] = g.Carrier_Doppler_hz.diff()
for col, w in (("CN0", 10), ("sqm_delta", 10), ("phase_err", 10)):
    cdf[f"{col}_rstd{w}"] = g[col].transform(lambda s: s.rolling(w, min_periods=2).std())
newf = ["code_carrier_div", "phase_doppler_div", "d_cn0", "d_doppler",
        "CN0_rstd10", "sqm_delta_rstd10", "phase_err_rstd10"]
cdf[newf] = cdf[newf].replace([np.inf, -np.inf], np.nan)
# robust clipping of rate features (first sample of a track has no history -> 0)
for c in newf:
    cdf[c] = cdf[c].fillna(0.0)
    lo, hi = cdf[c].quantile([0.001, 0.999])
    cdf[c] = cdf[c].clip(lo, hi)
# Smoothness features: authentic tracking loops produce smooth observables; per-sample
# manipulation (as in the simulated attacks) breaks smoothness. Second differences along the
# track, and their rolling median over the last 10 epochs (0.2 s), are location- and
# time-invariant.
g = cdf.groupby("track", sort=False)
for f in ["Carrier_phase_cycles", "Pseudorange_m", "CN0", "Carrier_Doppler_hz", "TCD"]:
    dd = g[f].diff().groupby(cdf.track).diff().abs().fillna(0)
    cdf[f"dd_{f}"] = dd
    cdf[f"dd_{f}_rmed"] = dd.groupby(cdf.track).transform(lambda s: s.rolling(10, min_periods=1).median())
for f in ["ec_pc", "lc_pc", "q_ratio", "sqm_ratio"]:
    d1 = g[f].diff().abs().fillna(0)
    cdf[f"d1_{f}_rmax"] = d1.groupby(cdf.track).transform(lambda s: s.rolling(10, min_periods=1).max())
    cdf[f"d1_{f}_rmed"] = d1.groupby(cdf.track).transform(lambda s: s.rolling(10, min_periods=1).median())
cdf.to_parquet("data/channels.parquet")

print("rows:", len(d), "empty rows:", int(d["is_empty"].sum()))
print("channel samples:", len(cdf), dict(cdf.label.value_counts().sort_index()))
print("recordings:", cdf.recording.nunique(), "campaigns:", dict(cdf.campaign.value_counts()))
print(pd.crosstab(cdf.campaign, cdf.label))
print(pd.crosstab(cdf.recording, cdf.label))
