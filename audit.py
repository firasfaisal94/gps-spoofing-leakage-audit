"""Reproducible audit statistics of the 3D 8-channel GPS spoofing dataset -> results/audit.json"""
import json

import numpy as np
import pandas as pd

d = pd.read_parquet("data/rows.parquet")
F13 = ["PRN", "Carrier_Doppler_hz", "Pseudorange_m", "RX_time", "TOW_at_current_symbol_s",
       "Carrier_phase_cycles", "EC", "LC", "PC", "PIP", "PQP", "TCD", "CN0"]
fc = [c for c in d.columns if c.split("|")[0] in F13]
oc = [f"Output|ch{i}" for i in range(8)]
out = {}
out["rows"] = len(d)
out["row_label_counts"] = {int(k): int(v) for k, v in d.row_label.value_counts().sort_index().items()}
out["empty_rows"] = int(d.is_empty.sum())
out["empty_rows_labels"] = {int(k): int(v) for k, v in d.loc[d.is_empty, "row_label"].value_counts().items()}
act = (d[[f"PRN|ch{i}" for i in range(8)]] > 0).sum(axis=1)
out["rows_no_tracked_satellite"] = int((act == 0).sum())

nz = d[~d.is_empty]
grp = nz.groupby(fc, sort=False)["row_label"].agg(["nunique", "size"])
out["nonempty_duplicate_rows"] = int(grp.loc[grp["size"] > 1, "size"].sum())
out["nonempty_duplicate_groups"] = int((grp["size"] > 1).sum())
out["duplicate_rows_conflicting_labels"] = int(grp.loc[grp["nunique"] > 1, "size"].sum())

# spoof labels on channels with no tracked satellite
lab_inactive = 0
for ch in range(8):
    lab_inactive += int(((d[f"PRN|ch{ch}"] == 0) & (d[f"Output|ch{ch}"] > 0)).sum())
out["spoof_labels_on_inactive_channels"] = lab_inactive

# recordings reused with different attacks
s = d[d["RX_time|ch0"] > 0].groupby("session")["RX_time|ch0"].agg(["min", "max", "size"])
pairs = [(a, b) for a in s.index for b in s.index
         if a < b and abs(s.loc[a, "min"] - s.loc[b, "min"]) < 1 and s.loc[a, "size"] == s.loc[b, "size"]]
out["reused_recording_pairs"] = len(pairs)
out["rows_in_reused_recordings"] = int(sum(s.loc[a, "size"] + s.loc[b, "size"] for a, b in pairs))

# what the simulated attacks change, from the twin recordings
F = ["Carrier_Doppler_hz", "Pseudorange_m", "Carrier_phase_cycles", "EC", "LC", "PC", "PIP", "PQP", "TCD", "CN0"]
ident = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
changed = {1: {}, 2: {}, 3: {}}
for a, b in pairs:
    A = d[d.session == a].reset_index(drop=True)
    B = d[d.session == b].reset_index(drop=True)
    for ch in range(8):
        for X, Y in ((A, B), (B, A)):
            m = (X[f"Output|ch{ch}"] > 0) & (Y[f"Output|ch{ch}"] == 0) & (X[f"PRN|ch{ch}"] > 0)
            if m.sum() == 0:
                continue
            same = np.ones(m.sum(), bool)
            for f in F:
                diff = np.abs(X.loc[m, f"{f}|ch{ch}"].values - Y.loc[m, f"{f}|ch{ch}"].values) > 1e-9
                same &= ~diff
                for t in np.unique(X.loc[m, f"Output|ch{ch}"]):
                    mt = (X.loc[m, f"Output|ch{ch}"] == t).values
                    if diff[mt].any():
                        changed[int(t)][f] = changed[int(t)].get(f, 0) + int(diff[mt].sum())
            for t in np.unique(X.loc[m, f"Output|ch{ch}"]):
                mt = (X.loc[m, f"Output|ch{ch}"] == t).values
                ident[int(t)][0] += int(same[mt].sum())
                ident[int(t)][1] += int(mt.sum())
out["twin_identical_spoof_samples"] = {t: {"identical": v[0], "total": v[1],
                                           "fraction": v[0] / max(v[1], 1)} for t, v in ident.items()}
out["twin_changed_features"] = changed
c = pd.read_parquet("data/channels.parquet")
out["channel_samples"] = len(c)
out["channel_label_counts"] = {int(k): int(v) for k, v in c.label.value_counts().sort_index().items()}
out["recordings"] = int(c.recording.nunique())
out["campaign_counts"] = {k: {int(a): int(b) for a, b in v.items()} for k, v in
                          c.groupby("campaign").label.value_counts().unstack(fill_value=0).T.to_dict().items()}
json.dump(out, open("results/audit.json", "w"), indent=2)
print(json.dumps(out, indent=2))
