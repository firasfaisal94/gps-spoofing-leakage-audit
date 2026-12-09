# GPS spoofing detection on the Aissou UAV dataset: leakage audit and track-smoothness features

Code for the paper "Near-Perfect GPS Spoofing Detection on UAV Data Is a Leakage Artifact: An Audit and Transferable Track-Smoothness Features".

## Data
Download `GPS_Dataset_3D_8_Channels_Authentic_and_Simulated.xlsx` (Mendeley Data, doi:10.17632/z7dj3yyzt8.3, CC BY 4.0) into `data/`.

## Environment
Python 3.13, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, matplotlib, openpyxl, pyarrow. Random seed 0 everywhere.

## Reproduce everything
    bash run_all.sh

| Script | Output | Paper |
|---|---|---|
| prep.py | data/rows.parquet, data/channels.parquet (sessions, recordings, campaigns, features) | Sec. 3, 4.3 |
| audit.py | results/audit.json | Tables 1–2 |
| exp.py literature | results/p0_literature.csv | Table 4 |
| exp.py protocols | results/protocols.csv | Fig. 1, Table 5 (LOCO) |
| exp.py recording | results/leave_recording_out.csv | Table 5 (LRO) |
| exp.py unseen / extra | results/unseen_attack.csv, results/extra.csv | Sec. 5.4 |
| oneclass.py | results/oneclass.csv | Table 6 |
| ga_select.py | results/ga_select.json | Table 7, Fig. 4 |
| stats.py | results/stats_lro.json, stats_per_recording.csv, threshold_baseline.csv | Sec. 5.3 CIs, Wilcoxon, Table 5 last row |
| figs.py | figs/*.png, figs/*.pdf | Figs. 1–4 |
