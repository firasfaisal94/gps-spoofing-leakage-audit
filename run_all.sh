#!/usr/bin/env bash
set -e
python3 convert.py
python3 prep.py
python3 audit.py
for e in literature protocols recording unseen extra; do python3 exp.py $e; done
python3 oneclass.py
python3 ga_select.py
python3 stats.py
python3 figs.py collapse twin feature_auc ga
