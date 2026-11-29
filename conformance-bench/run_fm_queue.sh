#!/bin/bash
cd /home/user/conformance-bench
export TABPFN_TOKEN="$TABPFN_API_KEY" TABPFN_DEVICE=cpu OMP_NUM_THREADS=4
while pgrep -f "run_t1d.py --light" >/dev/null; do sleep 60; done
echo "=== nhanes with FMs ==="
./.venv/bin/python run_nhanes.py --models tabicl tabpfn3_local tabdpt --n-ice 150 --out results/nhanes_fm.json
echo "=== eicu with FMs ==="
./.venv/bin/python run_eicu.py --models tabicl tabpfn3_local tabdpt --n-ice 150 --out results/eicu_fm.json
echo "=== simglucose subset with FMs ==="
./.venv/bin/python run_simglucose.py --patients adult#001 adult#003 adult#005 adolescent#002 adolescent#004 adolescent#006 child#001 child#003 child#005 child#007 \
  --lams 0 0.5 0.75 1 --days 14 --n-ice 40 --jobs 2 --models tabicl tabpfn3_local catboost tabpfn35_api --out results/sim_fm.json
echo "=== queue done ==="
