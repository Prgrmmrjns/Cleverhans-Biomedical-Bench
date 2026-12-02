#!/bin/bash
cd /home/user/conformance-bench
export TABPFN_TOKEN="$TABPFN_API_KEY" TABPFN_DEVICE=cpu OMP_NUM_THREADS=4
while pgrep -f "run_fm_queue.sh" >/dev/null; do sleep 120; done
echo "=== chronos-2 on T1D ==="
./.venv/bin/python run_ts.py --n-ice 60 --n-test 200 --limit 0 \
  --patients "OhioT1DM|570" "OhioT1DM|540" "OhioT1DM|552" "OhioT1DM|563" "AZT1D|1" "AZT1D|12" "AZT1D|14" "HUPA-UCM|1" "HUPA-UCM|14" "T1D-UOM|2301" "T1D-UOM|2304" "T1D-UOM|2308" \
  --out results/ts_chronos2.json
echo "=== ts queue done ==="
