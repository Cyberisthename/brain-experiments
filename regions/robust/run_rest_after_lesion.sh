#!/bin/bash
# Chain noise -> fewshot -> hyper after lesion.done; nice'd; don't starve hybrid.
set -e
cd /workspace/flybrain/regions/robust
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# wait for lesion
while [ ! -f out/lesion.done ]; do sleep 15; done
# bump workers if hybrid mostly idle (<3 hybrid.py children at nice 0)
hyb=$(pgrep -af 'python3 hybrid.py' | grep -v grep | wc -l || true)
if [ "${hyb:-0}" -lt 3 ]; then
  export WORKERS=${WORKERS:-4}
else
  export WORKERS=${WORKERS:-2}
fi
echo "rest chain start workers=$WORKERS hyb=$hyb $(date -u)" | tee -a out/rest.log
nice -n 19 python3 -u run_noise.py 2>&1 | tee -a out/noise.log
nice -n 19 python3 -u run_fewshot.py 2>&1 | tee -a out/fewshot.log
# more workers for hyper if hybrid done
hyb=$(pgrep -af 'python3 hybrid.py' | grep -v grep | wc -l || true)
if [ "${hyb:-0}" -lt 2 ]; then export WORKERS=5; fi
nice -n 19 python3 -u run_hyper.py 2>&1 | tee -a out/hyper.log
echo "rest chain done $(date -u)" | tee -a out/rest.log
touch out/rest.done
