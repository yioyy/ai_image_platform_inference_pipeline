#!/bin/bash
# david: the full path on N clinical cases from hot storage, both models, each run under the shared GPU lock.
#   nohup bash run_fp_all.sh <suffix> <n cases> > logs/run_fp_all.log 2>&1 &
set -u
SFX=${1:-1}; N=${2:-4}
D=/data/tmp/ens4_dev
mkdir -p $D/fp
python3 $D/tests/hot_cases.py $N $D/fp/cases_$SFX.json
echo "start $(date +%T)"
for m in ens4 single; do
  LOCK_TTL=1800 bash /data/tmp/lora_dev/tests/with_gpu_lock.sh ens4_fp_${m}_$SFX bash $D/tests/fp_inner.sh ${m}_$SFX $m $D/fp/cases_$SFX.json
  sleep 20
done
echo "FP_SERIES_DONE $(date +%T)"
