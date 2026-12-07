#!/bin/bash
# david: the whole validation series with the code in /data/tmp/ens4_dev/app: 12 NIfTI cases in both models, then the
# full path on clinical cases in both models; then the test LoRA judge is stopped.
#   nohup bash run_series.sh <suffix> <n full-path cases> > logs/run_series_<suffix>.log 2>&1 &
set -u
SFX=$1; NFP=${2:-4}
D=/data/tmp/ens4_dev
bash $D/tests/run_e2e_all.sh $SFX
bash $D/tests/run_fp_all.sh $SFX $NFP
bash $D/tests/lora_test.sh stop
echo "SERIES_DONE $SFX $(date +%T)"
