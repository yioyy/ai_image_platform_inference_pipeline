#!/bin/bash
# david: the 12 validation cases through aneurysm_inference in both models, 4 cases per GPU-lock hold.
#   nohup bash run_e2e_all.sh <suffix> > logs/run_e2e_all.log 2>&1 &
set -u
SFX=${1:-1}
D=/data/tmp/ens4_dev
C=/data/tmp/lora_val/cases_val12.json
echo "start $(date +%T)"
bash $D/tests/e2e.sh E$SFX ens4 $C 12 4
bash $D/tests/e2e.sh S$SFX single $C 12 4
echo "E2E_SERIES_DONE $(date +%T)"
