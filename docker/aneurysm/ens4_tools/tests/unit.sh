#!/bin/bash
# david: ens_stage unit test in a disposable container, holding the shared GPU lock only while it runs.
#   bash unit.sh <tag> <n cases> [extra docker -e ...]
set -u
TAG=$1; N=$2; shift 2
D=/data/tmp/ens4_dev
mkdir -p $D/logs $D/unit_$TAG
LOCK_TTL=${LOCK_TTL:-1500} bash /data/tmp/lora_dev/tests/with_gpu_lock.sh ens4_unit_$TAG docker --context default run --rm -u 1000 --network host --gpus device=0 \
  --entrypoint python --env-file /data/tmp/lora_dev/test_env.list -e HOME=/tmp -e NNUNET_BACKEND=trt -e ANEURYSM_ENS_DIR=/work/ens4 "$@" \
  -v $D/app:/app:ro -v $D/code_ai_live:/opt/shh_aiplatform-david/brain-parcellation/code_ai:ro -v $D:/work \
  rad_ai/inference_aneurysm:latest /work/tests/ens_unit.py /work/ref12 /work/unit_$TAG $N > $D/logs/unit_$TAG.log 2>&1
echo "unit $TAG rc=$? $(date +%T)" >> $D/logs/unit.log
grep -E "MISSING|CASE |UNIT_DONE|Traceback|Error|error" $D/logs/unit_$TAG.log | cut -c1-900 | tail -40
