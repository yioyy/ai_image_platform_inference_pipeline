#!/bin/bash
# david: run a CPU-only test script in a disposable container (no GPU, no lock).  bash cpu.sh <tag> <script> [args...]
set -u
TAG=$1; S=$2; shift 2
D=/data/tmp/ens4_dev
mkdir -p $D/logs
docker --context default run --rm -u 1000 --network host --entrypoint python --env-file /data/tmp/lora_dev/test_env.list \
  -e HOME=/tmp -e NNUNET_BACKEND=trt -e ANEURYSM_ENS_DIR=/work/ens4 -e CUDA_VISIBLE_DEVICES= \
  -v $D/app:/app:ro -v $D/code_ai_live:/opt/shh_aiplatform-david/brain-parcellation/code_ai:ro -v $D:/work \
  -v /home/david/ai-hot/pipeline/chuan/process/Deep_Aneurysm:/hot:ro \
  rad_ai/inference_aneurysm:latest /work/tests/$S "$@" > $D/logs/cpu_$TAG.log 2>&1
echo "rc=$?"; tail -40 $D/logs/cpu_$TAG.log | cut -c1-600
