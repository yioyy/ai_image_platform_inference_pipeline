#!/bin/bash
# david: accuracy + speed benchmark of the four TensorRT engines (disposable container, GPU lock held for the run only).
#   bash ens4_bench.sh <tag> <n_patches> <batch>
set -u
TAG=$1; N=$2; B=$3
D=/data/tmp/ens4_dev
L=/data/tmp/lora_dev/tests/with_gpu_lock.sh
mkdir -p $D/logs
LOCK_TTL=900 bash $L ens4_bench_$TAG docker --context default run --rm -u 1000 --network host --gpus device=0 --entrypoint python \
  -e HOME=/tmp -v $D:/work -v /data/pipeline/trt_engines:/opt/trt_engines:ro rad_ai/inference_aneurysm:latest \
  /work/ens4_trt.py bench /work/engines /work/out/testvec.npz pl2,ps1,sz1r,szcF $N $B /opt/trt_engines/aneurysm.plan > $D/logs/bench_$TAG.log 2>&1
echo "bench $TAG rc=$? $(date +%T)" >> $D/logs/build.log
