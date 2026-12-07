#!/bin/bash
# david: e2e_inner.sh in chunks, each chunk under the shared GPU lock (released between chunks so clinical cases get in).
#   e2e.sh <tag> <model> <cases.json> <n cases> <chunk> [extra docker args...]
set -u
TAG=$1; MODEL=$2; CASES=$3; N=$4; CH=$5; shift 5
D=/data/tmp/ens4_dev
i=0
while [ $i -lt $N ]; do
  c=$CH; [ $((i + c)) -gt $N ] && c=$((N - i))
  LOCK_TTL=1500 bash /data/tmp/lora_dev/tests/with_gpu_lock.sh ens4_e2e_$TAG bash $D/tests/e2e_inner.sh $TAG $MODEL $CASES $i $c "$@"
  i=$((i + c))
  sleep 20
done
echo "E2E_ALL_DONE $TAG $(date +%T)"
