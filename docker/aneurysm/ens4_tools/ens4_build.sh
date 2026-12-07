#!/bin/bash
# david: build the four TensorRT engines one at a time in a disposable inference_aneurysm container (production image,
# nothing mounted from the live stack). Each build holds the shared GPU lock only for its own duration.
set -u
D=/data/tmp/ens4_dev
L=/data/tmp/lora_dev/tests/with_gpu_lock.sh
mkdir -p $D/engines $D/logs
for m in pl2 ps1 sz1r szcF; do
  if [ -s $D/engines/m_$m.plan ]; then echo "skip $m $(date +%T)" >> $D/logs/build.log; continue; fi
  echo "start $m $(date +%T)" >> $D/logs/build.log
  LOCK_TTL=1800 bash $L ens4_build_$m docker --context default run --rm -u 1000 --network host --gpus device=0 --entrypoint python \
    -e HOME=/tmp -v $D:/work rad_ai/inference_aneurysm:latest /work/ens4_trt.py build /work/out/m_$m.onnx /work/engines/m_$m.plan 112 128 > $D/logs/build_$m.log 2>&1
  echo "$m rc=$? $(date +%T)" >> $D/logs/build.log
done
echo BUILD_ALL_DONE >> $D/logs/build.log
