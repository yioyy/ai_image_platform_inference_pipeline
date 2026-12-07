#!/bin/bash
# david: the checks of the FINAL code in /data/tmp/ens4_dev/app (after the review fixes), each GPU step under the shared
# GPU lock: unit (research inputs, 3 cases), faults (NaN / wrong plans / wrong engines), attribution (which input moves
# the ensemble away from the research result), fail paths through aneurysm_inference, and the comparison of those.
#   nohup bash run_final.sh <suffix> > logs/run_final_<suffix>.log 2>&1 &
set -u
SFX=$1
D=/data/tmp/ens4_dev
L=/data/tmp/lora_dev/tests/with_gpu_lock.sh
gpu() {  # tag, script and its arguments (paths as the container sees them: /work = $D)
  local tag=$1; shift
  LOCK_TTL=1500 bash $L ens4_final_$tag docker --context default run --rm -u 1000 --network host --gpus device=0 --entrypoint python \
    --env-file /data/tmp/lora_dev/test_env.list -e HOME=/tmp -e NNUNET_BACKEND=trt -e ANEURYSM_ENS_DIR=/work/ens4 \
    -v $D/app:/app:ro -v $D/code_ai_live:/opt/shh_aiplatform-david/brain-parcellation/code_ai:ro -v $D:/work \
    rad_ai/inference_aneurysm:latest "$@" > $D/logs/final_${tag}_$SFX.log 2>&1
  echo "FINAL $tag rc=$? $(date +%T)"
  sleep 15
}
echo "start $(date +%T)"
gpu unit /work/tests/ens_unit.py /work/ref12 /work/final_unit_$SFX 3
grep -E "FEATURES|UNIT_DONE|Traceback" $D/logs/final_unit_$SFX.log | cut -c1-200
gpu fault /work/tests/ens_fault.py /work/ref12 /work/final_fault_$SFX
grep -E "^FAULT|^PLANS|^ENGINE|^NORMAL|FAULT_DONE|verified|Traceback" $D/logs/final_fault_$SFX.log | cut -c1-330
gpu attrib /work/tests/attrib.py /work/ref12 /work/e2e/E2 /work/final_attrib_$SFX 4
grep -E "^SUMMARY|ATTRIB_DONE|Traceback" $D/logs/final_attrib_$SFX.log | cut -c1-200
bash $D/tests/failpaths.sh $SFX 1
bash $D/tests/cpu.sh failcmp_$SFX fail_cmp.py /work/e2e $SFX | cut -c1-700
bash $D/tests/lora_test.sh stop
echo "FINAL_DONE $SFX $(date +%T)"
