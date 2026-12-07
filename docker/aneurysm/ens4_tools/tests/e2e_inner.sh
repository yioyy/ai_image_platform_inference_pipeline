#!/bin/bash
# david, run INSIDE with_gpu_lock.sh: aneurysm_inference (run_cases.py: no preprocess, no postprocess, nothing reaches
# the platform) on prepared NIfTI cases, with the LIVE container's environment, the test code tree and the test LoRA
# judge. Output below /data/tmp/ens4_dev/e2e only.
#   e2e_inner.sh <tag> <model: single|ens4> <cases.json> <first index> <count> [extra docker args...]
set -u
TAG=$1; MODEL=$2; CASES=$3; FIRST=$4; COUNT=$5; shift 5
DC="docker --context default"
D=/data/tmp/ens4_dev
APP=${ENS4_APP:-$D/app}                 # ENS4_APP=$D/app_live runs the code as copied out of the live container
OUT=$D/e2e/$TAG/c$FIRST
mkdir -p $D/logs $D/e2e/$TAG
python3 - "$CASES" "$FIRST" "$COUNT" "$D/e2e/$TAG/cases_$FIRST.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
json.dump(c[int(sys.argv[2]):int(sys.argv[2]) + int(sys.argv[3])], open(sys.argv[4], "w"), indent=1)
EOF
bash $D/tests/lora_test.sh start
# the live environment minus the lock (the caller holds it) and everything that reaches the platform or its services
( umask 077; $DC inspect -f '{{range .Config.Env}}{{println .}}{{end}}' inference_aneurysm \
    | grep -v -E '^(AI_APP_INFERENCE_COMPLETE|UPLOAD_DATA_JSON_URL|GPU_LOCK_[A-Z_]*|RABBITMQ_[A-Z_]*|POSTGRES_[A-Z_]*|REDIS_[A-Z_]*|ANEURYSM_LORA_URL|ANEURYSM_MODEL)=' \
    | grep . > "$D/e2e/$TAG/live_env_$FIRST.list" )
$DC run --rm -u 1000 --network host --gpus device=0 --shm-size 8g --entrypoint python \
  --env-file "$D/e2e/$TAG/live_env_$FIRST.list" -e HOME=/tmp -e USER=david -e LOGNAME=david \
  -e ANEURYSM_MODEL=$MODEL -e ANEURYSM_ENS_DIR=/ens4 -e ANEURYSM_LORA_URL=http://127.0.0.1:5018 -e ANEURYSM_KEEP_UNCUT=1 "$@" \
  -v $APP:/app:ro -v $D/code_ai_live:/opt/shh_aiplatform-david/brain-parcellation/code_ai:ro \
  -v compose_volume_weights_nnunet:/opt/shh_aiplatform-chuan/pipeline/chuan/code/nnUNet:ro \
  -v compose_volume_weights:/data/4TB/ai_pipeline/onnx_models:ro \
  -v /data/pipeline/trt_engines:/opt/trt_engines:ro -v /data/models/aneurysm_vessel_v3bn:/models_v3bn:ro \
  -v $D/ens4:/ens4:ro -v /data/tmp/lora_dev/tests:/tests:ro -v /data/tmp/lora_val:/data/tmp/lora_val:ro -v $D:$D \
  rad_ai/inference_aneurysm:latest /tests/run_cases.py "$D/e2e/$TAG/cases_$FIRST.json" "$OUT" > "$D/logs/e2e_${TAG}_$FIRST.log" 2>&1
rc=$?
rm -f "$D/e2e/$TAG/live_env_$FIRST.list"
grep -E "WARMUP|CASE |RUN_DONE|Traceback|\[r3b\] top4|\[ens\]|ens4" "$D/logs/e2e_${TAG}_$FIRST.log" | cut -c1-700 | tail -30
echo "E2E_DONE $TAG $FIRST rc=$rc $(date +%T)"
