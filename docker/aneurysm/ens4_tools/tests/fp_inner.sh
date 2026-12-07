#!/bin/bash
# david, run INSIDE with_gpu_lock.sh: the full path (preprocess -> inference -> postprocess, tests/full_path.py of the
# r3b go-live) on clinical cases from hot storage (read-only mounts), with the LIVE container's environment, the test
# code tree and the test LoRA judge. Nothing reaches the platform (full_path.py refuses to run with the platform URLs
# set and suppresses both notifiers); the upload folder is inside the scratch folder.
#   fp_inner.sh <tag> <model: single|ens4> <cases.json> [extra docker args...]
set -u
TAG=$1; MODEL=$2; CASES=$3; shift 3
DC="docker --context default"
D=/data/tmp/ens4_dev
OUT=$D/fp/$TAG
mkdir -p $D/logs $D/fp
bash $D/tests/lora_test.sh start
( umask 077; $DC inspect -f '{{range .Config.Env}}{{println .}}{{end}}' inference_aneurysm \
    | grep -v -E '^(AI_APP_INFERENCE_COMPLETE|UPLOAD_DATA_JSON_URL|GPU_LOCK_[A-Z_]*|RABBITMQ_[A-Z_]*|POSTGRES_[A-Z_]*|REDIS_[A-Z_]*|ANEURYSM_LORA_URL|ANEURYSM_MODEL|RADX_UPLOAD_DIR|AI_INFERENCE_RESULT_PATH)=' \
    | grep . > "$D/fp/live_env_$TAG.list" )
$DC run --rm -u 1000 --network host --gpus device=0 --shm-size 8g --entrypoint python \
  --env-file "$D/fp/live_env_$TAG.list" -e HOME=/tmp -e USER=david -e LOGNAME=david \
  -e ANEURYSM_MODEL=$MODEL -e ANEURYSM_ENS_DIR=/ens4 -e ANEURYSM_LORA_URL=http://127.0.0.1:5018 \
  -e RADX_UPLOAD_DIR=$OUT/upload "$@" \
  -v $D/app:/app:ro -v $D/code_ai_live:/opt/shh_aiplatform-david/brain-parcellation/code_ai:ro \
  -v compose_volume_weights_nnunet:/opt/shh_aiplatform-chuan/pipeline/chuan/code/nnUNet:ro \
  -v compose_volume_weights:/data/4TB/ai_pipeline/onnx_models:ro \
  -v /data/pipeline/trt_engines:/opt/trt_engines:ro -v /data/models/aneurysm_vessel_v3bn:/models_v3bn:ro \
  -v $D/ens4:/ens4:ro -v /data/tmp/lora_dev/tests:/tests:ro -v $D:$D \
  -v /home/david/ai-hot/pipeline/sean/rename_nifti:/home/david/ai-hot/pipeline/sean/rename_nifti:ro \
  -v /home/david/ai-hot/pipeline/sean/rename_dicom:/home/david/ai-hot/pipeline/sean/rename_dicom:ro \
  -v /home/david/ai-hot/pipeline/chuan/process/Deep_Aneurysm:/home/david/ai-hot/pipeline/chuan/process/Deep_Aneurysm:ro \
  rad_ai/inference_aneurysm:latest /tests/full_path.py "$CASES" "$OUT" > "$D/logs/fp_$TAG.log" 2>&1
rc=$?
rm -f "$D/fp/live_env_$TAG.list"
grep -E "WARMUP|CASE |RUN_DONE|Traceback|\[r3b\] top4|\[ens\] \{|notify|GUARD|must" "$D/logs/fp_$TAG.log" | cut -c1-600 | tail -30
echo "FP_DONE $TAG rc=$rc $(date +%T)"
