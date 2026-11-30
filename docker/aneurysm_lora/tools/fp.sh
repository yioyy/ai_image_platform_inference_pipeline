#!/bin/bash
# Full-path smoke on david (run INSIDE with_gpu_lock.sh): optional LoRA service + disposable inference_aneurysm
# container running preprocess -> inference -> postprocess (tests/full_path.py) on hot-storage cases (read-only mounts);
# upload dir inside <out_root>.  fp.sh <variant: r3b|legacy> <cases.json> <out_root> [keep_lora]
set -u
VAR=$1; CASES=$2; OUT=$3; KEEP=${4:-}
D=/data/tmp/lora_dev
LORA_NAME=aneurysm_lora_test
NN=/data/docker/volumes/compose_volume_weights_nnunet/_data
start_lora() {
  docker --context default rm -f $LORA_NAME >/dev/null 2>&1
  docker --context default run -d --name $LORA_NAME -u 1000 --network host --shm-size=4g --gpus "device=0" \
    -e HOME=/tmp -e USER=lora -e LOGNAME=lora -e MPLCONFIGDIR=/tmp/mpl -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    -e TRITON_CACHE_DIR=/data/tmp/lora_val/triton_cache -e HF_HUB_OFFLINE=1 -e LORA_PORT=5008 -e LORA_PRELOAD=1 -e MALLOC_ARENA_MAX=2 \
    -e LORA_SHARE_VISION=${LORA_SHARE_VISION:-0} -e LORA_PANEL_WORKERS=${LORA_PANEL_WORKERS:-1} -e LORA_PARK=${LORA_PARK:-} \
    -e LORA_FONT=/models/aug/g5fp/fonts/msjh.ttc -e LORA_MODEL_DIR=/models/models/${LORA_MODEL:-Qwen3.5-9B} \
    -e LORA_ADAPTERS=f0=/models/runs/O5g9_ax9_exp2w_f0/adapter_ep3,f1=/models/runs/O5g9_ax9_exp2w_f1/adapter_ep3,f2=/models/runs/O5g9_ax9_exp2w_f2/adapter_ep3,f3=/models/runs/O5g9_ax9_exp2w_f3/adapter_ep3 \
    -v $D/aneurysm_lora:/app/aneurysm_lora:ro -v /data/models/aneurysm_lora:/models:ro -v /data/tmp/lora_val:/data/tmp/lora_val \
    -w /app/aneurysm_lora --entrypoint python rad_ai/aneurysm_lora:dev-20261130 server.py >/dev/null
  t0=$(date +%s)
  for i in $(seq 1 900); do
    curl -s -m 2 http://127.0.0.1:5008/health 2>/dev/null | grep -q '"loaded": true' && break
    sleep 1
  done
  echo "[e2e] lora service up in $(( $(date +%s) - t0 )) s: $(curl -s http://127.0.0.1:5008/health)"
}
if [ "$VAR" = r3b ] && [ -z "${NO_LORA_SERVICE:-}" ] && ! curl -s -m 2 http://127.0.0.1:5008/health | grep -q '"loaded": true'; then start_lora; fi
mkdir -p "$OUT"
docker --context default run --rm -u 1000 --network host --gpus "device=0" --entrypoint python \
  --env-file $D/test_env.list -e HOME=/tmp -e USER=lora -e LOGNAME=lora -e ANEURYSM_PIPELINE=$VAR \
  -e ANEURYSM_GATE_VESSEL_MODEL=/models_v3bn/nnUNet_results/Dataset141_VesselCV199v2BrainNorm/nnUNetTrainer__nnUNetPlans__3d_fullres \
  -e ANEURYSM_LOC_THRESHOLDS=ICA:0.87,MCA:0.85,ACA:0.66,posterior:0.81 -e ANEURYSM_LORA_URL=${LORA_URL:-http://127.0.0.1:5008} \
  -e NNUNET_TRT_PLAN_DIR=/opt/trt_engines \
  -v $D/app_r3b:/app:ro -v $D/code_ai_r3b:/opt/shh_aiplatform-david/brain-parcellation/code_ai:ro \
  -v $NN:/opt/shh_aiplatform-chuan/pipeline/chuan/code/nnUNet:ro \
  -v /data/docker/volumes/compose_volume_weights/_data:/data/4TB/ai_pipeline/onnx_models:ro \
  -v $D/trt_engines:/opt/trt_engines:ro -v /data/models/aneurysm_vessel_v3bn:/models_v3bn:ro \
  -v $D/tests:/tests:ro -v /data/tmp/lora_val:/data/tmp/lora_val -e RADX_UPLOAD_DIR=$OUT/upload \
  -v /home/david/ai-hot/pipeline/sean/rename_nifti:/home/david/ai-hot/pipeline/sean/rename_nifti:ro \
  -v /home/david/ai-hot/pipeline/sean/rename_dicom:/home/david/ai-hot/pipeline/sean/rename_dicom:ro \
  -v /home/david/ai-hot/pipeline/chuan/process/Deep_Aneurysm:/home/david/ai-hot/pipeline/chuan/process/Deep_Aneurysm:ro \
  rad_ai/inference_aneurysm:latest /tests/full_path.py "$CASES" "$OUT" > "$OUT.log" 2>&1
rc=$?
grep -E "WARMUP|CASE |RUN_DONE|Traceback|Error|notify" "$OUT.log" | tail -30
[ -z "$KEEP" ] && docker --context default rm -f $LORA_NAME >/dev/null 2>&1 && echo "[e2e] lora service stopped"
exit $rc
