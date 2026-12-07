#!/bin/bash
# david: a TEST copy of the LoRA judge (the live image and settings) on port 5018, reading /data/tmp/ens4_dev only.
# The live aneurysm_lora (port 5008) is not touched.   lora_test.sh start|stop|status
set -u
DC="docker --context default"
N=aneurysm_lora_ens4test
D=/data/tmp/ens4_dev
case "${1:-status}" in
  start)
    if curl -s -m 2 http://127.0.0.1:5018/health 2>/dev/null | grep -q '"loaded": true'; then echo "[lora_test] already up"; exit 0; fi
    $DC rm -f $N >/dev/null 2>&1
    mkdir -p $D/triton_cache
    $DC run -d --name $N --init -u 1000:1000 --network host --shm-size=4g --memory 24g --gpus device=0 \
      -e HOME=/tmp -e USER=david -e LOGNAME=david -e MPLCONFIGDIR=/tmp/mpl -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
      -e TRITON_CACHE_DIR=/cache/triton -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e MALLOC_ARENA_MAX=2 \
      -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -e LORA_PORT=5018 -e LORA_PRELOAD=1 -e LORA_PARK=cpu \
      -e LORA_SHARE_VISION=1 -e LORA_PANEL_WORKERS=4 -e LORA_MODEL_DIR=/models/models/Qwen3.5-9B-nf4 \
      -e LORA_FONT=/models/aug/g5fp/fonts/msjh.ttc \
      -e LORA_ADAPTERS=f0=/models/runs/O5g9_ax9_exp2w_f0/adapter_ep3,f1=/models/runs/O5g9_ax9_exp2w_f1/adapter_ep3,f2=/models/runs/O5g9_ax9_exp2w_f2/adapter_ep3,f3=/models/runs/O5g9_ax9_exp2w_f3/adapter_ep3 \
      -v /data/models/aneurysm_lora:/models:ro -v $D/triton_cache:/cache/triton -v $D:$D \
      --entrypoint python rad_ai/aneurysm_lora:r3b-81dcdf7 server.py >/dev/null
    t0=$(date +%s)
    for i in $(seq 1 600); do
      curl -s -m 2 http://127.0.0.1:5018/health 2>/dev/null | grep -q '"loaded": true' && break
      sleep 1
    done
    echo "[lora_test] up in $(( $(date +%s) - t0 )) s: $(curl -s -m 2 http://127.0.0.1:5018/health)" ;;
  stop)
    $DC rm -f $N >/dev/null 2>&1; echo "[lora_test] stopped" ;;
  status)
    $DC ps --filter name=$N --format '{{.Names}} {{.Status}}'; curl -s -m 2 http://127.0.0.1:5018/health; echo ;;
esac
