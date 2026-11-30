#!/bin/bash
# Leak hunt (run inside with_gpu_lock.sh): judge service alone (park mode, 4 panel workers, 40 GB memory cap), replay the
# saved /judge requests of a finished run twice, RSS of every process in the container after each request.
#   replay_rss.sh <run root> [panel workers]
set -u
RUN=$1; WK=${2:-4}
D=/data/tmp/lora_dev; N=lora_replay
docker --context default rm -f $N >/dev/null 2>&1
docker --context default run -d --name $N -u 1000 --network host --shm-size=4g --memory=40g --gpus "device=0" \
  -e HOME=/tmp -e USER=lora -e LOGNAME=lora -e MPLCONFIGDIR=/tmp/mpl -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -e TRITON_CACHE_DIR=/data/tmp/lora_val/triton_cache -e HF_HUB_OFFLINE=1 -e LORA_PORT=5008 -e LORA_PRELOAD=1 -e MALLOC_ARENA_MAX=2 \
  -e LORA_SHARE_VISION=1 -e LORA_PANEL_WORKERS=$WK -e LORA_PARK=cpu \
  -e LORA_FONT=/models/aug/g5fp/fonts/msjh.ttc -e LORA_MODEL_DIR=/models/models/Qwen3.5-9B-nf4 \
  -e LORA_ADAPTERS=f0=/models/runs/O5g9_ax9_exp2w_f0/adapter_ep3,f1=/models/runs/O5g9_ax9_exp2w_f1/adapter_ep3,f2=/models/runs/O5g9_ax9_exp2w_f2/adapter_ep3,f3=/models/runs/O5g9_ax9_exp2w_f3/adapter_ep3 \
  -v $D/aneurysm_lora:/app/aneurysm_lora:ro -v /data/models/aneurysm_lora:/models:ro -v /data/tmp/lora_val:/data/tmp/lora_val \
  -w /app/aneurysm_lora --entrypoint python rad_ai/aneurysm_lora:dev-20261130 server.py >/dev/null
for i in $(seq 1 300); do curl -s -m 2 http://127.0.0.1:5008/health 2>/dev/null | grep -q '"on_gpu": false' && break; sleep 1; done
rss() { docker --context default exec $N sh -c 'for p in /proc/[0-9]*; do n=$(tr "\0" " " < $p/cmdline | cut -c1-40); r=$(awk "/VmRSS/{print \$2}" $p/status 2>/dev/null); [ -n "$r" ] && echo "$((r/1024))MB:$n"; done' | sort -t: -k1 -rn | head -6 | tr "\n" "|"; echo; }
echo "start: $(rss)"
for pass in 1 2; do
  for f in $RUN/Deep_Aneurysm/*/nnUNet/LoRA/lora_judge.json; do
    python3 -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1]))['request']))" $f > /tmp/replay_req.json
    curl -s -m 600 -X POST -H "Content-Type: application/json" --data @/tmp/replay_req.json http://127.0.0.1:5008/judge \
      | python3 -c "import json,sys; d=json.load(sys.stdin); print('ok' if d.get('ok') else d)" | tr "\n" " "
    sleep 6
    echo "pass $pass $(basename $(dirname $(dirname $(dirname $f)))): $(rss)"
  done
done
docker --context default stats --no-stream --format "{{.Name}} {{.MemUsage}}" $N
docker --context default logs $N 2>&1 | grep -i -E "error|warn|killed" | tail -5
docker --context default rm -f $N >/dev/null
