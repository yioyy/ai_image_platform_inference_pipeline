#!/bin/bash
# ws2040 (2026-11-30): range-bottom A/B on the 55 cases where it differs. Variant min = brain range to min(SynthSeg,
# brain) (11-19 evaluation), variant line = to the aneurysm lower line (user, 11-30). Both: single gate vessel,
# Vessel16 of the gate vessel, LoRA (share vision, 4 panel workers), SHH table-A territory thresholds.
# 4 workers: (min, shard 0/1) on GPU 0/1, (line, shard 0/1) on GPU 2/3, each with its own judge service (port 5008+g).
#   bash ab_ws2040.sh            -> R/runs/{min,line}_{0,1}, logs in R/logs, AB_DONE marker
set -u
R=/media/12TB2/chuan/aiaa_fpfn/rangebase_ab_20261130
W=/media/12TB2/chuan/g5lora_ws
VPY=/home/chuan/anaconda3/envs/vlm/bin/python
mkdir -p $R/logs $R/runs
python3 - <<P
import json
c = json.load(open("$R/cases55.json"))
for k in (0, 1):
    json.dump(c[k::2], open("$R/cases55_s%d.json" % k, "w"), indent=1)
P
# judge services
for g in 0 1 2 3; do
  ( cd $R/tools/lora && CUDA_VISIBLE_DEVICES=$g HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 \
    LORA_PORT=$((5008 + g)) LORA_PRELOAD=1 LORA_SHARE_VISION=1 LORA_PANEL_WORKERS=4 \
    LORA_FONT=$W/aug/g5fp/fonts/msjh.ttc LORA_MODEL_DIR=$W/models/Qwen3.5-9B \
    LORA_ADAPTERS=f0=$W/runs/O5g9_ax9_exp2w_f0/adapter_ep3,f1=$W/runs/O5g9_ax9_exp2w_f1/adapter_ep3,f2=$W/runs/O5g9_ax9_exp2w_f2/adapter_ep3,f3=$W/runs/O5g9_ax9_exp2w_f3/adapter_ep3 \
    setsid nohup $VPY server.py > $R/logs/lora_$g.log 2>&1 < /dev/null & )
done
for g in 0 1 2 3; do
  for i in $(seq 1 600); do curl -s -m 2 http://127.0.0.1:$((5008 + g))/health | grep -q '"loaded": true' && break; sleep 2; done
  echo "judge $g: $(curl -s -m 2 http://127.0.0.1:$((5008 + g))/health)"
done
NN=/media/12TB1/docker/volumes/radai_volume_weights_nnunet/_data
run() {  # run <variant> <shard> <gpu>
  docker run --rm --name ab_$1_$2 -u $(id -u) --network host --gpus "device=$3" --entrypoint python \
    --env-file $R/tools/test_env.list -e HOME=/tmp -e ANEURYSM_PIPELINE=r3b -e ANEURYSM_GATE_RANGE_BASE=$1 \
    -e ANEURYSM_GATE_VESSEL_MODEL=/models_v3bn/nnUNet_results/Dataset141_VesselCV199v2BrainNorm/nnUNetTrainer__nnUNetPlans__3d_fullres \
    -e ANEURYSM_LOC_THRESHOLDS=ICA:0.87,MCA:0.85,ACA:0.66,posterior:0.81 -e ANEURYSM_LORA_URL=http://127.0.0.1:$((5008 + $3)) \
    -e NNUNET_TRT_PLAN_DIR=/opt/trt_engines \
    -v $R/tools/app_r3b:/app:ro -v $R/tools/code_ai_r3b:/opt/shh_aiplatform-david/brain-parcellation/code_ai:ro \
    -v $NN:/opt/shh_aiplatform-chuan/pipeline/chuan/code/nnUNet:ro \
    -v /media/12TB1/docker/volumes/radai_volume_weights/_data:/data/4TB/ai_pipeline/onnx_models:ro \
    -v $R/trt:/opt/trt_engines:ro \
    -v /home/chuan/ai_training_stage/mutp/experiments/vessel_v2_brainnorm_f0/nnUNet_results:/models_v3bn/nnUNet_results:ro \
    -v $R/tools/tests:/tests:ro -v /media/12TB2/chuan/aiaa_fpfn:/media/12TB2/chuan/aiaa_fpfn \
    -v /media/12TB2/chuan/Aneurysm_eval_ws2040:/media/12TB2/chuan/Aneurysm_eval_ws2040:ro \
    rad_ai/inference_aneurysm:latest /tests/run_cases.py $R/cases55_s$2.json $R/runs/$1_$2 > $R/logs/ab_$1_$2.log 2>&1
  echo "worker $1 $2 rc=$? $(grep -c 'CASE ' $R/logs/ab_$1_$2.log) cases"
}
run min 0 0 & run min 1 1 & run line 0 2 & run line 1 3 &
wait
# stop only this run's judges: server.py processes whose working folder is R/tools/lora (PIDs listed first)
for p in $(pgrep -u $(id -u) -f "[s]erver.py"); do
  [ "$(readlink /proc/$p/cwd)" = "$R/tools/lora" ] && echo "stop judge pid $p" && kill $p
done
touch $R/AB_DONE
echo AB_DONE
