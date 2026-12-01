#!/bin/bash
# run inside with_gpu_lock.sh: (a) judge down, (b) partial judge answer, (c) normal, on 2 cases each
set -u
D=/data/tmp/lora_dev; V=/data/tmp/lora_val
python3 -c "import json; c=json.load(open('$V/cases_val12.json')); json.dump([x for x in c if x['case'].startswith(('00096072','00130149'))], open('$V/cases_fail2.json','w'))"
echo "== (a) judge down"
NO_LORA_SERVICE=1 LORA_URL=http://127.0.0.1:5999 $D/tests/e2e.sh r3b $V/cases_fail2.json $V/runs/fail_down keep | grep -E "CASE|RUN_DONE"
docker --context default rm -f fake_judge >/dev/null 2>&1
docker --context default run -d --name fake_judge -u 1000 --network host -v $D/tests:/tests:ro rad_ai/aneurysm_lora:dev-20261130 python /tests/fake_judge.py >/dev/null; sleep 3
echo "== (b) partial answer"
NO_LORA_SERVICE=1 LORA_URL=http://127.0.0.1:5009 $D/tests/e2e.sh r3b $V/cases_fail2.json $V/runs/fail_partial keep | grep -E "CASE|RUN_DONE"
docker --context default rm -f fake_judge >/dev/null 2>&1
echo "== (c) normal"
LORA_SHARE_VISION=1 LORA_PANEL_WORKERS=4 LORA_MODEL=Qwen3.5-9B-nf4 $D/tests/e2e.sh r3b $V/cases_fail2.json $V/runs/fix_normal | grep -E "CASE|RUN_DONE|lora service"
python3 - <<'P'
import json
V="/data/tmp/lora_val/runs"
for run in ("fail_down", "fail_partial", "fix_normal", "r3b_1"):
    for c in ("00096072_20221217_MR_21111230055", "00130149_20230617_MR_21206160026"):
        g = json.load(open(f"{V}/{run}/Deep_Aneurysm/{c}/nnUNet/aneurysm_gate.json"))
        print(run, c[:8], "lora:", g["lora"].get("status"), g["lora"].get("fallback"), "| v4 dropped:", (g.get("fallback_v4") or {}).get("dropped"),
              "| kills:", [x["label"] for x in g["lesions"] if x.get("lora_kill")], "| final:", [x.get("final_label") for x in g["lesions"]])
P
