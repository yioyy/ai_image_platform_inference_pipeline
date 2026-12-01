#!/usr/bin/env python3
"""Test driver (disposable inference_aneurysm container): run aneurysm_inference on prepared cases, warm like the server
(3 nnU-Net models + vessel16 loaded once, gate vessel once), one process for all cases, per-case wall time and stage log.
SynthSeg is not called: _call_synthseg is replaced by the case's existing SynthSeg file (test only; the live SynthSeg
service takes the shared GPU lock itself, which this test holds).
    python run_cases.py CASES_JSON OUT_ROOT     CASES_JSON = [{"case", "image", "synthseg"}]
Env ANEURYSM_PIPELINE selects legacy / r3b.
"""
import json
import logging
import os
import shutil
import sys
import time

sys.path.insert(0, "/app")
import inference as I  # noqa: E402
from code_ai.inference.nnunet_predict import warmup  # noqa: E402

cases = json.load(open(sys.argv[1]))
root = sys.argv[2]
os.makedirs(root, exist_ok=True)
NN = "/opt/shh_aiplatform-chuan/pipeline/chuan/code/nnUNet/nnUNet_results"
B = NN + "/Dataset134_DeepMRABrain/nnUNetTrainer__nnUNetPlans__3d_fullres"
V = NN + "/Dataset135_DeepMRAVessel/nnUNetTrainer__nnUNetPlans__3d_fullres"
A = NN + "/Dataset080_DeepAneurysm/nnUNetTrainer__nnUNetPlans__3d_fullres"
SYN = {}


def fake_call(process_dir, study_id, url, timeout=300.0):
    return {"synthseg33_native": SYN[study_id]}


I._call_synthseg = fake_call
fmt = logging.Formatter("%(asctime)s [%(name)s] %(levelname)s %(message)s")
root_log = logging.getLogger()
root_log.setLevel(logging.INFO)
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(fmt)
root_log.addHandler(sh)

t = time.time()
specs = [(B, (0,), "checkpoint_best.pth", "plans.json", 3), (A, (13,), "checkpoint_best.pth", "nnUNetPlans_5L-b900.json", 3)]
if os.environ.get("ANEURYSM_PIPELINE") != "r3b":          # r3b runs the gate vessel only, never Dataset135
    specs.append((V, (0,), "checkpoint_best.pth", "plans.json", 3))
else:
    specs.append((os.environ["ANEURYSM_GATE_VESSEL_MODEL"], (0,), os.environ.get("ANEURYSM_GATE_VESSEL_CKPT", "checkpoint_final.pth"),
                  "plans.json", 3))
warmup(specs)
I.warmup_vessel16()
print("WARMUP %.1f s" % (time.time() - t), flush=True)
res = []
for c in cases:
    pd_ = os.path.join(root, "Deep_Aneurysm", c["case"])
    if os.path.exists(pd_):
        shutil.rmtree(pd_)
    os.makedirs(os.path.join(pd_, "synthseg"))
    shutil.copy(c["image"], os.path.join(pd_, "MRA_BRAIN.nii.gz"))
    syn = os.path.join(pd_, "synthseg", c["case"] + "_synthseg33_native.nii.gz")
    shutil.copy(c["synthseg"], syn)
    SYN[c["case"]] = syn
    fh = logging.FileHandler(os.path.join(pd_, "inference.log"))
    fh.setFormatter(fmt)
    root_log.addHandler(fh)
    t0 = time.time()
    ok = I.aneurysm_inference(pd_, B, V, A, gpu_id=0, code_dir="/tmp/code_dir", dicom_dir="")
    sec = time.time() - t0
    root_log.removeHandler(fh)
    fh.close()
    gate = os.path.join(pd_, "nnUNet", "aneurysm_gate.json")
    res.append(dict(case=c["case"], ok=ok, sec=round(sec, 1), gate=json.load(open(gate)) if os.path.exists(gate) else None))
    print("CASE %s ok=%s %.1f s" % (c["case"], ok, sec), flush=True)
json.dump(res, open(os.path.join(root, "run_cases.json"), "w"), indent=1, default=str)
print("RUN_DONE", flush=True)
