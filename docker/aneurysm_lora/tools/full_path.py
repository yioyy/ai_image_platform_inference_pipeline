#!/usr/bin/env python3
"""Full-path smoke test (disposable inference_aneurysm container, inside with_gpu_lock.sh): preprocess -> inference ->
postprocess on real platform cases, the way server.py calls them, into a scratch folder.
Nothing reaches the platform: AI_APP_INFERENCE_COMPLETE is unset (both notifiers skip), RADX_UPLOAD_DIR points into
the scratch folder. SynthSeg is not called (the test holds the GPU lock the SynthSeg service would wait for): the
case's production SynthSeg folder (same MRA input) is copied in after preprocess, and _call_synthseg returns it.
    python full_path.py CASES_JSON OUT_ROOT     CASES_JSON = [{"case", "mra", "dicom", "synthseg_dir"}]
Env ANEURYSM_PIPELINE selects legacy / r3b.
"""
import glob
import json
import logging
import os
import re
import shutil
import sys
import time

cases = json.load(open(sys.argv[1]))
root = os.path.realpath(sys.argv[2])
# Hard stops, not asserts (python -O drops those): nothing of this test may reach the platform.
SCRATCH = "/data/tmp/"                 # the only place this test writes (OUT_ROOT strictly below it)
if os.environ.get("AI_APP_INFERENCE_COMPLETE") or os.environ.get("UPLOAD_DATA_JSON_URL"):
    sys.exit("platform URLs must be unset in this test")
if not root.startswith(SCRATCH) or root.count(os.sep) < 4:
    sys.exit("OUT_ROOT must be a folder below %s, got %s" % (SCRATCH, root))
UPLOAD = os.path.join(root, "upload")
if os.environ.get("RADX_UPLOAD_DIR") != UPLOAD:
    sys.exit("RADX_UPLOAD_DIR must be exactly %s" % UPLOAD)
SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
for c in cases:
    if not SAFE.match(c["case"]) or ".." in c["case"]:
        sys.exit("unsafe case id: %r" % c["case"])
if os.environ.get("FULL_PATH_CHECK_ONLY") == "1":
    print("GUARDS_OK")
    sys.exit(0)
os.makedirs(root, exist_ok=True)
for sub in ("upload", "Deep_Aneurysm", "output"):
    q = os.path.join(root, sub)
    if os.path.islink(q):
        sys.exit("%s is a symlink" % q)
# a fresh upload folder every run: nothing in it (no symlink to a live folder) predates this run
if os.path.isdir(UPLOAD):
    shutil.rmtree(UPLOAD)
os.makedirs(UPLOAD)
sys.path.insert(0, "/app")
import inference as I  # noqa: E402
import preprocess as PRE  # noqa: E402
import postprocess as POST  # noqa: E402
from code_ai.inference.nnunet_predict import warmup  # noqa: E402


def _no_notify(*a, **k):
    logging.getLogger("full_path").info("platform notify suppressed (%s)", a[1] if len(a) > 1 else "")


# postprocess calls the completion notifier at the end of every run, so these record instead of raising.
# preprocess imports _notify_platform_failed from postprocess at call time, so patching the module covers both
POST._notify_platform_complete = _no_notify
POST._notify_platform_failed = _no_notify
os.makedirs(root, exist_ok=True)
NN = "/opt/shh_aiplatform-chuan/pipeline/chuan/code/nnUNet/nnUNet_results"
B = NN + "/Dataset134_DeepMRABrain/nnUNetTrainer__nnUNetPlans__3d_fullres"
V = NN + "/Dataset135_DeepMRAVessel/nnUNetTrainer__nnUNetPlans__3d_fullres"
A = NN + "/Dataset080_DeepAneurysm/nnUNetTrainer__nnUNetPlans__3d_fullres"
CODE = "/opt/shh_aiplatform-chuan/pipeline/chuan/code"     # has png/MIP_Pitch.png, MIP_Yaw.png (Stage D landmarks)


def fake_call(process_dir, study_id, url, timeout=300.0):
    d = os.path.join(process_dir, "synthseg")
    return {"synthseg33_native": os.path.join(d, "MRA_BRAIN_synthseg33_native.nii.gz")}


I._call_synthseg = fake_call
fmt = logging.Formatter("%(asctime)s [%(name)s] %(levelname)s %(message)s")
root_log = logging.getLogger()
root_log.setLevel(logging.INFO)
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(fmt)
root_log.addHandler(sh)

t = time.time()
specs = [(B, (0,), "checkpoint_best.pth", "plans.json", 3), (A, (13,), "checkpoint_best.pth", "nnUNetPlans_5L-b900.json", 3)]
if os.environ.get("ANEURYSM_PIPELINE") != "r3b":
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
    out = os.path.join(root, "output", c["case"])
    for d in (pd_, out):
        if os.path.exists(d):
            shutil.rmtree(d)
    os.makedirs(out)
    os.makedirs(pd_)
    fh = logging.FileHandler(os.path.join(root, c["case"] + ".log"))
    fh.setFormatter(fmt)
    root_log.addHandler(fh)
    r = dict(case=c["case"])
    t0 = time.time()
    r["pre"] = PRE.aneurysm_preprocess(c["case"], c["mra"], c["dicom"], pd_)
    r["pre_s"] = round(time.time() - t0, 1)
    if r["pre"]:
        shutil.copytree(c["synthseg_dir"], os.path.join(pd_, "synthseg"))
        t1 = time.time()
        r["inf"] = I.aneurysm_inference(pd_, B, V, A, gpu_id=0, code_dir=CODE, dicom_dir=c["dicom"])
        r["inf_s"] = round(time.time() - t1, 1)
        if r["inf"]:
            t2 = time.time()
            r["post"] = POST.aneurysm_postprocess(c["case"], pd_, out, group_id=56)
            r["post_s"] = round(time.time() - t2, 1)
    root_log.removeHandler(fh)
    fh.close()
    nn = os.path.join(pd_, "nnUNet")
    pj = os.path.join(nn, "rdx_aneurysm_pred_json.json")
    if os.path.exists(pj):
        d = json.load(open(pj))
        r["detections"] = len(d.get("detections") or [])
        r["det_keys"] = sorted({k for x in d.get("detections") or [] for k in x})
        r["json_keys"] = sorted(d)
    r["dicom_seg"] = sorted(os.path.basename(p) for p in glob.glob(os.path.join(nn, "Dicom", "Dicom-Seg", "*")))
    r["mip"] = [n for n in ("MIP_Pitch", "MIP_Yaw") if os.path.isdir(os.path.join(nn, "Dicom", n))]
    r["output"] = sorted(os.listdir(out))
    gate = os.path.join(nn, "aneurysm_gate.json")
    if os.path.exists(gate):
        r["gate"] = json.load(open(gate))
    res.append(r)
    print("CASE %s pre=%s inf=%s post=%s det=%s seg=%d %.1f s" % (c["case"], r.get("pre"), r.get("inf"), r.get("post"),
          r.get("detections"), len(r["dicom_seg"]), time.time() - t0), flush=True)
json.dump(res, open(os.path.join(root, "full_path.json"), "w"), indent=1, default=str)
print("RUN_DONE", flush=True)
