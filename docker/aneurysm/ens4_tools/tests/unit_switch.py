"""No GPU, no container needed (numpy, scipy, nibabel): which model r3b_stage.stage_c_model() picks for each
configuration, and that a bad configuration never selects ens4.
    python unit_switch.py APP_DIR      (APP_DIR holds r3b_stage.py, gate_r3b.py, ens_stage.py)
"""
import os
import sys
import tempfile

sys.path.insert(0, sys.argv[1])
import r3b_stage as R  # noqa: E402

good = tempfile.mkdtemp()
for n in ("plans.json", "dataset.json", "testvec.npz", "m_pl2.plan", "m_ps1.plan", "m_sz1r.plan", "m_szcF.plan"):
    open(os.path.join(good, n), "w").write("x")
part = tempfile.mkdtemp()
for n in ("plans.json", "dataset.json", "testvec.npz", "m_pl2.plan"):
    open(os.path.join(part, n), "w").write("x")
KEYS = ("ANEURYSM_MODEL", "ANEURYSM_ENS_DIR", "ANEURYSM_ENS_MEMBERS", "ANEURYSM_ENS_LOC_THRESHOLDS", "NNUNET_BACKEND", "NNUNET_TRT_PLAN_DIR")
T = "ICA:0.9,MCA:0.9,ACA:0.7,posterior:0.7"
CASES = [
    ("unset", {}, "single", False),
    ("single", dict(ANEURYSM_MODEL="single"), "single", False),
    ("ens4 ready", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt"), "ens4", False),
    ("ENS4 upper case", dict(ANEURYSM_MODEL=" ENS4 ", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt"), "ens4", False),
    ("unknown model name", dict(ANEURYSM_MODEL="ens5", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt"), "single", True),
    ("not TensorRT", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="warm"), "single", True),
    ("backend unset", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good), "single", True),
    ("folder missing", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good + "_no", NNUNET_BACKEND="trt"), "single", True),
    ("engines missing", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=part, NNUNET_BACKEND="trt"), "single", True),
    ("threshold nan", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_LOC_THRESHOLDS="ICA:nan,MCA:0.9,ACA:0.7,posterior:0.7"), "single", True),
    ("threshold inf", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_LOC_THRESHOLDS="ICA:inf,MCA:0.9,ACA:0.7,posterior:0.7"), "single", True),
    ("threshold 1.5", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_LOC_THRESHOLDS="ICA:1.5,MCA:0.9,ACA:0.7,posterior:0.7"), "single", True),
    ("threshold 0", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_LOC_THRESHOLDS="ICA:0,MCA:0.9,ACA:0.7,posterior:0.7"), "single", True),
    ("threshold missing one", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_LOC_THRESHOLDS="ICA:0.9,MCA:0.9,ACA:0.7"), "single", True),
    ("threshold extra one", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_LOC_THRESHOLDS=T + ",PCA:0.5"), "single", True),
    ("threshold territory twice", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_LOC_THRESHOLDS="ICA:nan,ICA:0.9,MCA:0.9,ACA:0.7,posterior:0.7"), "single", True),
    ("threshold same value twice", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_LOC_THRESHOLDS=T + ",ICA:0.9"), "single", True),
    ("threshold with spaces", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_LOC_THRESHOLDS=" ICA : 0.9 , MCA:0.9, ACA:0.7 ,posterior:0.7"), "ens4", False),
    ("threshold garbage", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_LOC_THRESHOLDS="0.9"), "single", True),
    ("thresholds given", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_LOC_THRESHOLDS=T), "ens4", False),
    ("two members, no thresholds", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_MEMBERS="pl2,ps1"), "single", True),
    ("two members, thresholds", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_MEMBERS="pl2,ps1", ANEURYSM_ENS_LOC_THRESHOLDS=T), "ens4", False),
    ("unknown member", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_MEMBERS="pl2,xyz", ANEURYSM_ENS_LOC_THRESHOLDS=T), "single", True),
    ("member twice", dict(ANEURYSM_MODEL="ens4", ANEURYSM_ENS_DIR=good, NNUNET_BACKEND="trt", ANEURYSM_ENS_MEMBERS="pl2,pl2", ANEURYSM_ENS_LOC_THRESHOLDS=T), "single", True),
]
bad = 0
for name, env, want, noted in CASES:
    for k in KEYS:
        os.environ.pop(k, None)
    os.environ.update(env)
    model, note = R.stage_c_model()
    ok = model == want and (note is not None) == noted
    bad += not ok
    print("%-28s -> %-6s %s%s" % (name, model, "OK" if ok else "BAD (want %s)" % want, "  | " + note[:110] if note else ""))
print("UNIT_SWITCH bad=%d of %d" % (bad, len(CASES)))
sys.exit(1 if bad else 0)
