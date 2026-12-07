"""Unit test (disposable container, inside with_gpu_lock.sh): a member that returns a NaN or an infinity must make
ens_stage raise and publish nothing; the same case then runs normally again, and its stored file is float32 and reads
back as the values computed.
    python ens_fault.py REF_DIR OUT_DIR
"""
import os
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, "/app")
import ens_stage as E  # noqa: E402

ref, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
c = open(os.path.join(ref, "cases.txt")).read().split()[3]
f0, f1 = (os.path.join(ref, "in", "%s_000%d.nii.gz" % (c, k)) for k in (0, 1))
mask = os.path.join(ref, "ves_v3bn", c + ".nii.gz")
o = os.path.join(out, c + ".nii.gz")
orig = E._Engine.__call__
bad = 0
for name, fault in (("nan", float("nan")), ("inf", float("inf"))):
    if os.path.exists(o):
        os.remove(o)
    state = {"n": 0}

    def faulty(self, x, pv, fault=fault, state=state):
        r = orig(self, x, pv)
        state["n"] += 1
        if self.name == "sz1r" and state["n"] > 8:      # one member, after a few good batches: one patch's centre
            r = r.clone()
            r[0, 1, 8, 16, 16] = fault
        return r
    E._Engine.__call__ = faulty
    try:
        E.predict_files(f0, f1, mask, o, f0)
        res = "NOT RAISED"
    except RuntimeError as exc:
        res = "raised: %s" % exc
    finally:
        E._Engine.__call__ = orig
    left = [n for n in os.listdir(out) if n.startswith(c)]
    ok = res.startswith("raised") and not left
    bad += not ok
    print("FAULT %s -> %s | files left %s | %s" % (name, res, left, "OK" if ok else "BAD"), flush=True)
# plans.json of "another model": same patch and channels, another spacing / another axis order -> must be refused
import json  # noqa: E402
good_dir = E.ens_dir()
for name, change in (("spacing", lambda p: p["configurations"]["3d_fullres"].__setitem__("spacing", [0.8, 0.4492, 0.4492])),
                     ("transpose", lambda p: p.__setitem__("transpose_forward", [2, 1, 0])),
                     ("normalization", lambda p: p["configurations"]["3d_fullres"].__setitem__("normalization_schemes", ["ZScoreNormalization", "NoNormalization"]))):
    d = os.path.join(out, "plans_" + name)
    os.makedirs(d, exist_ok=True)
    p = json.load(open(os.path.join(good_dir, "plans.json")))
    change(p)
    json.dump(p, open(os.path.join(d, "plans.json"), "w"))
    open(os.path.join(d, "dataset.json"), "w").write(open(os.path.join(good_dir, "dataset.json")).read())
    for n in ["testvec.npz"] + ["m_%s.plan" % m for m in E.members()]:
        dst = os.path.join(d, n)
        if not os.path.lexists(dst):
            os.symlink(os.path.join(good_dir, n), dst)
    os.environ["ANEURYSM_ENS_DIR"] = d
    if os.path.exists(o):
        os.remove(o)
    try:
        E.predict_files(f0, f1, mask, o, f0)
        res = "NOT RAISED"
    except RuntimeError as exc:
        res = "raised: %s" % str(exc)[:160]
    ok = res.startswith("raised") and not os.path.exists(o) and E.missing() == []
    bad += not ok
    print("PLANS %s -> %s | %s" % (name, res, "OK" if ok else "BAD"), flush=True)
# an engine that is not its member's (same interface, so only what it computes tells): every member's file replaced in
# turn by another member's, incl. the nearest pairs (pl2 <-> ps1 same architecture, sz1r <-> szcF same run continued);
# and test vectors that are not the approved ones. All must be refused before anything is predicted.
swaps = [("pl2", "ps1"), ("ps1", "pl2"), ("sz1r", "szcF"), ("szcF", "sz1r"), ("pl2", "sz1r")]
for k, (victim, donor) in enumerate(swaps + [("testvec", None)]):
    d = os.path.join(out, "eng_%d_%s" % (k, victim))
    os.makedirs(d, exist_ok=True)
    for n in ("plans.json", "dataset.json"):
        open(os.path.join(d, n), "w").write(open(os.path.join(good_dir, n)).read())
    if victim == "testvec":         # the same arrays saved again: another file, another md5
        v = np.load(os.path.join(good_dir, "testvec.npz"))
        np.savez(os.path.join(d, "testvec.npz"), **{key: v[key] for key in v.files})
    elif not os.path.lexists(os.path.join(d, "testvec.npz")):
        os.symlink(os.path.join(good_dir, "testvec.npz"), os.path.join(d, "testvec.npz"))
    for m in E.members():
        dst = os.path.join(d, "m_%s.plan" % m)
        if not os.path.lexists(dst):
            os.symlink(os.path.join(good_dir, "m_%s.plan" % (donor if m == victim else m)), dst)
    os.environ["ANEURYSM_ENS_DIR"] = d
    if os.path.exists(o):
        os.remove(o)
    try:
        E.predict_files(f0, f1, mask, o, f0)
        res = "NOT RAISED"
    except RuntimeError as exc:
        res = "raised: %s" % str(exc)[-150:]
    ok = res.startswith("raised") and not os.path.exists(o) and E.missing() == []
    bad += not ok
    print("ENGINE %s%s -> %s | %s" % (victim, " <- " + donor if donor else " re-saved", res, "OK" if ok else "BAD"), flush=True)
os.environ["ANEURYSM_ENS_DIR"] = good_dir
T = E.predict_files(f0, f1, mask, o, f0)
im = nib.load(o)
a = np.asanyarray(im.dataobj)
ok = str(im.header.get_data_dtype()) == "float32" and a.dtype == np.float32 and abs(float(a.max()) - T["max_prob"]) < 1e-4
bad += not ok
print("NORMAL after the faults: stored %s, read %s, max %.6f (computed %.4f) | %s" % (im.header.get_data_dtype(), a.dtype, float(a.max()), T["max_prob"],
                                                                                     "OK" if ok else "BAD"), flush=True)
print("FAULT_DONE bad=%d" % bad, flush=True)
