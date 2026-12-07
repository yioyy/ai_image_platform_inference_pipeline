"""Which of the pipeline's own inputs moves the ensemble away from the research result? (disposable container, inside
with_gpu_lock.sh.) For each case the ensemble runs on the research inputs with ONE of them replaced by the pipeline's:
  ch0   the brain-normalised MRA made with the pipeline's Stage A brain mask (the research set used an older brain mask)
  ch1   the 4-territory label from Vessel16 of the pipeline's (new, v3bn) vessel (research: the test set's own
        4-territory label, from the first-version vessel)
  mask  the pipeline's gate vessel (research: newrange_20261118/v3bn/vessel)
  all   all three = what ens4 runs on in production
and every result is compared with the research ensemble map, cluster by cluster (clusters of either map > 0.1 whose
highest probability reaches 0.3 in one of them).
    python attrib.py REF_DIR E2E_RUN_ROOT OUT_DIR N_CASES
E2E_RUN_ROOT = .../e2e/<tag> of an ens4 run of the same cases (MRA, brain mask, Vessel16, gate vessel are read there).
"""
import glob
import json
import os
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.path.insert(0, "/app")
import ens_stage as E  # noqa: E402
import gate_r3b as G  # noqa: E402

ref, run, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
os.makedirs(out, exist_ok=True)
K = np.ones((3, 3, 3))
cases = open(os.path.join(ref, "cases.txt")).read().split()[:n]
stats = {}
for c in cases:
    d = glob.glob(os.path.join(run, "c*", "Deep_Aneurysm", c))
    if not d:
        print("skip", c)
        continue
    d = d[0]
    R = dict(ch0=os.path.join(ref, "in", c + "_0000.nii.gz"), ch1=os.path.join(ref, "in", c + "_0001.nii.gz"),
             mask=os.path.join(ref, "ves_v3bn", c + ".nii.gz"))
    raw_img = nib.load(os.path.join(d, "MRA_BRAIN.nii.gz"))
    raw = np.asanyarray(raw_img.dataobj).astype(np.float32)
    brain = np.asanyarray(nib.load(os.path.join(d, "nnUNet", "brain_mask.nii.gz")).dataobj) > 0
    P = dict(ch0=os.path.join(out, c + "_p0.nii.gz"), ch1=os.path.join(out, c + "_p1.nii.gz"),
             mask=os.path.join(d, "Vessel", "DeepAneurysm_00001_0000.nii.gz"))
    E._save_f32(E.custom_normalize_1(raw, mask=brain.astype(np.uint8)), raw_img, P["ch0"])
    E._save_f32(G.vessel4_on(nib.load(os.path.join(d, "Vessel_16.nii.gz")), raw_img), raw_img, P["ch1"])
    # how far apart the inputs themselves are
    a0, b0 = (np.asanyarray(nib.load(x).dataobj) for x in (P["ch0"], R["ch0"]))
    a1, b1 = (np.asanyarray(nib.load(x).dataobj) for x in (P["ch1"], R["ch1"]))
    am, bm = (np.asanyarray(nib.load(x).dataobj) > 0 for x in (P["mask"], R["mask"]))
    ves = bm | am
    info = dict(case=c, ch0_ratio_in_vessel=round(float(np.median(a0[bm] / np.maximum(b0[bm], 1e-6))), 4),
                ch1_same_in_research_vessel=round(float((a1[bm] == b1[bm]).mean()), 4),
                ch1_labelled=[int((a1 > 0).sum()), int((b1 > 0).sum())],
                mask_voxels=[int(am.sum()), int(bm.sum())], mask_dice=round(float(2.0 * (am & bm).sum() / (am.sum() + bm.sum())), 4))
    b = np.asanyarray(nib.load(os.path.join(ref, "ens_prob", c + "_Prob.nii.gz")).dataobj).astype(np.float32)
    for var in ("none", "ch0", "ch1", "mask", "all"):
        use = {k: (P[k] if var in (k, "all") else R[k]) for k in ("ch0", "ch1", "mask")}
        o = os.path.join(out, "%s_%s.nii.gz" % (c, var))
        E.predict_files(use["ch0"], use["ch1"], use["mask"], o, R["ch0"])
        a = np.asanyarray(nib.load(o).dataobj).astype(np.float32)
        lab, k = ndimage.label((a > 0.1) | (b > 0.1), structure=K)
        dd = []
        if k:
            idx = np.arange(1, k + 1)
            ma, mb = ndimage.maximum(a, lab, idx), ndimage.maximum(b, lab, idx)
            dd = [float(x - y) for x, y in zip(ma, mb) if max(x, y) >= 0.3]
        stats.setdefault(var, []).extend(dd)
        info[var] = dict(n=len(dd), max_abs=round(max([abs(x) for x in dd] or [0]), 4), over_005=int(sum(abs(x) > 0.05 for x in dd)))
        os.remove(o)
    print("ATTRIB " + json.dumps(info), flush=True)
    for f in (P["ch0"], P["ch1"]):
        os.remove(f)
print()
for var in ("none", "ch0", "ch1", "mask", "all"):
    v = np.array(stats.get(var, [0.0]))
    print("SUMMARY %-5s clusters %d | mean %+.4f | |diff| median %.4f, p90 %.4f, max %.4f | > 0.05: %d" % (
        var, len(v), v.mean(), np.median(np.abs(v)), np.percentile(np.abs(v), 90), np.abs(v).max(), int((np.abs(v) > 0.05).sum())))
print("ATTRIB_DONE")
