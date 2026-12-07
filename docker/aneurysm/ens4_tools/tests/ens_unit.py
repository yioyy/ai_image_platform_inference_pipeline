"""Unit test (disposable inference_aneurysm container, inside with_gpu_lock.sh): ens_stage.predict_files on the RESEARCH
inputs of the test cases (ws2040 mutp test set: brain-normalised MRA, 4-territory label, v3bn vessel) against the
research ensemble probability (PyTorch, mean of the four members' own maps, ws2040 ens_eval_20261126/nr/ens_v3bn).
    python ens_unit.py REF_DIR OUT_DIR [N]
REF_DIR = {cases.txt, in/<case>_000{0,1}.nii.gz, ves_v3bn/<case>.nii.gz, ens_prob/<case>_Prob.nii.gz}
"""
import json
import logging
import os
import sys
import time

import nibabel as nib
import numpy as np
from scipy import ndimage

sys.path.insert(0, "/app")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s")
import ens_stage as E  # noqa: E402

ref, out = sys.argv[1], sys.argv[2]
cases = open(os.path.join(ref, "cases.txt")).read().split()
if len(sys.argv) > 3:
    cases = cases[:int(sys.argv[3])]
os.makedirs(out, exist_ok=True)
print("MISSING", E.missing(), flush=True)


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


rows = []
for c in cases:
    f0, f1 = (os.path.join(ref, "in", "%s_000%d.nii.gz" % (c, k)) for k in (0, 1))
    mask = os.path.join(ref, "ves_v3bn", c + ".nii.gz")
    if len(rows) < 3:
        # the patch-prompt table against patch_features itself, every patch of the case
        import torch
        arrs = [np.asanyarray(nib.load(f).dataobj) for f in (f0, f1, mask)]
        data, ves, _ = E._preprocess_fast(arrs[0], arrs[1], arrs[2], E._sitk_spacing_zyx(f0))
        _, _, _, keep, centers = E._window(data, ves)
        v4p = np.rint(data[1]).astype(np.int16)
        fr = E.vessel_crop_frame(v4p)
        t = time.time()
        ft = E._features_table(v4p, centers, fr, torch.device("cuda", 0))
        t1 = time.time() - t
        t = time.time()
        fs = E._features_scalar(v4p, centers, fr)
        print("FEATURES %s patches %d table %.2f s scalar %.2f s equal %s maxdiff %.3g" % (
            c, len(centers), t1, time.time() - t, bool(np.array_equal(ft, fs)), float(np.abs(ft - fs).max())), flush=True)
        del arrs, data, ves, v4p, ft, fs
    o = os.path.join(out, c + ".nii.gz")
    if os.path.exists(o):
        os.remove(o)
    t = time.time()
    T = E.predict_files(f0, f1, mask, o, f0)
    T["total"] = round(time.time() - t, 2)
    a = np.asanyarray(nib.load(o).dataobj).astype(np.float32)
    b = np.asanyarray(nib.load(os.path.join(ref, "ens_prob", c + "_Prob.nii.gz")).dataobj).astype(np.float32)
    d = np.abs(a - b)
    lab, n = ndimage.label(b > 0.1, structure=np.ones((3, 3, 3)))
    les = []
    if n:
        idx = np.arange(1, n + 1)
        mb = ndimage.maximum(b, lab, idx)
        ma = ndimage.maximum(a, lab, idx)
        for k in np.argsort(-mb)[:6]:
            les.append((round(float(mb[k]), 4), round(float(ma[k]), 4)))
    r = dict(case=c, shape=list(a.shape), max_diff=round(float(d.max()), 4), p999_diff=round(float(np.percentile(d[(a > 0.01) | (b > 0.01)], 99.9)), 4)
             if ((a > 0.01) | (b > 0.01)).any() else 0.0,
             vox05=[int((a > 0.5).sum()), int((b > 0.5).sum())], dice05=round(float(dice(a > 0.5, b > 0.5)), 4),
             vox01=[int((a > 0.1).sum()), int((b > 0.1).sum())], dice01=round(float(dice(a > 0.1, b > 0.1)), 4),
             top_ref_vs_new=les, timing=T)
    rows.append(r)
    print("CASE " + json.dumps(r), flush=True)
json.dump(rows, open(os.path.join(out, "unit.json"), "w"), indent=1)
print("UNIT_DONE", flush=True)
