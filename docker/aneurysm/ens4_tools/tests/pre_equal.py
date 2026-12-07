"""CPU only (no GPU, no lock): ens_stage._preprocess_fast against the reference (nnU-Net run_case on files), array by
array, on the research inputs (REF_DIR) and on processed clinical cases (HOT folders: MRA, brain mask, Vessel16, vessel).
    python pre_equal.py REF_DIR N_REF [HOT_CASE_DIR ...]
"""
import json
import os
import sys
import time

import nibabel as nib
import numpy as np

sys.path.insert(0, "/app")
import ens_stage as E  # noqa: E402
import gate_r3b as G  # noqa: E402
from code_ai.inference import nnunet_predict  # noqa: E402,F401

ref, n_ref = sys.argv[1], int(sys.argv[2])
hot = sys.argv[3:]
tmp = "/work/tmp_pre_equal"
os.makedirs(tmp, exist_ok=True)
_, cm, _ = E._plans()
jobs = []
for c in open(os.path.join(ref, "cases.txt")).read().split()[:n_ref]:
    jobs.append(("ref:" + c, os.path.join(ref, "in", c + "_0000.nii.gz"), os.path.join(ref, "in", c + "_0001.nii.gz"),
                 os.path.join(ref, "ves_v3bn", c + ".nii.gz")))
for d in hot:
    name = os.path.basename(d.rstrip("/"))
    raw_img = nib.load(os.path.join(d, "MRA_BRAIN.nii.gz"))
    raw = np.asanyarray(raw_img.dataobj).astype(np.float32)
    brain = np.asanyarray(nib.load(os.path.join(d, "nnUNet", "brain_mask.nii.gz")).dataobj) > 0
    ch0 = E.custom_normalize_1(raw, mask=brain.astype(np.uint8)).astype(np.float32)
    ch1 = G.vessel4_on(nib.load(os.path.join(d, "Vessel_16.nii.gz")), raw_img).astype(np.float32)
    f0, f1 = os.path.join(tmp, name + "_0000.nii.gz"), os.path.join(tmp, name + "_0001.nii.gz")
    E._save_f32(ch0, raw_img, f0)
    E._save_f32(ch1, raw_img, f1)
    jobs.append(("hot:" + name, f0, f1, os.path.join(d, "nnUNet", "Vessel.nii.gz")))
bad = 0
print("PIECES_OK", E._pieces_ok(), "threads", E._threads(), flush=True)
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
for name, f0, f1, fm in jobs:
    ch0, ch1, mask = (np.asanyarray(nib.load(f).dataobj) for f in (f0, f1, fm))
    sp = E._sitk_spacing_zyx(f0)
    ok = E._fast_ok(mask, sp, cm.spacing)
    t = time.time()
    a = E._preprocess_fast(ch0, ch1, mask, sp)
    tf = time.time() - t
    t = time.time()
    b = E._preprocess_reference(f0, f1, fm)
    tr = time.time() - t
    same = dict(ch0=bool(np.array_equal(a[0][0], b[0][0])), ch1=bool(np.array_equal(a[0][1], b[0][1])),
                mask=bool(np.array_equal(a[1], b[1])), dtype=str(a[0].dtype) == str(b[0].dtype),
                spacing=list(a[2]["spacing"]) == list(b[2]["spacing"]),
                bbox=[list(x) for x in a[2]["bbox_used_for_cropping"]] == [list(x) for x in b[2]["bbox_used_for_cropping"]],
                shape0=tuple(a[2]["shape_before_cropping"]) == tuple(b[2]["shape_before_cropping"]),
                shape1=tuple(a[2]["shape_after_cropping_and_before_resampling"]) == tuple(b[2]["shape_after_cropping_and_before_resampling"]))
    # the way back: a made-up probability on the preprocessed grid, resized in pieces vs resampling_fn_probabilities
    rng = np.random.RandomState(1)
    p = np.zeros(a[0].shape[1:], np.float32)
    p[a[1]] = rng.rand(int(a[1].sum())).astype(np.float32)
    shp = tuple(int(v) for v in a[2]["shape_after_cropping_and_before_resampling"])
    t = time.time()
    if tuple(p.shape) != shp:
        with ThreadPoolExecutor(E._threads()) as pool:
            back = E._resize(p.astype(float), shp, 1, pool, E._threads()).astype(np.float32)
    else:
        back = p
    tb = time.time() - t
    t = time.time()
    back_ref = cm.resampling_fn_probabilities(p[None], shp, cm.spacing, a[2]["spacing"])[0]
    tbr = time.time() - t
    same["back"] = bool(np.array_equal(back, back_ref))
    same["back_s"] = [round(tb, 2), round(tbr, 2)]
    good = all(v for k, v in same.items() if k != "back_s")
    bad += not good
    print("PRE " + json.dumps(dict(case=name, fast_ok=ok, equal=good, detail=same, shape_in=list(ch0.shape), shape_pre=list(a[0].shape),
                                   spacing=[round(v, 4) for v in sp], fast_s=round(tf, 2), reference_s=round(tr, 2),
                                   ch0_maxdiff=float(np.abs(a[0][0] - b[0][0]).max()))), flush=True)
print("PRE_EQUAL_DONE cases %d not equal %d" % (len(jobs), bad), flush=True)
