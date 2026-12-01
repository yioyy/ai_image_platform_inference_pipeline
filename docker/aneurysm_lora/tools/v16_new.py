#!/usr/bin/env python3
"""Vessel16 of the NEW vessel (r3b gate vessel = newrange v3bn) for the 519 test cases, with the production Stage B2
code unchanged (inference.py: load_volume -> predict_vessel_16labels -> modify_vessel_16labels -> _save_nii_vessel).
The vessel mask stands in for MRA_BRAIN.nii.gz: _save_nii_vessel reads only its header (same grid as the MRA).
    python v16_new.py VESSEL_DIR OUT_DIR [SHARD NSHARDS]"""
import os
import shutil
import sys
import time

sys.path.insert(0, "/app")
import inference as I  # noqa: E402

src, out = sys.argv[1:3]
cases = sorted(f[:-7] for f in os.listdir(src) if f.endswith(".nii.gz"))
if len(sys.argv) > 4:
    cases = cases[int(sys.argv[3])::int(sys.argv[4])]
I.warmup_vessel16()
t0 = time.time()
for i, c in enumerate(cases, 1):
    dst = os.path.join(out, c, "Vessel_16.nii.gz")
    if os.path.exists(dst):
        continue
    pd_ = os.path.join(out, c + ".tmp")
    shutil.rmtree(pd_, ignore_errors=True)
    os.makedirs(os.path.join(pd_, "nnUNet"))
    shutil.copy(os.path.join(src, c + ".nii.gz"), os.path.join(pd_, "MRA_BRAIN.nii.gz"))
    shutil.copy(os.path.join(src, c + ".nii.gz"), os.path.join(pd_, "nnUNet", "Vessel.nii.gz"))
    image_arr, _, _ = I.load_volume(os.path.join(pd_, "MRA_BRAIN.nii.gz"), dtype="int16")
    v16, sp16, _ = I.load_volume(os.path.join(pd_, "nnUNet", "Vessel.nii.gz"), dtype="int16")
    v16labels = I.predict_vessel_16labels(v16, I._get_vessel16_serve(), sp16, verbose=False)
    v16labels, v16 = I.modify_vessel_16labels(v16labels, sp16)
    I._save_nii_vessel(pd_, image_arr, v16, v16labels, out_dir=pd_)
    os.makedirs(os.path.join(out, c), exist_ok=True)
    os.replace(os.path.join(pd_, "Vessel_16.nii.gz"), dst)
    shutil.rmtree(pd_)
    if i % 50 == 0 or i == len(cases):
        print("%d/%d %.1f s/case" % (i, len(cases), (time.time() - t0) / i), flush=True)
print("V16_DONE %d" % len(cases), flush=True)
