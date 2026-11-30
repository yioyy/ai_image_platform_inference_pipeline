#!/usr/bin/env python3
"""Two r3b runs of the same cases must give the same result: gate vessel, probability, final lesions, LoRA scores.
    python compare_runs.py RUN_A RUN_B"""
import json
import os
import sys

import nibabel as nib
import numpy as np

A, B = sys.argv[1:3]
bad = 0
for case in sorted(os.listdir(os.path.join(A, "Deep_Aneurysm"))):
    na, nb = (os.path.join(r, "Deep_Aneurysm", case, "nnUNet") for r in (A, B))
    a = lambda d, f: np.asanyarray(nib.load(os.path.join(d, f)).dataobj)  # noqa: E731
    ves = int((a(na, "Vessel_gate.nii.gz") != a(nb, "Vessel_gate.nii.gz")).sum())
    prob = float(np.abs(a(na, "Prob.nii.gz").astype(np.float32) - a(nb, "Prob.nii.gz").astype(np.float32)).max())
    pred = int((a(na, "Pred.nii.gz") != a(nb, "Pred.nii.gz")).sum())
    ga, gb = (json.load(open(os.path.join(d, "aneurysm_gate.json"))) for d in (na, nb))
    la = [(x["label"], x.get("lora_scores"), x.get("final_label")) for x in ga["lesions"]]
    lb = [(x["label"], x.get("lora_scores"), x.get("final_label")) for x in gb["lesions"]]
    same = ves == 0 and prob == 0 and pred == 0 and la == lb
    bad += not same
    print("%s gate_vessel_diff=%d prob_maxdiff=%.6f pred_diff=%d lesions_same=%s %s" % (case, ves, prob, pred, la == lb,
                                                                                      "" if same else "<-- DIFFERENT"))
print("RUNS_SAME %d / %d" % (len(os.listdir(os.path.join(A, "Deep_Aneurysm"))) - bad, len(os.listdir(os.path.join(A, "Deep_Aneurysm")))))
