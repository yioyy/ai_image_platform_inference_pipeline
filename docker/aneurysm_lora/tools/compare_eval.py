#!/usr/bin/env python3
"""Compare an r3b run (run_cases.py output) with the 11-19 evaluation of the same cases (valref bundle, tag v3bn,
R3b with the SHH table-A territory thresholds).
    python compare_eval.py VALREF RUN_ROOT OUT_CSV
"""
import json
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd

VAL, RUN, OUT = sys.argv[1:4]
TH = {"ICA": 0.87, "MCA": 0.85, "ACA": 0.66, "posterior": 0.81}
TER = {1: "ICA", 2: "MCA", 3: "ACA", 4: "posterior"}
V16_TO_4 = {1: 1, 3: 1, 8: 1, 9: 1, 2: 2, 4: 2, 5: 3, 6: 3, 7: 3, 10: 4, 11: 4, 12: 4, 13: 4, 14: 4, 15: 4, 16: 4}
M = pd.read_csv(os.path.join(VAL, "clusters_with_votes.csv"), dtype={"gt_hit": str, "code": str})
LN = pd.read_csv(os.path.join(VAL, "cases_line.csv"))
LOC = pd.read_csv(os.path.join(VAL, "loc.csv"))


def arr(p):
    return np.asanyarray(nib.load(p).dataobj)


def v16to4(a):
    o = np.zeros(a.shape, np.int16)
    for k, v in V16_TO_4.items():
        o[np.rint(a).astype(int) == k] = v
    return o


def dice(a, b):
    a, b = a > 0, b > 0
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


case_rows, les_rows = [], []
for case in sorted(os.listdir(os.path.join(VAL, "cases"))):
    rv, pd_ = os.path.join(VAL, "cases", case), os.path.join(RUN, "Deep_Aneurysm", case)
    nn = os.path.join(pd_, "nnUNet")
    g = json.load(open(os.path.join(nn, "aneurysm_gate.json")))
    L = g["lines"]
    ln = LN[LN.case == case].iloc[0]
    exp_line = int(ln.syn_bottom) if int(ln.v4b3) == 1 else int(ln.ai_bottom)
    brain_p, brain_e = arr(os.path.join(nn, "brain_mask.nii.gz")), arr(os.path.join(rv, "brain.nii.gz"))
    ves_p, ves_e = arr(os.path.join(nn, "Vessel.nii.gz") if not os.path.exists(os.path.join(nn, "Vessel_gate.nii.gz")) else os.path.join(nn, "Vessel_gate.nii.gz")), arr(os.path.join(rv, "vessel_nr.nii.gz"))
    pr_p, pr_e = arr(os.path.join(nn, "Prob_uncut.nii.gz") if os.path.exists(os.path.join(nn, "Prob_uncut.nii.gz")) else os.path.join(nn, "Prob.nii.gz")).astype(np.float32), arr(os.path.join(rv, "prob_nr.nii.gz")).astype(np.float32)
    v4e = arr(os.path.join(rv, "vessel4.nii.gz"))
    v4_bundle = v16to4(arr(os.path.join(rv, "v16.nii.gz")))
    v4_run = v16to4(arr(os.path.join(pd_, "Vessel_16.nii.gz")))
    case_rows.append(dict(
        case=case, syn_bottom=(L.get("syn_bottom"), int(ln.syn_bottom)), ai_bottom=(L["ai_bottom"], int(ln.ai_bottom)),
        trusted=(L.get("trusted"), int(ln.v4)), line=(L["line"], exp_line), line_same=L["line"] == exp_line,
        brain_vox_diff=int((brain_p > 0).__xor__(brain_e > 0).sum()), brain_dice=round(dice(brain_p, brain_e), 5),
        gate_dice=round(dice(ves_p, ves_e), 5), gate_vox=(int((ves_p > 0).sum()), int((ves_e > 0).sum())),
        prob_maxdiff_where_kept=round(float(np.abs(pr_p - pr_e)[pr_p > 0].max()) if (pr_p > 0).any() else 0.0, 4),
        v4_bundle_eq=round(float((v4_bundle == v4e).mean()), 6), v4_run_vs_eval_dice=round(dice(v4_run, v4e), 4),
        lora=g["lora"]["status"], n_top4=len(g["lesions"])))
    # expected reported lesions of the evaluation: top-4 by val, not LoRA-killed, val > territory threshold
    E = M[(M.case == case) & (M.val > 0)].sort_values(["val", "k"], ascending=[False, True]).head(4)
    lc = LOC[LOC.case == case].set_index("k")["loc"].to_dict()
    cand_e = arr(os.path.join(rv, "cand.nii.gz")).astype(int)
    pred_p = arr(os.path.join(nn, "Pred.nii.gz")).astype(int)
    cand_p = arr(os.path.join(nn, "lora_cand.nii.gz")).astype(int) if os.path.exists(os.path.join(nn, "lora_cand.nii.gz")) else None
    for r in E.itertuples():
        ter = TER.get(int(lc.get(int(r.k), 0)))
        shown = (not bool(r.lora_kill)) and ter is not None and r.val > TH[ter]
        m = cand_e == int(r.k)
        hit_final = sorted(int(x) for x in np.unique(pred_p[m]) if x > 0)
        # production lesion overlapping this cluster (from the gate json labels, via lora_cand or Pred)
        prod = None
        for x in g["lesions"]:
            lab_map = cand_p if (cand_p is not None and x["above"]) else None
            if lab_map is not None and (lab_map[m] == x["label"]).any():
                prod = x
        les_rows.append(dict(case=case, k=int(r.k), code=r.code, status=r.status, val=round(r.val, 4), territory=ter,
                             votes=int(r.lora_votes), shown_eval=shown, shown_prod=bool(hit_final),
                             prod_prob=None if prod is None else round(prod["prob_max"], 4),
                             prod_territory=None if prod is None else prod["territory"],
                             prod_votes=None if prod is None else prod.get("lora_votes"),
                             prod_scores=None if prod is None else prod.get("lora_scores")))
    # production lesions that match no expected-shown cluster
    for x in g["lesions"]:
        if x.get("final_label"):
            m2 = pred_p == x["final_label"]
            ks = sorted(int(v) for v in np.unique(cand_e[m2]) if v > 0)
            if not any(lr["case"] == case and lr["k"] in ks and lr["shown_eval"] for lr in les_rows):
                les_rows.append(dict(case=case, k=ks, code="(prod only)", shown_eval=False, shown_prod=True,
                                     prod_prob=round(x["prob_max"], 4), prod_territory=x["territory"], prod_votes=x.get("lora_votes")))
C = pd.DataFrame(case_rows)
Lr = pd.DataFrame(les_rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(C.to_string(index=False))
print(Lr.to_string(index=False))
same = int((Lr.shown_eval == Lr.shown_prod).sum())
print("REPORTED same %d / %d rows; eval shown %d, prod shown %d" % (same, len(Lr), int(Lr.shown_eval.sum()), int(Lr.shown_prod.sum())))
C.to_csv(OUT.replace(".csv", "_cases.csv"), index=False)
Lr.to_csv(OUT, index=False)
