"""CPU only: the fail-path runs (failpaths.sh) against the plain ens4 run and the single-model run of the same case.
    python fail_cmp.py E2E_ROOT SUFFIX
Prints, per run: ok, model, note, thresholds, final lesions, whether Pred / Prob equal F_ens or F_single voxel for voxel.
"""
import glob
import json
import os
import sys

import nibabel as nib
import numpy as np

root, sfx = sys.argv[1], sys.argv[2]


def load(tag):
    fs = glob.glob(os.path.join(root, "%s_%s" % (tag, sfx), "c*", "run_cases.json"))
    if not fs:
        return None
    r = json.load(open(fs[0]))[0]
    r["dir"] = os.path.join(os.path.dirname(fs[0]), "Deep_Aneurysm", r["case"], "nnUNet")
    return r


def arr(r, name):
    p = os.path.join(r["dir"], name)
    return np.asanyarray(nib.load(p).dataobj) if os.path.exists(p) else None


def same(a, b):
    if a is None or b is None:
        return "absent" if a is None else "ref absent"
    if a.shape != b.shape:
        return "shape"
    d = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
    return "SAME" if d == 0 else "max|diff| %.3g" % d


R = {t: load(t) for t in ("F_ens", "F_nodir", "F_nodirfail", "F_bad", "F_badfail", "F_ref", "F_scalar", "F_single", "F_base")}
for t, r in R.items():
    if r is None:
        print(t, "not run")
        continue
    g = r.get("gate") or {}
    les = [(round(l["prob_max"], 4), l["territory"], l["threshold"], l["above"], l.get("lora_votes"), l.get("final_label")) for l in g.get("lesions") or []]
    line = "%-10s ok=%s model=%s note=%s thresholds=%s lesions=%s" % (t, r["ok"], g.get("model"), g.get("model_note"), g.get("thresholds"), les)
    for other in ("F_ens", "F_single"):
        if R.get(other) and t != other:
            line += " | vs %s: Pred %s, Prob_uncut %s" % (other, same(arr(r, "Pred.nii.gz"), arr(R[other], "Pred.nii.gz")),
                                                         same(arr(r, "Prob_uncut.nii.gz"), arr(R[other], "Prob_uncut.nii.gz")))
    line += " | Pred present: %s" % os.path.exists(os.path.join(r["dir"], "Pred.nii.gz"))
    print(line)
print("FAIL_CMP_DONE")
