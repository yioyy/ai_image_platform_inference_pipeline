#!/usr/bin/env python3
"""Range-bottom A/B on the 55 cases (ws2040): variant min (brain range to min(SynthSeg, brain bottom), the 11-19
evaluation) vs line (to the aneurysm lower line). Per case: vessel voxels, reported lesions (matched by overlap of the
two Pred maps), their probability / territory / LoRA votes, Stage B / C times.
    python compare_ab.py R"""
import json
import os
import re
import sys

import nibabel as nib
import numpy as np
import pandas as pd

R = sys.argv[1]
cases = json.load(open(os.path.join(R, "cases55.json")))


def run_dir(variant, case):
    for s in (0, 1):
        d = os.path.join(R, "runs", "%s_%d" % (variant, s), "Deep_Aneurysm", case)
        if os.path.isdir(d):
            return d
    return None


def stage_secs(log):
    t = open(log, encoding="utf-8", errors="replace").read()
    g = lambda p: int(re.search(p, t).group(1)) if re.search(p, t) else None  # noqa: E731
    return dict(B=g(r"\[B\] done \((\d+)s\)"), B2=g(r"\[B2\] Vessel 16-label done \((\d+)s\)"), C=g(r"\[C\] r3b done \((\d+)s\)"))


rows, les_rows = [], []
for c in cases:
    case = c["case"]
    d = {v: run_dir(v, case) for v in ("min", "line")}
    if not all(d.values()) or not all(os.path.exists(os.path.join(x, "nnUNet", "aneurysm_gate.json")) for x in d.values()):
        rows.append(dict(case=case, missing=True))
        continue
    g = {v: json.load(open(os.path.join(d[v], "nnUNet", "aneurysm_gate.json"))) for v in d}
    ves = {v: np.asanyarray(nib.load(os.path.join(d[v], "nnUNet", "Vessel.nii.gz")).dataobj) > 0 for v in d}
    pred = {v: np.asanyarray(nib.load(os.path.join(d[v], "nnUNet", "Pred.nii.gz")).dataobj).astype(int) for v in d}
    t = {v: stage_secs(os.path.join(d[v], "inference.log")) for v in d}
    fin = {v: [x for x in g[v]["lesions"] if x.get("final_label")] for v in d}
    # match final lesions by overlap of the Pred maps
    same, unmatched = 0, {"min": [], "line": []}
    used = set()
    for x in fin["min"]:
        m = pred["min"] == x["final_label"]
        hit = sorted(int(v) for v in np.unique(pred["line"][m]) if v > 0)
        y = next((y for y in fin["line"] if y["final_label"] in hit and y["final_label"] not in used), None)
        if y is None:
            unmatched["min"].append(x)
            continue
        used.add(y["final_label"])
        ok = (abs(x["prob_max"] - y["prob_max"]) < 1e-6 and x["territory"] == y["territory"]
              and x.get("lora_votes") == y.get("lora_votes"))
        same += ok
        les_rows.append(dict(case=case, prob_min=round(x["prob_max"], 4), prob_line=round(y["prob_max"], 4),
                             ter_min=x["territory"], ter_line=y["territory"], votes_min=x.get("lora_votes"),
                             votes_line=y.get("lora_votes"), identical=ok))
    unmatched["line"] = [y for y in fin["line"] if y["final_label"] not in used]
    for v in ("min", "line"):
        for x in unmatched[v]:
            les_rows.append(dict(case=case, only_in=v, prob=round(x["prob_max"], 4), territory=x["territory"],
                                 votes=x.get("lora_votes")))
    rows.append(dict(case=case, site=c["site"], gap_mm=c["gap_mm"], ves_min=int(ves["min"].sum()), ves_line=int(ves["line"].sum()),
                     ves_only_min=int((ves["min"] & ~ves["line"]).sum()), ves_only_line=int((ves["line"] & ~ves["min"]).sum()),
                     n_min=len(fin["min"]), n_line=len(fin["line"]), matched_identical=same,
                     only_min=len(unmatched["min"]), only_line=len(unmatched["line"]),
                     B_min=t["min"]["B"], B_line=t["line"]["B"], C_min=t["min"]["C"], C_line=t["line"]["C"],
                     predict_c_min=g["min"]["timing"].get("predict_c"), predict_c_line=g["line"]["timing"].get("predict_c")))
D = pd.DataFrame(rows)
Lr = pd.DataFrame(les_rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
done = D[~D.get("missing", pd.Series(False, index=D.index)).fillna(False).astype(bool)]
print(done.to_string(index=False))
print("cases compared %d / %d" % (len(done), len(cases)))
same_cases = int(((done.only_min == 0) & (done.only_line == 0) & (done.matched_identical == done.n_min)).sum())
print("reported lesions identical in %d / %d cases; lesions only with min %d, only with line %d" % (
    same_cases, len(done), int(done.only_min.sum()), int(done.only_line.sum())))
print("vessel voxels removed by the line rule: median %d, max %d" % (int(done.ves_only_min.median()), int(done.ves_only_min.max())))
print("Stage C predict seconds: min %.1f vs line %.1f (mean)" % (done.predict_c_min.mean(), done.predict_c_line.mean()))
if len(Lr):
    print(Lr[(Lr.get("identical") != True)].to_string(index=False))  # noqa: E712
D.to_csv(os.path.join(R, "ab_cases.csv"), index=False)
Lr.to_csv(os.path.join(R, "ab_lesions.csv"), index=False)
print("AB_COMPARE_DONE")
