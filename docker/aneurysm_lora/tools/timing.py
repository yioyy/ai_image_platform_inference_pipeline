#!/usr/bin/env python3
"""Per-case stage times of a legacy run and an r3b run (inference.log of each case) + the r3b gate / LoRA timings.
    python timing.py LEGACY_ROOT R3B_ROOT OUT_CSV"""
import json
import os
import re
import sys

import pandas as pd

LEG, R3B, OUT = sys.argv[1:4]
PAT = {"A": r"\[A\] done \((\d+)s\)", "B": r"\[B\] done \((\d+)s\)", "B2": r"\[B2\] Vessel 16-label done \((\d+)s\)",
       "C": r"\[C\] done \((\d+)s\)", "C5": r"\[C\.5\] synthseg\+neck-filter done \((\d+)s\)", "C_r3b": r"\[C\] r3b done \((\d+)s\)",
       "syn_early": r"\[r3b\] synthseg \S+.*\((\d+)s\)"}


def stages(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    out = {}
    for k, p in PAT.items():
        m = re.search(p, txt)
        if m:
            out[k] = int(m.group(1))
    return out


rows = []
for case in sorted(os.listdir(os.path.join(R3B, "Deep_Aneurysm"))):
    l = stages(os.path.join(LEG, "Deep_Aneurysm", case, "inference.log"))
    r = stages(os.path.join(R3B, "Deep_Aneurysm", case, "inference.log"))
    g = json.load(open(os.path.join(R3B, "Deep_Aneurysm", case, "nnUNet", "aneurysm_gate.json")))
    lj = os.path.join(R3B, "Deep_Aneurysm", case, "nnUNet", "LoRA", "lora_judge.json")
    lt = json.load(open(lj))["result"]["timing"] if os.path.exists(lj) else {}
    n_judged = sum(1 for x in g["lesions"] if x["above"])
    leg_c = l.get("C", 0) + l.get("C5", 0)
    row = dict(case=case, legacy_A=l.get("A"), legacy_B=l.get("B"), legacy_B2=l.get("B2"), legacy_C_C5=leg_c,
               r3b_A=r.get("A"), r3b_B=r.get("B"), r3b_B2=r.get("B2"), r3b_syn=r.get("syn_early"), r3b_C=r.get("C_r3b"),
               extra_s=(sum(r.get(x, 0) for x in ("A", "B", "B2", "C_r3b", "syn_early"))
                        - sum(l.get(x, 0) for x in ("A", "B", "B2")) - leg_c), n_lora=n_judged, **{"g_" + k: v for k, v in g["timing"].items()},
               **{"lora_" + k: v for k, v in lt.items()})
    rows.append(row)
D = pd.DataFrame(rows)
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
print(D.to_string(index=False))
num = D.select_dtypes("number")
print("MEAN\n" + num.mean().round(1).to_string())
print("MEDIAN\n" + num.median().round(1).to_string())
D.to_csv(OUT, index=False)
