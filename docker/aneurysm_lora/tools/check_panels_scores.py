#!/usr/bin/env python3
"""Check the port against the 11-19 evaluation (12 SHH test cases, tag v3bn): redraw every panel the evaluation scored
(clusters with a code) from the SAME inputs, compare pixel by pixel with the evaluation PNG, then score with the four
adapters and compare with the evaluation scores and votes.
    python check_panels_scores.py VALREF OUT [--no-score] [--share-vision]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "/app/aneurysm_lora")
import judge as J  # noqa: E402
import panel as PN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("valref")
ap.add_argument("out")
ap.add_argument("--no-score", action="store_true")
ap.add_argument("--share-vision", action="store_true")
ap.add_argument("--reuse", action="store_true", help="keep panels already drawn in OUT")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
M = pd.read_csv(os.path.join(a.valref, "clusters_with_votes.csv"), dtype={"gt_hit": str, "code": str})
M = M[M.code.notna()]
ref = [{r["code"]: r["score"] for r in map(json.loads, open(os.path.join(a.valref, "scores_f%d.jsonl" % f)))} for f in range(4)]
font = os.environ["LORA_FONT"]
rows, t_draw = [], 0.0
for case, g in M.groupby("case"):
    d = os.path.join(a.valref, "cases", case)
    t = time.time()
    C = PN.Case(os.path.join(d, "image.nii.gz"), os.path.join(d, "cand.nii.gz"), os.path.join(d, "vessel_nr.nii.gz"),
                os.path.join(d, "v16.nii.gz"))
    t_case = time.time() - t
    for r in g.itertuples():
        t = time.time()
        title = C.title(int(r.k), r.val, r.Pred_mean, r.Pred_diameter)
        png = os.path.join(a.out, r.code + ".png")
        if not (a.reuse and os.path.exists(png)):
            C.draw(int(r.k), title, png, font)
        t_draw += time.time() - t
        x = np.asarray(Image.open(png).convert("RGB"), dtype=np.int16)
        y = np.asarray(Image.open(os.path.join(a.valref, "panels", r.code + ".png")).convert("RGB"), dtype=np.int16)
        diff = int((x != y).any(axis=2).sum()) if x.shape == y.shape else -1
        rows.append(dict(case=case, k=int(r.k), code=r.code, px_diff=diff, max_abs=int(np.abs(x - y).max()) if diff >= 0 else -1,
                         votes_ref=int(r.lora_votes), title=" | ".join("%s=%s" % kv for kv in title.items())))
    print("%s: %d panels, case load %.1f s" % (case, len(g), t_case), flush=True)
R = pd.DataFrame(rows)
print("PANELS identical %d / %d (draw %.2f s/panel)" % (int((R.px_diff == 0).sum()), len(R), t_draw / max(1, len(R))), flush=True)
if not a.no_score:
    jd = J.Judge(os.environ["LORA_MODEL_DIR"], dict(x.split("=", 1) for x in os.environ["LORA_ADAPTERS"].split(",")),
                 share_vision=a.share_vision)
    t = time.time()
    jd.load()
    print("LOAD %.1f s %s" % (time.time() - t, jd.load_sec), flush=True)
    import torch
    torch.cuda.reset_peak_memory_stats()
    sc, t0 = [], time.time()
    for r in R.itertuples():
        sc.append(jd.score_png(os.path.join(a.out, r.code + ".png")))
    dt = (time.time() - t0) / len(R)
    for f in range(4):
        R["s%d" % f] = [s[f] for s in sc]
        R["ref%d" % f] = [ref[f][c] for c in R.code]
        R["d%d" % f] = (R["s%d" % f] - R["ref%d" % f]).abs()
    R["votes"] = [J.Judge.votes(s)[0] for s in sc]
    print("SCORE %.2f s/panel (4 folds), peak VRAM %.2f GB, vision calls %d" % (
        dt, torch.cuda.max_memory_allocated() / 1e9, jd.vision_calls), flush=True)
    print("score |diff| max %.4f, mean %.4f; votes equal %d / %d; kill equal %d / %d" % (
        R[["d0", "d1", "d2", "d3"]].values.max(), R[["d0", "d1", "d2", "d3"]].values.mean(),
        int((R.votes == R.votes_ref).sum()), len(R), int(((R.votes >= 3) == (R.votes_ref >= 3)).sum()), len(R)), flush=True)
R.to_csv(os.path.join(a.out, "check.csv"), index=False)
print("CHECK_DONE", flush=True)
