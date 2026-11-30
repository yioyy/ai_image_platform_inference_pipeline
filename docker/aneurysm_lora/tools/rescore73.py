#!/usr/bin/env python3
"""ws2040 (vlm env, one GPU): the reported panels (top-4, above the territory threshold) whose 'nearby vessel' text
changes when Vessel16 comes from the new vessel -> redraw with (a) the evaluation's text (control: must be pixel-identical
to the evaluation PNG and give its scores) and (b) the new text; score both with the four fold adapters (epoch 3,
NF4 base, as the evaluation) and compare votes / kill.
    python rescore73.py OUT"""
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
from PIL import Image

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import judge as J  # noqa: E402
import panel as PN  # noqa: E402

X = pathlib.Path("/media/12TB2/chuan/aiaa_fpfn")
W = pathlib.Path("/media/12TB2/chuan/g5lora_ws")
EV = X / "evo_render" / "v3bn" / "out_mutp"
CMP = X / "v16new_20261130" / "compare_20261130"
FONT = W / "aug" / "g5fp" / "fonts" / "msjh.ttc"
out = pathlib.Path(sys.argv[1])
if out.exists():
    raise SystemExit("!! %s exists" % out)
(out / "eval_text").mkdir(parents=True)
(out / "new_text").mkdir()

C = pd.read_csv(EV / "candidates.csv", dtype=str).fillna("")
C["k"] = C.k.astype(int)
P = pd.read_csv(CMP / "per_cluster.csv", dtype={"text_old": str, "text_new": str}).fillna("")
M = pd.read_csv(CMP / "territory.csv")
K = pd.read_csv(X / "evo_20261119" / "clusters_v4b3.csv", dtype={"gt_hit": str, "code": str}, low_memory=False)
K = K[(K.tag == "v3bn") & K.code.notna()][["case", "k", "code"]]
S = C.merge(P[["case", "k", "text_new"]], on=["case", "k"]).merge(M[M.reported_eval][["case", "k", "status", "ter_eval"]],
                                                                    on=["case", "k"]).merge(K, on=["case", "k"])
S = S[S.text_new != S.near_vessel].reset_index(drop=True)
print("panels to rescore: %d (%s)" % (len(S), S.status.value_counts().to_dict()), flush=True)
cols = ["prob_max", "prob_mean", "diameter", "n_vox", "in_vessel", "dist_vessel_mm", "near_vessel", "rel_bright", "z", "nz"]
rows = []
for case, g in S.groupby("case"):
    c = PN.Case(X / "test519_ext" / "stage_tmu" / "data" / case / "image.nii.gz", EV / "cand" / (case + ".nii.gz"),
                EV / "vessel" / (case + ".nii.gz"))
    for r in g.itertuples():
        t_eval = {k: getattr(r, k) for k in cols}
        t_new = dict(t_eval, near_vessel=r.text_new)
        for sub, t in (("eval_text", t_eval), ("new_text", t_new)):
            c.draw(int(r.k), t, out / sub / (r.code + ".png"), FONT)
        a = np.asarray(Image.open(out / "eval_text" / (r.code + ".png")).convert("RGB"))
        b = np.asarray(Image.open(X / "evo_20261119" / "panels_ax9" / (r.code + ".png")).convert("RGB"))
        rows.append(dict(code=r.code, case=case, k=int(r.k), status=r.status, territory=r.ter_eval,
                         text_eval=r.near_vessel, text_new=r.text_new, control_px_diff=int((a != b).any(axis=2).sum())))
R = pd.DataFrame(rows)
print("control panels pixel-identical to the evaluation: %d / %d" % (int((R.control_px_diff == 0).sum()), len(R)), flush=True)

ref = [{d["code"]: d["score"] for d in map(json.loads, open(X / "lora519" / "lora_aug5" / ("evo_g5g9_f%d" % f) / "scores_ep3.jsonl"))}
       for f in range(4)]
jd = J.Judge(str(W / "models" / "Qwen3.5-9B"), {"f%d" % f: str(W / "runs" / ("O5g9_ax9_exp2w_f%d" % f) / "adapter_ep3") for f in range(4)},
             share_vision=True)
jd.load()
for sub in ("eval_text", "new_text"):
    sc = [jd.score_png(out / sub / (c + ".png")) for c in R.code]
    R["scores_" + sub] = [json.dumps(s) for s in sc]
    R["votes_" + sub] = [J.Judge.votes(s)[0] for s in sc]
R["scores_eval_ref"] = [json.dumps([ref[f][c] for f in range(4)]) for c in R.code]
R["votes_eval_ref"] = [sum(ref[f][c] > J.THR for f in range(4)) for c in R.code]
ctl = (R.scores_eval_text == R.scores_eval_ref).sum()
print("control scores identical to the evaluation: %d / %d" % (int(ctl), len(R)), flush=True)
R["kill_eval"] = R.votes_eval_ref >= J.VOTE
R["kill_new"] = R.votes_new_text >= J.VOTE
md = np.array([np.abs(np.array(json.loads(a)) - np.array(json.loads(b))).max() for a, b in zip(R.scores_new_text, R.scores_eval_ref)])
R["max_score_change"] = md.round(3)
print("new text: votes same %d / %d, kill same %d / %d; max |score change| median %.2f, max %.2f" % (
    int((R.votes_new_text == R.votes_eval_ref).sum()), len(R), int((R.kill_new == R.kill_eval).sum()), len(R),
    float(np.median(md)), float(md.max())), flush=True)
ch = R[(R.votes_new_text != R.votes_eval_ref) | (R.kill_new != R.kill_eval)]
pd.set_option("display.width", 220)
print(ch[["code", "case", "k", "status", "territory", "text_eval", "text_new", "votes_eval_ref", "votes_new_text", "kill_eval", "kill_new"]].to_string(index=False))
R.to_csv(out / "rescore73.csv", index=False, encoding="utf-8-sig")
print("RESCORE_DONE", flush=True)
