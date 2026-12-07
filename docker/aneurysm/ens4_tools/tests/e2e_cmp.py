"""CPU only: the two e2e runs (single model / ens4) of the validation cases side by side.
    python e2e_cmp.py E2E_ROOT TAG_SINGLE TAG_ENS REF_DIR OUT_JSON
Per case: wall time, Stage C timings, the reported lesions of both models against the ground truth, and the production
ensemble probability (Prob_uncut, made from the pipeline's own inputs) against the research ensemble (REF_DIR/ens_prob).
"""
import glob
import json
import os
import re
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage

root, tag_s, tag_e, ref, out_json = sys.argv[1:6]
K = np.ones((3, 3, 3))


def load_run(tag):
    res = {}
    for f in sorted(glob.glob(os.path.join(root, tag, "c*", "run_cases.json"))):
        for r in json.load(open(f)):
            r["dir"] = os.path.join(os.path.dirname(f), "Deep_Aneurysm", r["case"])
            res[r["case"]] = r
    return res


def stage_times(d):
    t = {}
    p = os.path.join(d, "inference.log")
    if os.path.exists(p):
        for line in open(p, errors="replace"):
            for key, pat in (("A", r"\[A\] done \((\d+)s\)"), ("B", r"\[B\] done \((\d+)s\)"), ("B2", r"\[B2\] Vessel 16-label done \((\d+)s\)"),
                             ("C", r"\[C\] r3b done \((\d+)s\)")):
                m = re.search(pat, line)
                if m:
                    t[key] = int(m.group(1))
    return t


def lesions_vs_gt(d, gt):
    p = os.path.join(d, "nnUNet", "Pred.nii.gz")
    if not os.path.exists(p):
        return None
    a = np.asanyarray(nib.load(p).dataobj).astype(np.int16)
    tp = fp = 0
    for k in np.unique(a):
        if k == 0:
            continue
        if (gt[a == k] > 0).any():
            tp += 1
        else:
            fp += 1
    lab, n = ndimage.label(gt > 0, structure=K)
    found = sum(1 for i in range(1, n + 1) if (a[lab == i] > 0).any())
    return dict(reported=int(tp + fp), on_gt=int(tp), not_on_gt=int(fp), gt=int(n), gt_found=int(found))


S, E = load_run(tag_s), load_run(tag_e)
rows = []
for c in sorted(set(S) | set(E)):
    r = dict(case=c)
    gt = np.asanyarray(nib.load(os.path.join(ref, "labels", c + ".nii.gz")).dataobj)
    for name, R in (("single", S), ("ens4", E)):
        if c not in R:
            continue
        x = R[c]
        g = x.get("gate") or {}
        r[name] = dict(sec=x["sec"], stages=stage_times(x["dir"]), timing=g.get("timing"), model=g.get("model"), note=g.get("model_note"),
                       ens_timing=g.get("ens_timing"), thresholds=g.get("thresholds"),
                       lesions=[dict(p=round(l["prob_max"], 4), terr=l["territory"], above=l["above"], votes=l.get("lora_votes"),
                                     kill=l.get("lora_kill"), final=l.get("final_label")) for l in g.get("lesions") or []],
                       lora=(g.get("lora") or {}).get("status"), vs_gt=lesions_vs_gt(x["dir"], gt))
    # production ensemble probability vs the research ensemble
    pu = os.path.join(E[c]["dir"], "nnUNet", "Prob_uncut.nii.gz") if c in E else None
    if pu and os.path.exists(pu):
        a = np.asanyarray(nib.load(pu).dataobj).astype(np.float32)
        b = np.asanyarray(nib.load(os.path.join(ref, "ens_prob", c + "_Prob.nii.gz")).dataobj).astype(np.float32)
        if a.shape == b.shape:
            pairs = []
            lab, n = ndimage.label((a > 0.1) | (b > 0.1), structure=K)
            if n:
                idx = np.arange(1, n + 1)
                ma, mb = ndimage.maximum(a, lab, idx), ndimage.maximum(b, lab, idx)
                for k in np.argsort(-np.maximum(ma, mb)):
                    if max(ma[k], mb[k]) >= 0.3:
                        pairs.append((round(float(mb[k]), 4), round(float(ma[k]), 4)))
            s = (a > 0.5).sum() + (b > 0.5).sum()
            r["prod_vs_research"] = dict(research_vs_production=pairs, dice05=round(float(2.0 * ((a > 0.5) & (b > 0.5)).sum() / s), 4) if s else 1.0,
                                         vox05=[int((a > 0.5).sum()), int((b > 0.5).sum())])
        else:
            r["prod_vs_research"] = dict(error="shape %s vs %s" % (a.shape, b.shape))
    rows.append(r)
    print("CMP " + json.dumps(r, ensure_ascii=False), flush=True)
json.dump(rows, open(out_json, "w"), indent=1, ensure_ascii=False)


def col(name, key):
    v = [r[name][key] for r in rows if name in r and r[name].get(key) is not None]
    return v


print("\n=== summary (%d cases) ===" % len(rows))
for name in ("single", "ens4"):
    sec = col(name, "sec")
    if not sec:
        print("%-6s not run" % name)
        continue
    pc = [r[name]["timing"]["predict_c"] for r in rows if name in r and r[name].get("timing")]
    tc = [r[name]["timing"]["total_c"] for r in rows if name in r and r[name].get("timing")]
    lo = [r[name]["timing"]["lora"] for r in rows if name in r and r[name].get("timing")]
    vg = [r[name]["vs_gt"] for r in rows if name in r and r[name].get("vs_gt")]
    print("%-6s n=%d  case wall mean %.1f s (min %.1f, max %.1f) | predict_c mean %.1f | lora mean %.1f | total_c mean %.1f | reported %d, on GT %d, not on GT %d, GT found %d/%d" % (
        name, len(sec), np.mean(sec), np.min(sec), np.max(sec), np.mean(pc), np.mean(lo), np.mean(tc),
        sum(v["reported"] for v in vg), sum(v["on_gt"] for v in vg), sum(v["not_on_gt"] for v in vg), sum(v["gt_found"] for v in vg), sum(v["gt"] for v in vg)))
both = [r for r in rows if "single" in r and "ens4" in r]
if both:
    d = [r["ens4"]["sec"] - r["single"]["sec"] for r in both]
    dc = [r["ens4"]["timing"]["predict_c"] - r["single"]["timing"]["predict_c"] for r in both if r["ens4"].get("timing") and r["single"].get("timing")]
    print("ens4 - single per case: wall mean %+.1f s (min %+.1f, max %+.1f); predict_c mean %+.1f s (min %+.1f, max %+.1f)" % (
        np.mean(d), np.min(d), np.max(d), np.mean(dc), np.min(dc), np.max(dc)))
pv = [p for r in rows for p in (r.get("prod_vs_research") or {}).get("research_vs_production", [])]
if pv:
    dd = np.array([b - a for a, b in pv])
    print("production vs research ensemble, clusters with max >= 0.3: n=%d, production - research mean %+.4f, |diff| median %.4f, p90 %.4f, max %.4f; > 0.05: %d" % (
        len(dd), dd.mean(), np.median(np.abs(dd)), np.percentile(np.abs(dd), 90), np.abs(dd).max(), int((np.abs(dd) > 0.05).sum())))
print("CMP_DONE")
