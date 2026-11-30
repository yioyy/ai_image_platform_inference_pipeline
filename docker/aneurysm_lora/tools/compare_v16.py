#!/usr/bin/env python3
"""Would Vessel16 made from the NEW vessel change what the LoRA judge reads, or the territory threshold?
519 test cases (SHH 292 + FEMH 227), tag v3bn, ws2040 (read-only on every input; writes OUT only).
  title  : the 'nearby vessel' text of every panel (evo_render/v3bn/out_mutp/candidates.csv, 1591 panels), recomputed
           exactly as t519_mutp_cands.one_case with (a) the old Vessel16 the evaluation used -> must equal the csv,
           (b) Vessel16 from the new vessel
  territory: loc_assign rule (most covered 4-label value, dilate until reached) with (a) the old Vessel16, (b) the
           new one, against the evaluation's loc.csv (user's 4-label maps); 'reported' = top-4 by val with val above
           its territory threshold (SHH table A, R3b: ICA 0.87 / MCA 0.85 / ACA 0.66 / posterior 0.81)
    python compare_v16.py OUT [--workers 24]
"""
import argparse
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import panel as PN  # noqa: E402   (near_vessel, canon, onto: the production port, identical to post_fp)
import gate_r3b as G  # noqa: E402  (territory, vessel4_on)

X = pathlib.Path("/media/12TB2/chuan/aiaa_fpfn")
EV = X / "evo_render" / "v3bn" / "out_mutp"
NEW = X / "v16new_20261130" / "v16_new"
TH = {"ICA": 0.87, "MCA": 0.85, "ACA": 0.66, "posterior": 0.81}
TER = {1: "ICA", 2: "MCA", 3: "ACA", 4: "posterior"}


def one(case):
    imn = PN.canon(X / "test519_ext" / "stage_tmu" / "data" / case / "image.nii.gz")
    cand_img = nib.load(str(EV / "cand" / (case + ".nii.gz")))
    cand_c = PN.onto(PN.canon(cand_img), imn).astype(np.int16)
    sp = np.array(imn.header.get_zooms()[:3], float)
    old_img = nib.load(str(X / "evo_render" / "v16" / case / "Pred_Aneurysm_Vessel16.nii.gz"))
    new_img = nib.load(str(NEW / case / "Vessel_16.nii.gz"))
    v16 = {"old": PN.onto(PN.canon(old_img), imn).astype(np.int16), "new": PN.onto(PN.canon(new_img), imn).astype(np.int16)}
    lab = np.rint(np.asanyarray(cand_img.dataobj)).astype(np.int32)
    v4 = {k: G.vessel4_on(img, cand_img) for k, img in (("old", old_img), ("new", new_img))}
    ks = sorted(int(v) for v in np.unique(lab) if v > 0)
    rows = []
    for k in ks:
        m = cand_c == k
        r = dict(case=case, k=k)
        if m.any():
            for t in ("old", "new"):
                r["text_" + t] = PN.near_vessel(m, v16[t], sp)
        for t in ("old", "new"):
            tid, _ = G.territory(lab, k, v4[t])
            r["ter_" + t] = TER.get(tid)
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    if out.exists():
        raise SystemExit("!! %s exists" % out)
    out.mkdir(parents=True)
    C = pd.read_csv(EV / "candidates.csv", dtype=str)
    cases = sorted(set(p.name[:-7] for p in (EV / "cand").glob("*.nii.gz")))
    miss = [c for c in cases if not (NEW / c / "Vessel_16.nii.gz").exists()]
    if miss:
        raise SystemExit("!! new Vessel16 missing for %d cases" % len(miss))
    R = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, rows in enumerate(ex.map(one, cases), 1):
            R += rows
            if i % 100 == 0:
                print("%d/%d" % (i, len(cases)), flush=True)
    R = pd.DataFrame(R)
    R.to_csv(out / "per_cluster.csv", index=False)
    # ---- titles of the 1591 panels
    C["k"] = C.k.astype(int)
    T = C[["case", "k", "near_vessel"]].merge(R, on=["case", "k"], how="left")
    T["near_vessel"] = T.near_vessel.fillna("")
    sanity = int((T.text_old == T.near_vessel).sum())
    same = int((T.text_new == T.near_vessel).sum())
    name = lambda s: str(s).split("（")[0]  # noqa: E731
    same_name = int((T.text_new.map(name) == T.near_vessel.map(name)).sum())
    print("TITLE sanity (old Vessel16 recomputed == evaluation text): %d / %d" % (sanity, len(T)))
    print("TITLE new Vessel16 == evaluation text: %d / %d (vessel name only: %d / %d)" % (same, len(T), same_name, len(T)))
    T[T.text_new != T.near_vessel].to_csv(out / "title_diff.csv", index=False, encoding="utf-8-sig")
    # ---- territories vs the evaluation's loc.csv
    L = pd.read_csv(X / "perloc_20261126" / "loc.csv")
    L = L[L.tag == "v3bn"][["site", "case", "k", "loc"]]
    L["ter_eval"] = L["loc"].map(TER)
    M = L.merge(R, on=["case", "k"], how="left")
    K = pd.read_csv(X / "evo_20261119" / "clusters_v4b3.csv", dtype={"gt_hit": str, "code": str}, low_memory=False)
    K = K[(K.tag == "v3bn") & (K.val > 0)][["site", "case", "k", "val", "status"]]
    K = K.sort_values(["case", "val", "k"], ascending=[True, False, True])
    K["rank"] = K.groupby("case").cumcount() + 1
    M = M.merge(K, on=["site", "case", "k"], how="left")
    M["reported_eval"] = (M["rank"] <= 4) & (M.val > M.ter_eval.map(TH))
    M["reported_new"] = (M["rank"] <= 4) & (M.val > M.ter_new.map(TH))
    for nm, sub in (("all clusters", M), ("top-4", M[M["rank"] <= 4]), ("reported (eval)", M[M.reported_eval])):
        print("TERRITORY %-16s old==eval %d / %d | new==eval %d / %d" % (
            nm, int((sub.ter_old == sub.ter_eval).sum()), len(sub), int((sub.ter_new == sub.ter_eval).sum()), len(sub)))
    ch = M[(M["rank"] <= 4) & (M.reported_eval != M.reported_new)]
    print("REPORTED decision changes by the new territory (top-4): %d  (TP %d, FP %d)" % (
        len(ch), int((ch.status == "TP").sum()), int((ch.status == "FP").sum())))
    M.to_csv(out / "territory.csv", index=False)
    ch.to_csv(out / "reported_changes.csv", index=False)
    print("COMPARE_V16_DONE")


if __name__ == "__main__":
    main()
