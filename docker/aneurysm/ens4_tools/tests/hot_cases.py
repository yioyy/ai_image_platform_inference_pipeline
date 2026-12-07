"""david host, read-only: the newest clinical cases in hot storage that still have everything the full-path test reads
(MRA NIfTI, the MRA DICOM series, the SynthSeg folder) -> a cases json for full_path.py.
    python3 hot_cases.py N OUT_JSON
"""
import glob
import json
import os
import sys

n, out = int(sys.argv[1]), sys.argv[2]
H = "/home/david/ai-hot/pipeline"
rows = []
for pd_ in sorted(glob.glob(H + "/chuan/process/Deep_Aneurysm/*_MR_*"), key=os.path.getmtime, reverse=True):
    c = os.path.basename(pd_)
    if c.startswith("_"):
        continue
    mra = "%s/sean/rename_nifti/%s/MRA_BRAIN.nii.gz" % (H, c)
    dcm = "%s/sean/rename_dicom/%s/MRA_BRAIN" % (H, c)
    syn = pd_ + "/synthseg"
    nd = len(os.listdir(dcm)) if os.path.isdir(dcm) else 0
    ns = len(glob.glob(syn + "/*synthseg33_native*")) if os.path.isdir(syn) else 0
    ok = os.path.isfile(mra) and nd >= 60 and ns >= 1
    print("%s mra=%s dicom=%d synthseg=%d %s" % (c, os.path.isfile(mra), nd, ns, "OK" if ok else "-"))
    if ok:
        rows.append(dict(case=c, mra=mra, dicom=dcm, synthseg_dir=syn))
    if len(rows) >= n:
        break
json.dump(rows, open(out, "w"), indent=1)
print("cases", len(rows))
