"""CPU only (no GPU, no lock): where the members' nnU-Net preprocessing spends its time, and whether the same resizes run
in threads give the same arrays.   python prof_pre.py REF_DIR CASE [threads]
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np

sys.path.insert(0, "/app")
os.environ.setdefault("ANEURYSM_ENS_DIR", "/work/ens4")
import ens_stage as E  # noqa: E402
from code_ai.inference import nnunet_predict  # noqa: E402,F401
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero  # noqa: E402
from nnunetv2.preprocessing.resampling.default_resampling import compute_new_shape  # noqa: E402
from skimage.transform import resize  # noqa: E402

ref, c = sys.argv[1], sys.argv[2]
nthr = int(sys.argv[3]) if len(sys.argv) > 3 else 6
f0, f1 = (os.path.join(ref, "in", "%s_000%d.nii.gz" % (c, k)) for k in (0, 1))
mask = os.path.join(ref, "ves_v3bn", c + ".nii.gz")
print("cpus", os.cpu_count(), "load", os.getloadavg())

t = time.time()
pm, cm, ds = E._plans()
A = cm.preprocessor_class(verbose=False).run_case([f0, f1], mask, pm, cm, ds)
print("run_case (reference) %.2f s" % (time.time() - t), A[0].shape, A[0].dtype, A[1].shape, A[1].dtype, A[2]["spacing"], A[2]["bbox_used_for_cropping"])

# the same, step by step
import SimpleITK as sitk  # noqa: E402
t = time.time()
im = [sitk.ReadImage(f) for f in (f0, f1, mask)]
arr = [sitk.GetArrayFromImage(i) for i in im]
sp = list(np.abs(list(im[0].GetSpacing())[::-1]))
print("sitk read x3 %.2f s" % (time.time() - t), sp, [a.dtype for a in arr])
t = time.time()
nb = [nib.load(f) for f in (f0, f1, mask)]
arr_nb = [np.asanyarray(n.dataobj).transpose(2, 1, 0) for n in nb]
print("nibabel read x3 %.2f s; arrays equal sitk: %s; zooms zyx %s" % (
    time.time() - t, [bool(np.array_equal(a, b)) for a, b in zip(arr, arr_nb)], [float(z) for z in nb[0].header.get_zooms()[:3]][::-1]))
data = np.vstack([arr[0][None], arr[1][None]]).astype(np.float32)
seg = arr[2][None].astype(np.float32)
t = time.time()
d2, s2, bbox = crop_to_nonzero(data.copy(), seg.copy())
print("crop_to_nonzero %.2f s" % (time.time() - t), bbox)
t = time.time()
nz = (data[0] != 0) | (data[1] != 0)
bb = [[int(np.where(nz.any(axis=tuple(a for a in range(3) if a != d)))[0].min()),
       int(np.where(nz.any(axis=tuple(a for a in range(3) if a != d)))[0].max()) + 1] for d in range(3)]
print("bbox without fill_holes %.2f s" % (time.time() - t), bb, "same", bb == [list(b) for b in bbox])
new_shape = compute_new_shape(d2.shape[1:], sp, cm.spacing)
print("shape", d2.shape[1:], "->", new_shape)
kw = dict(mode="edge", anti_aliasing=False)


def job(kind, a, lab=None):
    t0 = time.time()
    if kind == "cubic":
        r = resize(a.astype(float), new_shape, 3, **kw)
    else:
        r = resize((a == lab).astype(float), new_shape, 1, mode="edge", clip=True, anti_aliasing=False) >= 0.5
    return r, time.time() - t0


jobs = [("cubic", d2[0], None)] + [("lab", d2[1], k) for k in (1, 2, 3, 4)] + [("lab", s2[0], 1)]
t = time.time()
seq = [job(*j) for j in jobs]
print("sequential %.2f s: %s" % (time.time() - t, [round(x[1], 2) for x in seq]))
t = time.time()
with ThreadPoolExecutor(nthr) as ex:
    par = list(ex.map(lambda j: job(*j), jobs))
print("threads(%d) %.2f s: %s" % (nthr, time.time() - t, [round(x[1], 2) for x in par]))
print("thread results equal sequential:", all(np.array_equal(a[0], b[0]) for a, b in zip(seq, par)))
ch0 = seq[0][0].astype(np.float32)
ch1 = np.zeros(tuple(new_shape), np.float64)
for k, (m, _) in zip((1, 2, 3, 4), seq[1:5]):
    ch1[m] = k
ch1 = ch1.astype(np.float32)
mk = seq[5][0]
print("ch0 equal run_case:", bool(np.array_equal(ch0, A[0][0])), "ch1 equal:", bool(np.array_equal(ch1, A[0][1])),
      "mask>0 equal:", bool(np.array_equal(mk, A[1][0] > 0)), "unique seg", np.unique(A[1]))
