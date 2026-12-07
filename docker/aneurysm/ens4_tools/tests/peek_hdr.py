"""Read-only: NIfTI header facts of one processed case folder (dtype on disk, scaling, shape, zooms)."""
import glob
import os
import sys

import nibabel as nib
import numpy as np

d = sys.argv[1]
names = ["MRA_BRAIN.nii.gz", "Normalized_Image/DeepAneurysm_00001_0000.nii.gz", "Image_bn/DeepAneurysm_00001_0000.nii.gz",
         "Vessel/DeepAneurysm_00001_0000.nii.gz", "Vessel.nii.gz", "Vessel_16.nii.gz", "DeepAneurysm_00001.nii.gz",
         "nnUNet/Prob.nii.gz", "nnUNet/Pred.nii.gz", "nnUNet/brain_mask.nii.gz", "nnUNet/Vessel.nii.gz"]
for n in names:
    p = os.path.join(d, n)
    if not os.path.exists(p):
        print("%-48s absent" % n)
        continue
    im = nib.load(p)
    h = im.header
    a = np.asanyarray(im.dataobj)
    print("%-48s disk %-8s slope %s inter %s read %-8s shape %s zooms %s min %.4g max %.4g axcodes %s" % (
        n, h.get_data_dtype(), h["scl_slope"], h["scl_inter"], a.dtype, a.shape, tuple(round(float(z), 4) for z in h.get_zooms()[:3]),
        float(a.min()), float(a.max()), "".join(nib.aff2axcodes(im.affine))))
print(sorted(os.listdir(d)))
