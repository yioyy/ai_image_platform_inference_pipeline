#!/usr/bin/env python3
"""CPU checks of the Codex fixes (inside the aneurysm_lora image; gate_r3b.py only needs numpy/scipy/nibabel):
1. vessel4_on: same grid -> array as is; flipped + shifted affine -> resampled = the reoriented truth.
2. territory on a synthetic map; a lesion touching nothing -> (None, ...).
"""
import sys
import numpy as np
import nibabel as nib
sys.path.insert(0, sys.argv[1])
import gate_r3b as G

rng = np.random.default_rng(0)
v16 = rng.integers(0, 17, size=(20, 22, 18)).astype(np.int16)
aff = np.diag([0.5, 0.5, 0.8, 1.0]); aff[:3, 3] = [10, -5, 3]
ref = nib.Nifti1Image(np.zeros(v16.shape, np.int16), aff)
same = G.vessel4_on(nib.Nifti1Image(v16, aff), ref)
truth = np.zeros(v16.shape, np.int16)
for a, b in G.V16_TO_4.items():
    truth[v16 == a] = b
assert (same == truth).all(), "same grid"
# the same labels stored flipped along x and y (affine flipped to match): must come back identical
fl = v16[::-1, ::-1, :]
aff2 = aff.copy(); aff2[0, 0] *= -1; aff2[1, 1] *= -1
aff2[0, 3] = aff[0, 3] + aff[0, 0] * (v16.shape[0] - 1); aff2[1, 3] = aff[1, 3] + aff[1, 1] * (v16.shape[1] - 1)
back = G.vessel4_on(nib.Nifti1Image(fl, aff2), ref)
assert (back == truth).all(), "flipped storage"
# same shape, shifted by one voxel in z: must NOT be taken as is
aff3 = aff.copy(); aff3[2, 3] += aff[2, 2]
sh = G.vessel4_on(nib.Nifti1Image(v16, aff3), ref)
assert (sh[:, :, 1:] == truth[:, :, :-1]).all() and (sh[:, :, 0] == 0).all(), "shifted grid"
# territory
lab = np.zeros((30, 30, 30), np.int16); v4 = np.zeros_like(lab)
lab[10:13, 10:13, 10:13] = 1; v4[12:16, 10:13, 10:13] = 2           # touches MCA
lab[25:27, 25:27, 25:27] = 2                                         # far from everything; v4 empty near
v4[0:3, 0:3, 0:3] = 4
t1 = G.territory(lab, 1, v4); t2 = G.territory(lab, 2, v4)
assert t1[0] == 2, t1
assert t2 == (2, 13), t2                                          # dilation reaches the nearer (MCA) block first, after 13 steps
lab3 = np.zeros_like(lab); lab3[5, 5, 5] = 1
assert G.territory(lab3, 1, np.zeros_like(lab))[0] is None
print("UNIT_OK")
