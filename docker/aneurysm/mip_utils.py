"""MIP (Maximum Intensity Projection) utilities for Aneurysm pipeline.

Faithful port from old util_aneurysm.py (Chuan's pipeline).
Key parameters preserved:
  - angle = 180 deg, step = 3 deg -> 60 frames per series
  - Pitch = axis 1, SE = 850, series_uid_suffix = 3
  - Yaw   = axis 0, SE = 851, series_uid_suffix = 6
  - rotation via torchvision.transforms.functional.rotate (GPU)
  - vessel dilation: 3x3x3 kernel, 15 iterations
  - key film: top 3 frames per aneurysm (least vessel occlusion + largest area)
  - DICOM output -> dcm2niix -> NIfTI with correct affine

Three public functions:
  1. reslice_nifti_pred_nobrain  - resample to isotropic voxels
  2. decompress_dicom_with_gdcm  - decompress JPEG lossless DICOM
  3. create_MIP_pred             - generate MIP projections (Pitch + Yaw)
"""

import glob
import logging
import os
import shutil
import subprocess
import sys
import time

import cv2
import nibabel as nib
import nibabel.processing
import numpy as np
import pydicom
import SimpleITK as sitk
import torch
from scipy import ndimage
from skimage.transform import resize
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import rotate as rotate_torch

logger = logging.getLogger("aneurysm.mip")


# ── NIfTI axis transforms (old util_aneurysm.py lines 59-86) ────────────────

def _data_translate(img, nii):
    """NIfTI native -> CNN space. Includes qfac flip."""
    img = np.swapaxes(img, 0, 1)
    img = np.flip(img, 0)
    img = np.flip(img, -1)
    header = nii.header.copy()
    pixdim = header['pixdim']
    if pixdim[0] > 0:
        img = np.flip(img, 1)
    return img


def _data_translate_back(img, nii):
    """CNN -> NIfTI native space. Reverse of _data_translate."""
    header = nii.header.copy()
    pixdim = header['pixdim']
    if pixdim[0] > 0:
        img = np.flip(img, 1)
    img = np.flip(img, -1)
    img = np.flip(img, 0)
    img = np.swapaxes(img, 1, 0)
    return img


def _nii_img_replace(data, new_img):
    """Create new NIfTI with same affine/header but different data."""
    affine = data.affine
    header = data.header.copy()
    return nib.nifti1.Nifti1Image(new_img, affine, header=header)


# ── 1. Reslice to isotropic (old util_aneurysm.py lines 88-126) ─────────────

def reslice_nifti_pred_nobrain(path_nii, path_reslice):
    # The MRA (bilinear), Pred and Vessel (nearest) conforms are independent and scipy releases the GIL in them,
    # as zlib does in the three saves: each trio runs on three threads, the same files (2026-12-02). The pool
    # waits for every submitted conform / save on any exit, so nothing of a failed reslice is still writing when
    # the caller retries or cleans up. RADAI_RESLICE_THREADS=1 runs them one after the other.
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max(1, int(os.environ.get('RADAI_RESLICE_THREADS', '3'))))
    try:
        return _reslice_nifti_pred_nobrain_impl(path_nii, path_reslice, pool)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _reslice_nifti_pred_nobrain_impl(path_nii, path_reslice, _pool_res):
    """Resample MRA + Pred + Vessel to isotropic spacing (Z matched to XY).

    Uses nibabel.processing.conform. Output files use same names as input
    (MRA_BRAIN.nii.gz, Pred.nii.gz, Vessel.nii.gz) in path_reslice.
    """
    import time as _t_res
    _prof_res = os.environ.get("MIP_RESLICE_PROFILE", "0") == "1"
    _t = _t_res.time() if _prof_res else 0
    os.makedirs(path_reslice, exist_ok=True)

    img_nii = nib.load(os.path.join(path_nii, 'MRA_BRAIN.nii.gz'))
    img = np.array(img_nii.dataobj)
    pred_nii = nib.load(os.path.join(path_nii, 'Pred.nii.gz'))
    vessel_nii = nib.load(os.path.join(path_nii, 'Vessel.nii.gz'))
    original_affine = img_nii.affine.copy()
    if _prof_res: _t1 = _t_res.time(); print(f"[reslice] load+dataobj={_t1-_t:.2f}s"); _t = _t1

    img = _data_translate(img, img_nii)
    y_i, x_i, z_i = img.shape
    if _prof_res: _t1 = _t_res.time(); print(f"[reslice] translate={_t1-_t:.2f}s"); _t = _t1

    header_img = img_nii.header.copy()
    pixdim_img = header_img['pixdim']

    new_y_i = int(z_i * (pixdim_img[3] / pixdim_img[1]))

    _fast_reslice = os.environ.get("MIP_RESLICE_FASTPATH", "0") == "1"
    _target_shape = (x_i, y_i, new_y_i)
    _target_spacing = (pixdim_img[1], pixdim_img[2], pixdim_img[1])

    # MRA: always via nibabel.processing.conform. Tried zoom on MRA — actual
    # transform time drops only 0.15s (5.56 → 5.41s) but save_MRA cost grew
    # 0.58s (fp32→int16 zlib), for a net loss. Also introduces sub-voxel
    # bilinear shift in ~77% of voxels (visible in high-gradient vessel edges),
    # which is a downside for MIP visualization. Keep MRA on the exact path.
    _f_img = _pool_res.submit(nibabel.processing.conform, img_nii, _target_shape, _target_spacing, order=1)
    if not _fast_reslice:
        _f_pred = _pool_res.submit(nibabel.processing.conform, pred_nii, _target_shape, _target_spacing, order=0)
        _f_ves = _pool_res.submit(nibabel.processing.conform, vessel_nii, _target_shape, _target_spacing, order=0)
    new_img_nii = _f_img.result()
    if _prof_res: _t1 = _t_res.time(); print(f"[reslice] conform_img={_t1-_t:.2f}s"); _t = _t1

    if _fast_reslice:
        # ── Pred / Vessel fast path: scipy.ndimage.zoom instead of
        # nibabel.processing.conform. Saves ~3s per case (3.36+3.36 → 1.85+1.85).
        #
        # Tradeoff: zoom is axis-wise separable and does NOT compensate for a
        # tilted source affine. On typical MRA data (measured off-diagonal
        # 0.246 on 07225130) this introduces:
        #   - Pred centroid shift 0.24-0.35mm (sub-voxel, spacing=0.47mm)
        #   - Pred lesion boundary voxel count 10-15% drift (thin edge halo)
        #   - Vessel binary IoU vs conform 0.87 (99.98% voxels identical)
        # Clinically insignificant for MIP overlay because radiologists compare
        # against the original DICOM series; overlay accuracy at sub-voxel
        # scale is well within visual tolerance.
        #
        # Env-gate MIP_RESLICE_FASTPATH=0 falls back to the exact conform path
        # for the Pred/Vessel branch (deployed as an escape hatch during the
        # first few days of production observation — no need to redeploy the
        # image to revert, just set the env var).
        import scipy.ndimage as _ndi_res
        _target_affine = new_img_nii.affine
        _tgt_shape_arr = np.asarray(_target_shape, dtype=np.float64)

        _pred_src = np.asarray(pred_nii.dataobj, dtype=np.int16)
        _pred_zf = _tgt_shape_arr / np.asarray(_pred_src.shape, dtype=np.float64)
        _pred_out = _ndi_res.zoom(_pred_src, _pred_zf, order=0, prefilter=False, grid_mode=False).astype(np.int16)
        new_pred_nii = nib.Nifti1Image(_pred_out, _target_affine, new_img_nii.header)
        if _prof_res: _t1 = _t_res.time(); print(f"[reslice] fast_zoom_pred={_t1-_t:.2f}s"); _t = _t1

        _ves_src = np.asarray(vessel_nii.dataobj, dtype=np.int16)
        _ves_zf = _tgt_shape_arr / np.asarray(_ves_src.shape, dtype=np.float64)
        _ves_out = _ndi_res.zoom(_ves_src, _ves_zf, order=0, prefilter=False, grid_mode=False).astype(np.int16)
        new_vessel_nii = nib.Nifti1Image(_ves_out, _target_affine, new_img_nii.header)
        if _prof_res: _t1 = _t_res.time(); print(f"[reslice] fast_zoom_vessel={_t1-_t:.2f}s"); _t = _t1
    else:
        # ── Slow-but-exact path (original nibabel.processing.conform) ──
        new_pred_nii = _f_pred.result()
        if _prof_res: _t1 = _t_res.time(); print(f"[reslice] conform_pred={_t1-_t:.2f}s"); _t = _t1
        new_vessel_nii = _f_ves.result()
        if _prof_res: _t1 = _t_res.time(); print(f"[reslice] conform_vessel={_t1-_t:.2f}s"); _t = _t1

    conformed_affine = new_img_nii.affine.copy()
    if np.sign(original_affine[0, 0]) != np.sign(conformed_affine[0, 0]):
        conformed_affine[0, :] *= -1

    fixed_img_nii = nib.Nifti1Image(
        new_img_nii.get_fdata(), conformed_affine, new_img_nii.header)
    fixed_pred_nii = nib.Nifti1Image(
        new_pred_nii.get_fdata().astype(int), conformed_affine, new_pred_nii.header)
    fixed_vessel_nii = nib.Nifti1Image(
        new_vessel_nii.get_fdata().astype(int), conformed_affine, new_vessel_nii.header)

    if _prof_res: _t1 = _t_res.time(); print(f"[reslice] build_nifti={_t1-_t:.2f}s"); _t = _t1
    import tempfile
    from concurrent.futures import wait as _wait_all
    _tmp = tempfile.mkdtemp(prefix='.reslice-', dir=path_reslice)
    _saves = []
    try:
        _saves = [_pool_res.submit(nib.save, fixed_pred_nii, os.path.join(_tmp, 'Pred.nii.gz')),
                  _pool_res.submit(nib.save, fixed_vessel_nii, os.path.join(_tmp, 'Vessel.nii.gz'))]
        nib.save(fixed_img_nii, os.path.join(_tmp, 'MRA_BRAIN.nii.gz'))
        _saves[0].result()
        _saves[1].result()
        for _n in ('MRA_BRAIN.nii.gz', 'Pred.nii.gz', 'Vessel.nii.gz'):
            os.replace(os.path.join(_tmp, _n), os.path.join(path_reslice, _n))
    finally:
        _wait_all(_saves)       # no save still writing into the folder removed next
        shutil.rmtree(_tmp, ignore_errors=True)
    if _prof_res: _t1 = _t_res.time(); print(f"[reslice] save_all={_t1-_t:.2f}s")

    logger.info("Reslice done: %s -> isotropic (%d, %d, %d)",
                img_nii.shape, x_i, y_i, new_y_i)


# ── 2. Decompress DICOM ─────────────────────────────────────────────────────

def decompress_dicom_with_gdcm(path_dcm):
    """Decompress JPEG lossless DICOM files using gdcmconv --raw."""
    gdcmconv = shutil.which("gdcmconv") or "gdcmconv"

    for root, _, files in os.walk(path_dcm):
        for f in files:
            dcm_file = os.path.join(root, f)
            if not f.endswith(".dcm") and not f.startswith("MR"):
                continue
            try:
                subprocess.run(
                    [sys.executable, "-c",
                     f"import subprocess; subprocess.run(['{gdcmconv}', '--raw', "
                     f"'{dcm_file}', '{dcm_file}'], capture_output=True, timeout=30)"],
                    capture_output=True, timeout=60,
                )
            except Exception:
                pass

    logger.info("DICOM decompress done: %s", path_dcm)


# ── 3. MIP generation helpers ───────────────────────────────────────────────

def _dilation3d(x):
    """Binary dilation with 3x3x3 kernel, 15 iterations.

    Old line 254-257. Replaces TF wrapper — same scipy logic.
    """
    kernel = np.ones((3, 3, 3), dtype=int)
    return ndimage.binary_dilation(x, structure=kernel, iterations=15)


def _rotation_3d(X, axis, theta, expand=True, fill=0.0, label=False, gpu=None):
    """3D rotation via torchvision. Old lines 268-323.

    axis 0: rotate in (W, D) plane (lateral/Yaw)
    axis 1: permute(1,0,2) -> rotate -> permute back -> flip (anterior-posterior/Pitch)
    axis 2: permute(2,1,0) -> rotate with -theta -> permute back -> flip
    """
    if gpu is not None:
        device = f'cuda:{gpu}'
    else:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    if isinstance(X, np.ndarray):
        X = np.copy(X)
        X = np.copy(X)
        X = torch.from_numpy(X).float()

    X = X.to(device)

    if axis == 0:
        interpolation_mode = InterpolationMode.NEAREST if label else InterpolationMode.BILINEAR
        X = rotate_torch(X, interpolation=interpolation_mode, angle=theta, expand=expand, fill=fill)

    elif axis == 1:
        X = X.permute((1, 0, 2))
        interpolation_mode = InterpolationMode.NEAREST if label else InterpolationMode.BILINEAR
        X = rotate_torch(X, interpolation=interpolation_mode, angle=theta, expand=expand, fill=fill)
        X = X.permute((1, 0, 2))
        X = torch.flip(X, [2])

    elif axis == 2:
        X = X.permute((2, 1, 0))
        interpolation_mode = InterpolationMode.NEAREST if label else InterpolationMode.BILINEAR
        X = rotate_torch(X, interpolation=interpolation_mode, angle=-theta, expand=expand, fill=fill)
        X = X.permute((2, 1, 0))
        X = torch.flip(X, [2])

    else:
        raise Exception('Not invalid axis')

    return X.squeeze(0)


def _batch_rotation_3d(X_batch, axis, theta, expand=True, gpu=None):
    """Rotate N 3D volumes simultaneously. Step 3 optimization.

    Args:
        X_batch: (N, D, W, H) tensor on GPU — N label volumes stacked
        axis: 0 (Yaw) or 1 (Pitch)
        theta: rotation angle
        expand: expand output to fit rotated image
        gpu: GPU device number
    Returns:
        (N, D', W', H') rotated tensor on GPU
    """
    device = f'cuda:{gpu}' if gpu is not None else 'cuda:0'
    interp = InterpolationMode.NEAREST  # always nearest for labels
    N, D, W, H = X_batch.shape

    if axis == 0:
        # (N, D, W, H) → (N*D, W, H) → rotate in (W, H) → (N*D, W', H') → (N, D, W', H')
        flat = X_batch.reshape(N * D, W, H)
        rotated = rotate_torch(flat, interpolation=interp, angle=theta, expand=expand, fill=0)
        W2, H2 = rotated.shape[1], rotated.shape[2]
        return rotated.reshape(N, D, W2, H2)

    elif axis == 1:
        # (N, D, W, H) → permute(0,2,1,3) → (N, W, D, H) → (N*W, D, H)
        # → rotate in (D, H) → (N*W, D', H') → (N, W, D', H')
        # → permute(0,2,1,3) → (N, D', W, H') → flip dim 3
        perm = X_batch.permute(0, 2, 1, 3).contiguous()  # (N, W, D, H)
        flat = perm.reshape(N * W, D, H)
        rotated = rotate_torch(flat, interpolation=interp, angle=theta, expand=expand, fill=0)
        D2, H2 = rotated.shape[1], rotated.shape[2]
        unflat = rotated.reshape(N, W, D2, H2)
        result = unflat.permute(0, 2, 1, 3)  # (N, D2, W, H2)
        return torch.flip(result, [3])

    else:
        raise ValueError(f'Unsupported axis for batch rotation: {axis}')


def _createMIP_single(tensor3d):
    """Max projection along last axis. Old line 328-329."""
    return torch.amax(tensor3d, dim=-1)


class _CreateMIP:
    """GPU MIP processor. Old lines 331-448.

    Usage:
        mip = _CreateMIP()
        result = mip.process_images(volume, 180, 3, y_i, x_i, axis=1, gpu=0)
    """

    def __init__(self):
        return

    def rotation_3d(self, X, axis, theta, expand=True, fill=0.0, label=False):
        """Rotate 3D volume on GPU. Old lines 345-388."""
        if isinstance(X, np.ndarray):
            X = np.copy(X)
            X = torch.from_numpy(X)

        X = X.to(self.device)

        if axis == 0:
            interpolation_mode = InterpolationMode.NEAREST if label else InterpolationMode.BILINEAR
            X = rotate_torch(X, interpolation=interpolation_mode, angle=theta, expand=expand, fill=fill)

        elif axis == 1:
            X = X.permute((1, 0, 2))
            interpolation_mode = InterpolationMode.NEAREST if label else InterpolationMode.BILINEAR
            X = rotate_torch(X, interpolation=interpolation_mode, angle=theta, expand=expand, fill=fill)
            X = X.permute((1, 0, 2))
            X = torch.flip(X, [2])

        elif axis == 2:
            X = X.permute((2, 1, 0))
            interpolation_mode = InterpolationMode.NEAREST if label else InterpolationMode.BILINEAR
            X = rotate_torch(X, interpolation=interpolation_mode, angle=-theta, expand=expand, fill=fill)
            X = X.permute((2, 1, 0))
            X = torch.flip(X, [2])

        else:
            raise ValueError('Invalid axis')

        return X

    def process_images(self, translated_img, angle, angle_step, y_i, x_i, axis, label=False, gpu=None):
        """Rotate volume at each angle and compute MIP. Old lines 390-448.

        Returns numpy array of shape (y_i, x_i, n_angles).
        """
        if gpu is not None:
            self.device = f'cuda:{gpu}'
        else:
            self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

        img_list = []
        angle_list = np.arange(0, angle, angle_step)

        for i in angle_list:
            if axis == 0:
                output1 = self.rotation_3d(translated_img, 0, -float(i), expand=True, label=label)
            elif axis == 1:
                output1 = self.rotation_3d(translated_img, 1, -float(i), expand=True, label=label)

            MIP = torch.zeros(y_i, x_i).to(self.device)

            MIP_r = output1.amax(-1)
            y_r, x_r = MIP_r.shape[0], MIP_r.shape[1]

            if axis == 0:
                if x_r > x_i:
                    slice_y = int((y_i - y_r) / 2)
                    slice_x = int((x_r - x_i) / 2)
                    MIP[slice_y:slice_y + y_r, :] = MIP_r[:, slice_x:slice_x + x_i]
                else:
                    slice_y = int((y_i - y_r) / 2)
                    slice_x = int((x_i - x_r) / 2)
                    MIP[slice_y:slice_y + y_r, slice_x:slice_x + x_r] = MIP_r

            elif axis == 1:
                if y_r > y_i:
                    slice_y = int((y_r - y_i) / 2)
                    slice_x = int((x_r - x_i) / 2)
                    MIP = MIP_r[slice_y:slice_y + y_i, slice_x:slice_x + x_i]
                else:
                    slice_y = int((y_i - y_r) / 2)
                    slice_x = int((x_i - x_r) / 2)
                    MIP[slice_y:slice_y + y_r, slice_x:slice_x + x_r] = MIP_r

            img_list.append(MIP)

        mip_img = torch.stack(img_list, dim=-1)
        mip_img_np = mip_img.cpu().numpy()

        return mip_img_np


def _mip_uid(base, suffix):
    """The MIP's UID made from the MRA's: base + '.' + suffix, as it always was, when that is a valid UID (at most 64
    characters); otherwise -- a long MRA UID made 67-68 characters, past DICOM's limit (2026-12-04) -- the UID 2.25.<n>
    of the name-based UUID (v5) of that over-long string: the same input gives the same UID (a rerun still replaces its
    own series), at most 44 characters."""
    import uuid
    uid = str(base) + '.' + suffix
    if len(uid) <= 64:
        return uid
    return '2.25.' + str(uuid.uuid5(uuid.NAMESPACE_OID, uid).int)


def _img_to_MIPdicom(dcm, img, tag, series, SE, angle, count, fixed_slice_thickness=None,
                     pixel_spacing=None, derivation=None):
    """Write MIP image into DICOM template. Old lines 184-251.

    Args:
        dcm: pydicom Dataset (template, will be modified in-place)
        img: 2D numpy array (y_i, x_i) — the MIP image
        tag: SeriesDescription string (e.g. 'MIP_Pitch')
        series: series UID suffix (3 for Pitch, 6 for Yaw)
        SE: SeriesNumber (850 for Pitch, 851 for Yaw)
        angle: angle identifier for SOP UID (string or int)
        count: slice index for IPP calculation
        fixed_slice_thickness: uniform slice thickness for the series
        pixel_spacing: the MIP's pixel spacing (mm) when it is not the template's,
            i.e. when the volume was downsampled; None keeps the template's
        derivation: DerivationDescription to record, e.g. the downsampling
    Returns:
        Modified dcm Dataset
    """
    y_i, x_i = img.shape
    # The template keeps its transfer syntax; a compressed one (JPEG lossless,
    # when gdcmconv was not there to decompress it) does not fit the raw pixels
    # written here, and pydicom refuses to write the file. Its pixels came
    # encapsulated, whatever the syntax is called (a private one too).
    encapsulated = 'PixelData' in dcm and dcm['PixelData'].is_undefined_length
    dcm.PixelData = img.tobytes()
    if encapsulated:
        dcm.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
        dcm.is_implicit_VR = False
        dcm.is_little_endian = True
        dcm['PixelData'].VR = 'OW'
        dcm['PixelData'].is_undefined_length = False
        for keyword in ('ExtendedOffsetTable', 'ExtendedOffsetTableLengths'):
            if keyword in dcm:
                delattr(dcm, keyword)
    dcm[0x08, 0x0008].value = ['DERIVED', 'SECONDARY', 'OTHER']
    dcm[0x08, 0x103E].value = tag
    dcm[0x20, 0x0011].value = SE

    dcm.add_new(0x00280006, 'US', 1)
    dcm[0x28, 0x0010].value = y_i
    dcm[0x28, 0x0011].value = x_i
    dcm[0x28, 0x0100].value = 16
    dcm[0x28, 0x0101].value = 16
    dcm[0x28, 0x0102].value = 15
    if pixel_spacing is not None:
        dcm.PixelSpacing = [format(pixel_spacing, '.6g')] * 2
    if derivation:
        dcm.DerivationDescription = derivation

    try:
        del dcm[0x28, 0x1050]
    except Exception:
        pass
    try:
        del dcm[0x28, 0x1051]
    except Exception:
        pass

    seriesiu = dcm[0x20, 0x000E].value
    new_seriesiu = _mip_uid(seriesiu, str(series))
    dcm[0x20, 0x000E].value = new_seriesiu
    sopiu = dcm[0x08, 0x0018].value
    new_sopiu = _mip_uid(sopiu, str(series) + str(angle))
    dcm[0x08, 0x0018].value = new_sopiu
    # The file meta names the instance the file holds; the template's still named the MRA slice (2026-12-04).
    file_meta = getattr(dcm, 'file_meta', None)
    if file_meta is not None and 'MediaStorageSOPInstanceUID' in file_meta:
        file_meta.MediaStorageSOPInstanceUID = new_sopiu

    PixelSpacing = dcm[0x28, 0x0030].value
    ImagePosition = dcm[0x20, 0x0032].value
    ImageOrientation = dcm[0x20, 0x0037].value

    row_vector = np.array(ImageOrientation[:3], dtype=np.float64)
    col_vector = np.array(ImageOrientation[3:], dtype=np.float64)
    normal_vector = np.cross(row_vector, col_vector)
    normal_vector = normal_vector / np.linalg.norm(normal_vector)

    if fixed_slice_thickness is not None:
        slice_thickness = fixed_slice_thickness
    elif hasattr(dcm, 'SliceThickness') and dcm.SliceThickness:
        slice_thickness = float(dcm.SliceThickness)
    elif hasattr(dcm, 'SpacingBetweenSlices') and dcm.SpacingBetweenSlices:
        slice_thickness = float(dcm.SpacingBetweenSlices)
    else:
        slice_thickness = float(np.mean(PixelSpacing))

    dcm.SliceThickness = slice_thickness
    dcm.SpacingBetweenSlices = slice_thickness

    new_position = np.array(ImagePosition, dtype=np.float64) - normal_vector * slice_thickness * count
    dcm[0x20, 0x0032].value = [float(new_position[0]), float(new_position[1]), float(new_position[2])]
    dcm[0x20, 0x1041].value = float(new_position[2])
    dcm[0x20, 0x0013].value = int(count)

    return dcm


# ── Main MIP function (old util_aneurysm.py lines 449-855) ──────────────────

def _create_MIP_pred_impl(path_dcm, path_nii, path_png, gpu_num, create_label_mip=False, *, mip_dtype=None, downsample_xy=None):
    """Generate MIP projections for Aneurysm MRA visualization.

    Creates MIP_Pitch and MIP_Yaw DICOM series + NIfTI files:
      - {path_dcm}/MIP_Pitch/*.dcm, {path_dcm}/MIP_Yaw/*.dcm
      - {path_nii}/MIP_Pitch.nii.gz (via dcm2niix)
      - {path_nii}/MIP_Pitch_pred.nii.gz (key film pred overlay)
      - {path_nii}/MIP_Pitch_vessel.nii.gz (vessel MIP)
      - Same for MIP_Yaw

    Args:
        path_dcm: DICOM directory containing MRA_BRAIN/ subfolder
        path_nii: NIfTI directory with MRA_BRAIN.nii.gz, Pred.nii.gz, Vessel.nii.gz
        path_png: directory with MIP_Pitch.png, MIP_Yaw.png landmark images
        gpu_num: GPU device number
        create_label_mip: if True, also process Label.nii.gz (for ground truth overlay)
    """
    # GPU device — if CUDA_VISIBLE_DEVICES is set, torch sees only device 0
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        gpu_num = 0

    # Parameters (old lines 451-454)
    angle = 180
    angle_step = 3
    Series = ['MIP_Pitch', 'MIP_Yaw']

    start = time.time()
    path_dcms = os.path.join(path_dcm, 'MRA_BRAIN')

    # ── Load NIfTI (old lines 461-477) ────────────────────────────────────
    img_nii = nib.load(os.path.join(path_nii, 'MRA_BRAIN.nii.gz'))
    img = np.array(img_nii.dataobj)
    pred_nii = nib.load(os.path.join(path_nii, 'Pred.nii.gz'))
    pred = np.array(pred_nii.dataobj)
    vessel_nii = nib.load(os.path.join(path_nii, 'Vessel.nii.gz'))
    vessel = np.array(vessel_nii.dataobj)

    if create_label_mip:
        label_nii = nib.load(os.path.join(path_nii, 'Label.nii.gz'))
        label = np.array(label_nii.dataobj)

    # Flip to CNN space
    img = _data_translate(img, img_nii)
    pred = _data_translate(pred, pred_nii)
    vessel = _data_translate(vessel, vessel_nii)
    if create_label_mip:
        label = _data_translate(label, label_nii)

    # Number of aneurysm labels (old lines 480-481)
    print('np.max(pred):', np.max(pred), type(np.max(pred)))
    pred_num = int(np.round(np.max(pred)))

    # ── Vessel dilation (old lines 483-489) ───────────────────────────────
    # Old used TF wrapper but actual computation is scipy binary_dilation
    vessel_di = _dilation3d(vessel > 0)
    vessel_img = (img * vessel_di).copy()

    # ── Z-axis trim to vessel extent (old lines 491-499) ─────────────────
    vessel_z = np.sum(vessel_img, axis=(0, 1))
    vessel_z_list = [y for y, z in enumerate(vessel_z) if z > 0]
    if not vessel_z_list:
        logger.warning("No vessel signal found — MIP skipped")
        return
    # The vessels' z range, widened to take in every lesion. Cut to the vessels
    # alone, a lesion lying outside them vanished from every MIP angle, and
    # the platform then refused the study's whole result for the empty MIP
    # entries it left behind. Unchanged when every lesion is inside.
    z_lo, z_hi = vessel_z_list[0], vessel_z_list[-1]
    pred_z_idx = np.where(np.sum(pred > 0, axis=(0, 1)) > 0)[0]
    if len(pred_z_idx):
        z_lo = min(z_lo, int(pred_z_idx[0]))
        z_hi = max(z_hi, int(pred_z_idx[-1]) + 1)
    vessel_img = vessel_img[:, :, z_lo:z_hi]
    vessel = vessel[:, :, z_lo:z_hi]
    pred = pred[:, :, z_lo:z_hi]
    if create_label_mip:
        label = label[:, :, z_lo:z_hi]
    y_i, x_i, z_i = img.shape  # ORIGINAL image shape (for MIP output dimensions)

    # ── Read DICOM template + calculate slice thickness (old lines 501-528)
    reader = sitk.ImageSeriesReader()
    dcms_tofmra = reader.GetGDCMSeriesFileNames(path_dcms)

    # MIP is a rotational sweep - each "slice" k is a 2D projection at rotation
    # angle k, not a physical z-slice. If we inherit source TOF SliceThickness
    # (typically 1.0 mm while xy ~ 0.3 mm) into the MIP DICOM output, viewers
    # display the MIP series with anisotropic aspect and lesions appear
    # stretched along the sweep axis. reslice_nifti_pred_nobrain already makes
    # the pre-MIP volume isotropic to xy spacing, so we use xy PixelSpacing as
    # the MIP slice_thickness -> platform viewer renders correct aspect ratio.
    # (2026-07-30 fix)
    dcm0 = pydicom.dcmread(dcms_tofmra[0])
    calculated_spacing = float(dcm0.PixelSpacing[0])
    print(f"MIP using isotropic slice_thickness (=XY PixelSpacing): "
          f"{calculated_spacing:.4f} mm")

    # ── Swap axes + upload to GPU ONCE (optimization: eliminates ~148 GB CPU↔GPU transfer)
    # Old code kept vessel_img/vessel as numpy → re-uploaded to GPU on every rotation call.
    # Now we upload once; process_images and _rotation_3d skip conversion for tensors.
    _device = f'cuda:{gpu_num}'
    # Env gate MIP_FP32 (default on) — reduces MIP peak VRAM roughly in half.
    # bilinear rotation on fp32 gives visually identical MIP output (verified
    # against fp64 baseline on 07225130; corr=1.000000, max abs diff=1/1820,
    # 99.9% voxels identical). fp64 was chosen historically for numerical
    # safety, not because MIP display needs it. Toggle MIP_FP32=0 to revert.
    if mip_dtype is None:
        mip_dtype = torch.float32 if os.environ.get('MIP_FP32', '1') == '1' else torch.float64
    _mip_dtype = mip_dtype

    # Fallback for huge volumes (create_MIP_pred's last attempt, when even fp16 at
    # native resolution does not fit): the volume is downsampled by ONE factor on
    # all three axes, so that the largest x,y side becomes downsample_xy. It must
    # stay isotropic -- reslice_nifti_pred_nobrain made it so and the rotations
    # (Yaw in the x,y plane, Pitch in the z,y plane) assume it -- and the MIP's
    # pixels are then 1/factor times the MRA's spacing, which the MIP DICOM states.
    # Until 2026-10-01 only x,y were resampled, to 512 each, and the DICOM kept the
    # MRA's PixelSpacing: rotated projections came out distorted and distances
    # read on the MIP off by native/512 (AIAA round-2 AI-7). Pred, vessel and
    # label go through the same zoom, so the overlays stay aligned; the MRA_BRAIN
    # axial DICOM is written elsewhere and not affected.
    mip_derivation = None
    if downsample_xy is not None and max(vessel_img.shape[0], vessel_img.shape[1]) > downsample_xy:
        from scipy.ndimage import zoom as _zoom
        _f = downsample_xy / max(vessel_img.shape[0], vessel_img.shape[1])
        _shape0 = vessel_img.shape
        vessel_img = _zoom(vessel_img.astype(np.float32), _f, order=1, prefilter=False)
        vessel = _zoom(vessel.astype(np.int16), _f, order=0, prefilter=False)
        pred = _zoom(pred.astype(np.int16), _f, order=0, prefilter=False)
        if create_label_mip:
            label = _zoom(label.astype(np.int16), _f, order=0, prefilter=False)
        # the MIP canvas follows the volume; spacing as written to DICOM (DS)
        y_i, x_i = vessel_img.shape[0], vessel_img.shape[1]
        calculated_spacing = float(format(calculated_spacing / _f, '.6g'))
        mip_derivation = ('MIP of the volume downsampled by %.4f on all axes for GPU '
                          'memory; pixel spacing %s mm' % (_f, format(calculated_spacing, '.6g')))
        logger.info('[MIP] downsampled by %.4f on all axes for GPU memory: %s -> %s, '
                    'MIP pixel spacing %.6g mm', _f, _shape0, vessel_img.shape, calculated_spacing)

    translated_vessel_img = torch.from_numpy(
        np.swapaxes(vessel_img, 0, -1).copy()).to(dtype=_mip_dtype, device=_device)
    translated_vessel = torch.from_numpy(
        np.swapaxes(vessel, 0, -1).copy()).to(dtype=_mip_dtype, device=_device)
    translated_pred = torch.from_numpy(
        np.swapaxes(pred, 0, -1).copy()).to(torch.int16).to(_device)
    if create_label_mip:
        translated_label = torch.from_numpy(
            np.round(np.swapaxes(label, 0, -1).copy()).astype(np.int16)
        ).to(_device)

    print('img.shape:', img.shape, 'translated_pred:', translated_pred.shape)

    # ── Process each series (old lines 546-847) ──────────────────────────
    for series in Series:
        # Clean and create output directory (prevents old file mixing)
        path_vesselMIP = os.path.join(path_dcm, series)
        if os.path.isdir(path_vesselMIP):
            shutil.rmtree(path_vesselMIP)
        os.makedirs(path_vesselMIP)

        # Landmark PNG (old lines 551-553)
        png_path = os.path.join(path_png, series + '.png')
        png_landmark = cv2.imread(png_path) if os.path.isfile(png_path) else None
        if png_landmark is not None:
            png_landmark = png_landmark[:, :, 0]

        # Series config (old lines 555-562)
        # Pitch: axis=1 (vertical rotation), Yaw: axis=0 (horizontal rotation)
        if series == 'MIP_Pitch':
            axis = 1
            SE = 850
            series_uid = 3
        elif series == 'MIP_Yaw':
            axis = 0
            SE = 851
            series_uid = 6

        # ── MIP images (vessel_img, bilinear — keep separate) ────────────
        start_img = time.time()
        createrMIP = _CreateMIP()
        createrMIP.device = _device
        MIP_images = createrMIP.process_images(
            translated_vessel_img, angle, angle_step, y_i, x_i,
            axis=axis, label=False, gpu=gpu_num
        ).astype('int16')

        # ── Merged: vessel MIP + pred occlusion (Step 2 optimization) ────
        # Old code rotated vessel 2x per angle (once in process_images, once in pred loop).
        # Now we rotate vessel ONCE and compute both vessel MIP and pred occlusion.
        angle_list = np.arange(0, angle, angle_step)
        n_angles = len(angle_list)
        MIP_vessels_list = []
        new_pred = torch.zeros((y_i, x_i, n_angles), dtype=torch.int16, device=_device)
        cover_ranges_pred = np.zeros((n_angles, pred_num))

        for count, ang in enumerate(angle_list):
            # Rotate vessel ONCE for this angle (nearest, label=True)
            rotated_vessel = createrMIP.rotation_3d(
                translated_vessel, axis, -float(ang), expand=True, label=True)

            # ── Vessel MIP (same center-crop/pad as process_images) ──
            MIP_v = torch.zeros(y_i, x_i, device=_device)
            MIP_r = rotated_vessel.amax(-1)
            y_r, x_r = MIP_r.shape[0], MIP_r.shape[1]

            if axis == 0:
                if x_r > x_i:
                    slice_y = int((y_i - y_r) / 2)
                    slice_x = int((x_r - x_i) / 2)
                    MIP_v[slice_y:slice_y + y_r, :] = MIP_r[:, slice_x:slice_x + x_i]
                else:
                    slice_y = int((y_i - y_r) / 2)
                    slice_x = int((x_i - x_r) / 2)
                    MIP_v[slice_y:slice_y + y_r, slice_x:slice_x + x_r] = MIP_r
            elif axis == 1:
                if y_r > y_i:
                    slice_y = int((y_r - y_i) / 2)
                    slice_x = int((x_r - x_i) / 2)
                    MIP_v = MIP_r[slice_y:slice_y + y_i, slice_x:slice_x + x_i]
                else:
                    slice_y = int((y_i - y_r) / 2)
                    slice_x = int((x_i - x_r) / 2)
                    MIP_v[slice_y:slice_y + y_r, slice_x:slice_x + x_r] = MIP_r

            MIP_vessels_list.append(MIP_v)

            # ── Pred occlusion (reuses rotated_vessel — no re-rotation) ──
            new_pred_slice = torch.zeros((y_i, x_i), dtype=torch.int16, device=_device)
            # Nearest-neighbour rotation commutes with picking one label (each output voxel is one source voxel,
            # value and all): the label map is rotated once per angle and each lesion taken from it -- the same
            # voxels as rotating each lesion's own mask, one rotation of the volume per angle instead of one per
            # lesion (2026-12-02).
            # The label map goes into the rotation as a uint8 copy made for it and dropped right after, as each
            # lesion's uint8 mask did before: the rotation takes the GPU memory it took (on a 24 GB card a
            # large volume's MIP already falls back to fp16 / downsampled when memory runs out, and which
            # fallback it takes must not change).
            rotated_pred_all = None
            if pred_num:
                pred_u8 = translated_pred.to(torch.uint8) if pred_num < 256 else translated_pred
                rotated_pred_all = _rotation_3d(pred_u8, axis, -float(ang), expand=True, label=True, gpu=gpu_num)
                del pred_u8
            for j in range(pred_num):
                # bool read as uint8 in place: the same 0/1 values without a second copy
                rotated_pred_one = (rotated_pred_all == j + 1).view(torch.uint8)

                pred_z = rotated_pred_one.sum(dim=(0, 1))
                # reshape, not squeeze: one slice deep at this angle made it 0-d
                # and [0] below an IndexError that cost the study its result
                pred_z_list = torch.nonzero(pred_z > 0, as_tuple=False).reshape(-1)

                if pred_z_list.numel() == 0:
                    pred_z_list = torch.tensor([1], device=_device)

                index_front = max(int(pred_z_list[0]) - 3, 1)
                index_back = min(int(pred_z_list[-1]) + 3, rotated_vessel.shape[-1] - 1)

                pred_mip = _createMIP_single(rotated_pred_one)
                pred_mip_s = pred_mip.clone()

                vessel_mip_front = _createMIP_single(rotated_vessel[:, :, :index_front])
                pred_mip[vessel_mip_front > 0] = 0

                vessel_mip_back = _createMIP_single(rotated_vessel[:, :, index_back:])
                pred_cover = pred_mip.clone()
                pred_cover[vessel_mip_back > 0] = 0

                extra_pred = torch.zeros((y_i, x_i), dtype=torch.int16, device=_device)
                y_r, x_r = pred_mip.shape

                if axis == 0:
                    if x_r > x_i:
                        slice_y = (y_i - y_r) // 2
                        slice_x = (x_r - x_i) // 2
                        extra_pred[slice_y:slice_y + y_r, :] = pred_mip[:, slice_x:slice_x + x_i]
                    else:
                        slice_y = (y_i - y_r) // 2
                        slice_x = (x_i - x_r) // 2
                        extra_pred[slice_y:slice_y + y_r, slice_x:slice_x + x_r] = pred_mip
                else:
                    if y_r > y_i:
                        slice_y = (y_r - y_i) // 2
                        slice_x = (x_r - x_i) // 2
                        extra_pred = pred_mip[slice_y:slice_y + y_i, slice_x:slice_x + x_i]
                    else:
                        slice_y = (y_i - y_r) // 2
                        slice_x = (x_i - x_r) // 2
                        extra_pred[slice_y:slice_y + y_r, slice_x:slice_x + x_r] = pred_mip

                new_pred_slice[extra_pred > 0] = j + 1

                if torch.sum(extra_pred) > 0:
                    cover_range = torch.sum(pred_cover).float() / torch.sum(pred_mip_s).float()
                    cover_range = min(cover_range.item(), 0.98)
                else:
                    cover_range = 0.0
                cover_ranges_pred[count, j] = cover_range

            new_pred[:, :, count] = new_pred_slice
            del rotated_pred_all

        # Download to CPU
        MIP_vessels = torch.stack(MIP_vessels_list, dim=-1).cpu().numpy().astype('int16')
        new_pred = new_pred.cpu().numpy().astype(np.int16)

        # ── Label MIP (old lines 662-740, same logic as pred) ────────────
        if create_label_mip:
            print('Processing label MIP...')
            count_label = 0
            label_num = int(np.round(np.max(label)))
            cover_ranges_label = np.zeros((int(MIP_images.shape[-1]), label_num))
            new_label = torch.zeros((y_i, x_i, angle_list.shape[0]), dtype=torch.int16, device='cuda')

            for i in angle_list:
                rotated_vessel = _rotation_3d(
                    translated_vessel, axis, -float(i), expand=True, label=True, gpu=gpu_num)

                new_label_slice = torch.zeros((y_i, x_i), dtype=torch.int16, device='cuda')
                for j in range(label_num):
                    label_one = (translated_label == j + 1).to(torch.uint8)

                    rotated_label_one = _rotation_3d(
                        label_one, axis, -float(i), expand=True, label=True, gpu=gpu_num)

                    label_z = rotated_label_one.sum(dim=(0, 1))
                    label_z_list = torch.nonzero(label_z > 0, as_tuple=False).reshape(-1)

                    if label_z_list.numel() == 0:
                        label_z_list = torch.tensor([1], device='cuda')

                    index_front = max(int(label_z_list[0]) - 3, 1)
                    index_back = min(int(label_z_list[-1]) + 3, rotated_vessel.shape[-1] - 1)

                    label_mip = _createMIP_single(rotated_label_one)
                    label_mip_s = label_mip.clone()

                    vessel_mip_front = _createMIP_single(rotated_vessel[:, :, :index_front])
                    label_mip[vessel_mip_front > 0] = 0

                    vessel_mip_back = _createMIP_single(rotated_vessel[:, :, index_back:])
                    label_cover = label_mip.clone()
                    label_cover[vessel_mip_back > 0] = 0

                    extra_label = torch.zeros((y_i, x_i), dtype=torch.int16, device='cuda')
                    y_r, x_r = label_mip.shape

                    if axis == 0:
                        if x_r > x_i:
                            slice_y = (y_i - y_r) // 2
                            slice_x = (x_r - x_i) // 2
                            extra_label[slice_y:slice_y + y_r, :] = label_mip[:, slice_x:slice_x + x_i]
                        else:
                            slice_y = (y_i - y_r) // 2
                            slice_x = (x_i - x_r) // 2
                            extra_label[slice_y:slice_y + y_r, slice_x:slice_x + x_r] = label_mip
                    else:
                        if y_r > y_i:
                            slice_y = (y_r - y_i) // 2
                            slice_x = (x_r - x_i) // 2
                            extra_label = label_mip[slice_y:slice_y + y_i, slice_x:slice_x + x_i]
                        else:
                            slice_y = (y_i - y_r) // 2
                            slice_x = (x_i - x_r) // 2
                            extra_label[slice_y:slice_y + y_r, slice_x:slice_x + x_r] = label_mip

                    new_label_slice[extra_label > 0] = j + 1

                    if torch.sum(extra_label) > 0:
                        cover_range = torch.sum(label_cover).float() / torch.sum(label_mip_s).float()
                        cover_range = min(cover_range.item(), 0.98)
                    else:
                        cover_range = 0.0
                    cover_ranges_label[count_label, j] = cover_range

                new_label[:, :, count_label] = new_label_slice
                count_label += 1

            new_label = new_label.cpu().numpy().astype(np.int16)
            print('Label MIP done')

        # ── Landmark overlay on first frame (old lines 742-760) ──────────
        MIP_mark = MIP_images[:, :, 0].astype('int16').copy()
        fig_pitch = np.zeros((y_i, x_i)).astype('int16')

        if png_landmark is not None:
            percentage_x = y_i / 512
            y_displacement = int(250 * percentage_x)
            x_displacement = int(110 * percentage_x)

            pitch_resize = resize(
                png_landmark,
                (int((png_landmark.shape[0] * percentage_x) / 3),
                 int((png_landmark.shape[1] * percentage_x) / 3)),
                order=0, mode='symmetric', cval=0, clip=False,
                preserve_range=False, anti_aliasing=None, anti_aliasing_sigma=None)

            fig_pitch[y_displacement:pitch_resize.shape[0] + y_displacement,
                      x_displacement:pitch_resize.shape[1] + x_displacement] = pitch_resize
            fig_pitch[fig_pitch > 0] = np.max(MIP_images[:, :, 0])
            output_pitch = cv2.add(MIP_mark, fig_pitch)
        else:
            output_pitch = MIP_mark

        # First DICOM with landmark (old lines 755-761)
        dcm_slice = pydicom.dcmread(dcms_tofmra[-1])
        new_dcm_seg = _img_to_MIPdicom(
            dcm_slice, output_pitch, series, series_uid, SE, '00', 0,
            fixed_slice_thickness=calculated_spacing,
            pixel_spacing=calculated_spacing if mip_derivation else None,
            derivation=mip_derivation)
        new_dcm_seg.save_as(os.path.join(
            path_vesselMIP, series + '_' + str(0).rjust(4, '0') + '_.dcm'))

        # All MIP angles as DICOM (old lines 764-768)
        for k in range(int(MIP_images.shape[-1])):
            dcm_slice = pydicom.dcmread(dcms_tofmra[-1])
            new_dcm_seg = _img_to_MIPdicom(
                dcm_slice, MIP_images[:, :, k], series, series_uid, SE, k, k + 1,
                fixed_slice_thickness=calculated_spacing,
                pixel_spacing=calculated_spacing if mip_derivation else None,
                derivation=mip_derivation)
            new_dcm_seg.save_as(os.path.join(
                path_vesselMIP, series + '_' + str(k).rjust(4, '0') + '.dcm'))

        # ── dcm2niix to get NIfTI with correct affine (old lines 770-776)
        # Remove old MIP NIfTI first — dcm2niix adds suffix (a,b,c) if file exists
        for _ext in ['.nii.gz', '.nii', '.json']:
            _old = os.path.join(path_nii, series + _ext)
            if os.path.isfile(_old):
                os.remove(_old)
        bash_line = 'dcm2niix -z y -f ' + series + ' -o ' + path_nii + ' ' + path_vesselMIP
        os.system(bash_line)

        img_pitch_nii = nib.load(os.path.join(path_nii, series + '.nii.gz'))

        # ── Save vessel MIP NIfTI (old lines 778-784) ────────────────────
        vessel_landmark = np.zeros((y_i, x_i, 1))
        vessel_pitch = np.concatenate([vessel_landmark, MIP_vessels], axis=-1)
        vessel_pitch = _data_translate_back(vessel_pitch, img_pitch_nii).astype('int16')
        vessel_pitch_nii = _nii_img_replace(img_pitch_nii, vessel_pitch)
        nib.save(vessel_pitch_nii, os.path.join(path_nii, series + '_vessel.nii.gz'))

        # ── Key film selection for pred (old lines 786-819) ──────────────
        # For each aneurysm: pick best 3 frames (least vessel occlusion + largest area)
        pred_top = np.zeros((new_pred.shape)).astype(int)
        for l in range(pred_num):
            cover_list = cover_ranges_pred[:, l]
            cover_z = np.where(cover_list == np.max(cover_list))[0]
            predone = (new_pred == l + 1).astype(int).copy()
            areas = list(np.sum(predone[:, :, cover_z], axis=(0, 1)))

            index_area = cover_z[areas.index(max(areas))]
            pred_area = np.zeros((new_pred.shape))
            if index_area == 0:
                pred_area[:, :, 0:3] = predone[:, :, 0:3]
            elif index_area == new_pred.shape[-1] - 1:
                # the last angle. Written as == shape[-1] this never held, so the
                # last angle fell to the branch below and kept 2 frames, not 3
                pred_area[:, :, -3:] = predone[:, :, -3:]
            else:
                pred_area[:, :, index_area - 1:index_area + 2] = predone[:, :, index_area - 1:index_area + 2]
            pred_top[pred_area > 0] = int(l + 1)

        # Save pred NIfTI (old lines 812-819)
        pred_landmark = np.zeros((y_i, x_i, 1))
        pred_top = np.concatenate([pred_landmark, pred_top], axis=-1)
        pred_top_save = _data_translate_back(pred_top, img_pitch_nii).astype('int16')
        pred_top_save_nii = _nii_img_replace(img_pitch_nii, pred_top_save)
        nib.save(pred_top_save_nii, os.path.join(path_nii, series + '_pred.nii.gz'))

        # ── Label key film (old lines 821-845, same logic as pred) ───────
        if create_label_mip:
            label_top = np.zeros((new_label.shape)).astype(int)
            for l in range(label_num):
                cover_list = cover_ranges_label[:, l]
                cover_z = np.where(cover_list == np.max(cover_list))[0]
                labelone = (new_label == l + 1).astype(int).copy()
                areas = list(np.sum(labelone[:, :, cover_z], axis=(0, 1)))

                index_area = cover_z[areas.index(max(areas))]
                label_area = np.zeros((new_label.shape))
                if index_area == 0:
                    label_area[:, :, 0:3] = labelone[:, :, 0:3]
                elif index_area == new_label.shape[-1] - 1:
                    label_area[:, :, -3:] = labelone[:, :, -3:]
                else:
                    label_area[:, :, index_area - 1:index_area + 2] = labelone[:, :, index_area - 1:index_area + 2]
                label_top[label_area > 0] = int(l + 1)

            label_landmark = np.zeros((y_i, x_i, 1))
            label_top = np.concatenate([label_landmark, label_top], axis=-1)
            label_top_save = _data_translate_back(label_top, img_pitch_nii).astype('int16')
            label_top_save_nii = _nii_img_replace(img_pitch_nii, label_top_save)
            nib.save(label_top_save_nii, os.path.join(path_nii, series + '_label.nii.gz'))

    # ── GPU cleanup (old lines 849-853) ──────────────────────────────────
    del translated_pred
    if create_label_mip:
        del translated_label
    torch.cuda.empty_cache()

    logger.info("MIP done: %.0fs total", time.time() - start)


# ── 3b. Fast MIP (2026-12-04) ───────────────────────────────────────────────
#
# _create_MIP_pred_impl turns the whole volume three times per angle (MRA bilinear; vessel and lesion labels nearest),
# each time building the full rotated volume on the expanded canvas -- plus torchvision's fill handling, which copies
# it once more and, for nearest, indexes it with a boolean mask (7.4 GB at once for a 704x704x472 volume) -- and only
# then reduces it. 360 such volumes per case: most of the MIP time, and the GPU memory that sends a large TOF to fp16
# or to a 512 volume (so one case got different MIP resolutions depending on what else held the card).
#
# The fast version computes the same numbers without building any rotated volume:
#  * a rotation about one axis is the same 2D rotation of every slice across that axis, each on its own (torchvision
#    runs them as the channels of one grid_sample): the slices go a block at a time, and of each block's rotated
#    planes only the max along the projection is kept;
#  * of each plane only the output window that the block's nonzero pixels can reach is sampled; the rest is exactly
#    zero (zero voxels or zero padding), so a row's max is max(window max, 0);
#  * torchvision's fill=0 is img * mask for bilinear (mask: the same grid_sample of a plane of ones; the added
#    (1 - mask) * 0 is a signed zero) and changes nothing for nearest;
#  * the nearest rotations are one index map per angle -- which source pixel each output pixel takes, read from
#    grid_sample itself on planes of row and column numbers, so the very same pixel -- and a gather of uint8 labels;
#    the lesion occlusion test needs, per ray, only the first and last depth holding vessel;
#  * the 15 x 3x3x3 binary dilation is one 31-voxel box: three 1D max filters on the GPU;
#  * the volumes go to the GPU in their NIfTI layout, slab by slab, and are flipped / masked there;
#  * nothing is written before both sweeps are done; then each series' files on a thread of their own, the DICOM
#    template read once.
# The same files as _create_MIP_pred_impl, value for value. MIP_IMPL=legacy runs the old one.

class _FastMIPUnsupported(Exception):
    """An input the fast MIP does not reproduce value for value; create_MIP_pred then runs the legacy one."""


class _FastMIPWriteError(Exception):
    """Writing the MIP files failed (disk, dcm2niix, ...): no legacy retry -- legacy writes the same files the same way
    (into the live folders, as it always did) and would fail alike; the case fails and is rerun, as before."""


def _fast_rotate_geometry(h, w, angle, dtype, device):
    """The grid torchvision's rotate(img, angle, expand=True) samples an (h, w) plane with: the same calls
    (functional.rotate -> _functional_tensor.rotate), so the same numbers. Returns grid (1, oh, ow, 2), matrix, oh, ow."""
    from torchvision.transforms import functional as _TF
    try:
        from torchvision.transforms import _functional_tensor as _TFt
    except ImportError:                      # torchvision < 0.15
        from torchvision.transforms import functional_tensor as _TFt
    matrix = _TF._get_inverse_affine_matrix([0.0, 0.0], -angle, [0.0, 0.0], 1.0, [0.0, 0.0])
    ow, oh = _TFt._compute_affine_output_size(matrix, w, h)
    theta = torch.tensor(matrix, dtype=dtype, device=device).reshape(1, 2, 3)
    grid = _TFt._gen_affine_grid(theta, w=w, h=h, ow=ow, oh=oh)
    return grid, matrix, oh, ow


def _fast_window(inv, matrix, h, w, oh, ow, r0, r1, s0, s1, margin=3):
    """Output rows i0..i1 and columns j0..j1 (inclusive) outside which no output pixel takes anything from source rows
    r0..r1, columns s0..s1: bilinear reaches 1 pixel past its sample point, nearest half a pixel; the margin covers
    that and the grid's rounding. None when the window misses the canvas. inv: inverse of the matrix's 2x2 part."""
    # grid_sample's source point for output (i, j): col = m0*x + m1*y + m2 + (w-1)/2, row = m3*x + m4*y + m5 + (h-1)/2,
    # x = j - ow/2 + 0.5, y = i - oh/2 + 0.5 (torchvision's base grid, align_corners=False)
    pts = np.array([[sx - (w - 1) / 2.0 - matrix[2], sy - (h - 1) / 2.0 - matrix[5]]
                    for sx in (s0 - margin, s1 + margin) for sy in (r0 - margin, r1 + margin)])
    xy = pts @ inv.T
    j = xy[:, 0] + ow / 2.0 - 0.5
    i = xy[:, 1] + oh / 2.0 - 0.5
    i0, i1 = max(int(np.floor(i.min())) - margin, 0), min(int(np.ceil(i.max())) + margin, oh - 1)
    j0, j1 = max(int(np.floor(j.min())) - margin, 0), min(int(np.ceil(j.max())) + margin, ow - 1)
    return None if i0 > i1 or j0 > j1 else (i0, i1, j0, j1)


def _fast_index_map(grid, h, w):
    """For each output pixel, the source pixel nearest-neighbour grid_sample takes from an (h, w) plane, as an index
    into the plane flattened (h * w: outside, i.e. zero padding). Read from grid_sample itself on planes holding each
    pixel's row and column number, so it is the same pixel; the numbers are exact in the grid's dtype (the caller
    checks the plane size)."""
    dt, dev = grid.dtype, grid.device
    rows = torch.arange(1, h + 1, dtype=dt, device=dev).view(h, 1).expand(h, w)
    cols = torch.arange(1, w + 1, dtype=dt, device=dev).view(1, w).expand(h, w)
    rc = torch.nn.functional.grid_sample(torch.stack((rows, cols))[None], grid, mode='nearest',
                                         padding_mode='zeros', align_corners=False)[0]
    r, c = rc[0].long(), rc[1].long()
    return torch.where((r > 0) & (c > 0), (r - 1) * w + (c - 1), torch.full_like(r, h * w))


def _fast_planes(t, axis, c0, c1):
    """Slices c0..c1 across the rotation axis as (c, H, W) planes, as rotation_3d hands them to rotate():
    Yaw (axis 0) rotates t[c] in (dim 1, dim 2), Pitch (axis 1) t[:, c] in (dim 0, dim 2)."""
    return t[c0:c1] if axis == 0 else t[:, c0:c1, :].permute(1, 0, 2)


def _fast_extents(t, axis):
    """Per slice across the rotation axis: whether it has a nonzero pixel, and the row / column range they span."""
    nz = t != 0
    rows, cols = (nz.any(2), nz.any(1)) if axis == 0 else (nz.any(2).t(), nz.any(0))
    del nz

    def lohi(m):
        n = m.shape[1]
        idx = torch.arange(n, device=m.device)
        return torch.where(m, idx, n).amin(1).cpu().numpy(), torch.where(m, idx, -1).amax(1).cpu().numpy()
    (r0, r1), (s0, s1) = lohi(rows), lohi(cols)
    return r1 >= 0, r0, r1, s0, s1


def _fast_blocks(ext, per_block):
    """Runs of up to per_block slices from the first to the last one with content: (c0, c1, rows, cols of their
    union); runs without content are skipped (their projections are zero)."""
    has, r0, r1, s0, s1 = ext
    idx = np.flatnonzero(has)
    if not len(idx):
        return
    c, last = int(idx[0]), int(idx[-1])
    while c <= last:
        c1 = min(c + per_block, last + 1)
        sel = has[c:c1]
        if sel.any():
            yield (c, c1, int(r0[c:c1][sel].min()), int(r1[c:c1][sel].max()),
                   int(s0[c:c1][sel].min()), int(s1[c:c1][sel].max()))
        c = c1


def _fast_box_dilate(m, radius=15):
    """ndimage.binary_dilation(m, ones((3, 3, 3)), iterations=radius), bool tensor in and out: repeated 3x3x3
    dilations make one (2*radius+1)-voxel box (Chebyshev distance; the volume being a box, clipping at its border on
    each pass loses nothing), and a box is three 1D maxima."""
    k = 2 * radius + 1
    try:
        x = m.to(torch.float16)[None, None]
        for ks in ((k, 1, 1), (1, k, 1), (1, 1, k)):
            x = torch.nn.functional.max_pool3d(x, kernel_size=ks, stride=1, padding=tuple(v // 2 for v in ks))
        return x[0, 0] > 0
    except (RuntimeError, NotImplementedError):     # no max_pool3d here (device, memory): the same box on the CPU
        a = m.cpu().numpy().astype(np.uint8)
        for ax in range(3):
            a = ndimage.maximum_filter1d(a, size=k, axis=ax, mode='constant', cval=0)
        return torch.from_numpy(a > 0).to(m.device)


def _fast_translated_slabs(raw, nii, device, slab=32):
    """np.swapaxes(_data_translate(raw, nii), 0, -1), built on the device slab by slab of raw's last axis (which
    becomes the first, reversed): yields (z0, z1, t), t that slab's part in raw's dtype (widened where torch has
    no such dtype)."""
    if not raw.dtype.isnative:
        raw = raw.astype(raw.dtype.newbyteorder('='))
    widen = {np.dtype(np.uint16): np.int32, np.dtype(np.uint32): np.int64, np.dtype(np.float16): np.float32}
    if raw.dtype == np.uint64 or raw.dtype.kind not in 'biuf':
        raise _FastMIPUnsupported('NIfTI data type %s' % raw.dtype)
    K = raw.shape[2]
    qflip = nii.header['pixdim'][0] > 0
    for k0 in range(0, K, slab):
        k1 = min(k0 + slab, K)
        a = raw[:, :, k0:k1]
        if a.dtype in widen:
            a = a.astype(widen[a.dtype])
        t = torch.from_numpy(a).to(device)
        t = t.swapaxes(0, 1).flip(0).flip(-1)           # _data_translate
        if qflip:
            t = t.flip(1)
        yield K - k1, K - k0, t.swapaxes(0, -1)


def _fast_place(MIP_r, axis, y_i, x_i, device):
    """The centre crop / pad of one angle's projection onto the (y_i, x_i) canvas: process_images' code, verbatim
    (the vessel loop's is the same)."""
    MIP = torch.zeros(y_i, x_i).to(device)
    y_r, x_r = MIP_r.shape[0], MIP_r.shape[1]
    if axis == 0:
        if x_r > x_i:
            slice_y = int((y_i - y_r) / 2)
            slice_x = int((x_r - x_i) / 2)
            MIP[slice_y:slice_y + y_r, :] = MIP_r[:, slice_x:slice_x + x_i]
        else:
            slice_y = int((y_i - y_r) / 2)
            slice_x = int((x_i - x_r) / 2)
            MIP[slice_y:slice_y + y_r, slice_x:slice_x + x_r] = MIP_r
    elif axis == 1:
        if y_r > y_i:
            slice_y = int((y_r - y_i) / 2)
            slice_x = int((x_r - x_i) / 2)
            MIP = MIP_r[slice_y:slice_y + y_i, slice_x:slice_x + x_i]
        else:
            slice_y = int((y_i - y_r) / 2)
            slice_x = int((x_i - x_r) / 2)
            MIP[slice_y:slice_y + y_r, slice_x:slice_x + x_r] = MIP_r
    return MIP


class _FastSeries:
    """One series' rotation sweep (axis 0 Yaw, 1 Pitch) over the (Z, X, Y) volumes, as _create_MIP_pred_impl lays
    them out: vol the vessel-masked MRA (mip dtype), ves the vessel labels (uint8 when they are integers 0..255, else
    the mip dtype), pred the uint8 (int16 from 256 lesions on) lesion labels."""

    def __init__(self, vol, ves, pred, pred_num, axis, dtype, device, block_bytes):
        self.axis, self.dtype, self.dev, self.pred_num = axis, dtype, device, pred_num
        self.C = vol.shape[0] if axis == 0 else vol.shape[1]
        self.H = vol.shape[1] if axis == 0 else vol.shape[0]
        self.W = vol.shape[2]
        if max(self.H, self.W) + 1 > (2048 if dtype == torch.float16 else 2 ** 24):
            raise _FastMIPUnsupported('plane %dx%d' % (self.H, self.W))
        self.vol, self.block_bytes = vol, block_bytes
        self.ext_img, self.ext_ves = _fast_extents(vol, axis), _fast_extents(ves, axis)
        C, HW = self.C, self.H * self.W
        self.ves_flat = torch.cat((_fast_planes(ves, axis, 0, C).reshape(C, HW),
                                   torch.zeros((C, 1), dtype=ves.dtype, device=device)), 1)
        self.lesions = [None] * pred_num
        self.pred_flat = None
        if pred_num:
            self.pred_flat = torch.cat((_fast_planes(pred, axis, 0, C).reshape(C, HW),
                                        torch.zeros((C, 1), dtype=pred.dtype, device=device)), 1)
            # each label's box (dim 0, 1, 2 ranges), slab by slab so a dense Pred cannot blow up the index arrays
            lo = torch.full((pred_num + 1, 3), 2 ** 62, dtype=torch.long, device=device)
            hi = torch.full((pred_num + 1, 3), -1, dtype=torch.long, device=device)
            step = max(1, int(block_bytes // (40 * max(1, pred.shape[1] * pred.shape[2]))))   # ~40 B per voxel
            for z0 in range(0, pred.shape[0], step):
                nz = torch.nonzero(pred[z0:z0 + step])
                val = pred[z0:z0 + step][nz[:, 0], nz[:, 1], nz[:, 2]].long()
                keep = (val >= 1) & (val <= pred_num)
                nz, val = nz[keep], val[keep]
                nz[:, 0] += z0
                idx = val[:, None].expand(-1, 3).contiguous()
                lo.scatter_reduce_(0, idx, nz, 'amin')
                hi.scatter_reduce_(0, idx, nz, 'amax')
            lo, hi = lo.cpu().numpy(), hi.cpu().numpy()
            order = (0, 1, 2) if axis == 0 else (1, 0, 2)          # this series' (channel, row, column)
            for L in range(1, pred_num + 1):
                if hi[L, 0] >= 0:
                    c, r, s_ = order
                    self.lesions[L - 1] = (int(lo[L, c]), int(hi[L, c]), int(lo[L, r]), int(hi[L, r]),
                                           int(lo[L, s_]), int(hi[L, s_]))
        self.ones = torch.ones((1, 1, self.H, self.W), dtype=dtype, device=device)

    def angle(self, a):
        """The projections of rotate(..., angle=a): image row maxima R (C, oh) in the mip dtype; vessel row maxima VM,
        first / last depth holding vessel VF / VL (ow / -1: none), int32; and a generator giving, lesion by lesion
        (one presence map held at a time), None or (presence (C, oh) bool, first depth, last depth). Depth counts along
        the projection as the legacy rotated volume's last axis does (flipped for Pitch). Rows: the slices across the
        axis; columns: the output rows oh."""
        F_ = torch.nn.functional
        C, H, W, dt, dev = self.C, self.H, self.W, self.dtype, self.dev
        grid, matrix, oh, ow = _fast_rotate_geometry(H, W, a, dt, dev)
        inv = np.linalg.inv(np.array([[matrix[0], matrix[1]], [matrix[3], matrix[4]]], dtype=np.float64))
        mask = F_.grid_sample(self.ones, grid, mode='bilinear', padding_mode='zeros', align_corners=False)[0]
        depth = torch.arange(ow, device=dev, dtype=torch.int32)
        if self.axis == 1:
            depth = (ow - 1) - depth
        partial = lambda j0, j1: j0 > 0 or j1 < ow - 1

        R = torch.zeros((C, oh), dtype=dt, device=dev)
        per = max(1, int(self.block_bytes // (oh * ow * torch.finfo(dt).bits // 8)))
        for c0, c1, r0, r1, s0, s1 in _fast_blocks(self.ext_img, per):
            win = _fast_window(inv, matrix, H, W, oh, ow, r0, r1, s0, s1)
            if win is None:
                continue
            i0, i1, j0, j1 = win
            o = F_.grid_sample(_fast_planes(self.vol, self.axis, c0, c1)[None], grid[:, i0:i1 + 1, j0:j1 + 1],
                               mode='bilinear', padding_mode='zeros', align_corners=False)[0]
            o.mul_(mask[:, i0:i1 + 1, j0:j1 + 1])
            m = o.amax(-1)
            del o
            if partial(j0, j1):
                m.clamp_(min=0)
            R[c0:c1, i0:i1 + 1] = m

        lin_v = _fast_index_map(grid, H, W)
        VM = torch.zeros((C, oh), dtype=self.ves_flat.dtype, device=dev)
        VF = torch.full((C, oh), ow, dtype=torch.int32, device=dev)
        VL = torch.full((C, oh), -1, dtype=torch.int32, device=dev)
        per = max(1, int(self.block_bytes // (oh * ow * 12)))
        for c0, c1, r0, r1, s0, s1 in _fast_blocks(self.ext_ves, per):
            win = _fast_window(inv, matrix, H, W, oh, ow, r0, r1, s0, s1)
            if win is None:
                continue
            i0, i1, j0, j1 = win
            lw = lin_v[i0:i1 + 1, j0:j1 + 1]
            g = self.ves_flat[c0:c1].index_select(1, lw.reshape(-1)).view(c1 - c0, *lw.shape)
            m = g.amax(-1)
            if g.is_floating_point() and partial(j0, j1):
                m.clamp_(min=0)
            VM[c0:c1, i0:i1 + 1] = m
            hit = g > 0
            del g
            d = depth[j0:j1 + 1]
            VF[c0:c1, i0:i1 + 1] = torch.where(hit, d, ow).amin(-1)
            VL[c0:c1, i0:i1 + 1] = torch.where(hit, d, -1).amax(-1)
            del hit

        def lesions():
            if not self.pred_num:
                return
            # the lesion labels are rotated from uint8 / int16, which torchvision samples with a float32 grid
            lin_p = lin_v if dt == torch.float32 else _fast_index_map(
                _fast_rotate_geometry(H, W, a, torch.float32, dev)[0], H, W)
            for L0, box in enumerate(self.lesions):
                if box is None:
                    yield None
                    continue
                c_lo, c_hi, r0, r1, s0, s1 = box
                win = _fast_window(inv, matrix, H, W, oh, ow, r0, r1, s0, s1)
                if win is None:
                    yield None
                    continue
                i0, i1, j0, j1 = win
                lw = lin_p[i0:i1 + 1, j0:j1 + 1].reshape(-1)
                d = depth[j0:j1 + 1]
                pres = torch.zeros((C, oh), dtype=torch.bool, device=dev)
                first, last = ow, -1
                per = max(1, int(self.block_bytes // (lw.numel() * 12)))     # a large lesion: in blocks too
                for b0 in range(c_lo, c_hi + 1, per):
                    b1 = min(b0 + per, c_hi + 1)
                    g = self.pred_flat[b0:b1].index_select(1, lw).view(b1 - b0, i1 - i0 + 1, j1 - j0 + 1) == (L0 + 1)
                    if not bool(g.any()):
                        continue
                    pres[b0:b1, i0:i1 + 1] = g.any(-1)
                    first = min(first, int(torch.where(g, d, ow).amin()))
                    last = max(last, int(torch.where(g, d, -1).amax()))
                    del g
                yield None if last < 0 else (pres, first, last)
        return R, VM, VF, VL, lesions(), oh, ow


def _fast_sweep(fs, angle_list, y_i, x_i):
    """One series' outputs as the legacy loops make them: MIP_images, MIP_vessels, new_pred (numpy int16, (y_i, x_i,
    n_angles)) and cover_ranges_pred (n_angles, pred_num)."""
    axis, dev, dt, pred_num = fs.axis, fs.dev, fs.dtype, fs.pred_num
    lay = (lambda x: x) if axis == 0 else (lambda x: x.t())
    mips, vmips, preds = [], [], []
    cover_ranges_pred = np.zeros((len(angle_list), pred_num))
    for count, ang in enumerate(angle_list):
        R, VM, VF, VL, les, oh, ow = fs.angle(-float(ang))
        # each frame to the CPU as soon as it is made (only the current one on the GPU); stacked there, the same
        # values as legacy's stack on the GPU
        mips.append(_fast_place(lay(R), axis, y_i, x_i, dev).cpu())
        vmips.append(_fast_place(lay(VM.to(dt)), axis, y_i, x_i, dev).cpu())
        new_pred_slice = torch.zeros((y_i, x_i), dtype=torch.int16, device=dev)
        VFl, VLl = lay(VF), lay(VL)
        for j, les_j in zip(range(pred_num), les):
            if les_j is None:          # no voxel of the lesion at this angle: legacy takes depth 1
                pred_mip = torch.zeros(VFl.shape, dtype=torch.uint8, device=dev)
                first = last = 1
            else:
                pres, first, last = les_j
                pred_mip = lay(pres).to(torch.uint8)
                del pres, les_j
            index_front = max(first - 3, 1)
            index_back = min(last + 3, ow - 1)
            pred_mip_s = pred_mip.clone()
            pred_mip[VFl < index_front] = 0          # = vessel_mip_front > 0
            pred_cover = pred_mip.clone()
            pred_cover[VLl >= index_back] = 0        # = vessel_mip_back > 0

            # from here _create_MIP_pred_impl's pred loop, verbatim
            extra_pred = torch.zeros((y_i, x_i), dtype=torch.int16, device=dev)
            y_r, x_r = pred_mip.shape

            if axis == 0:
                if x_r > x_i:
                    slice_y = (y_i - y_r) // 2
                    slice_x = (x_r - x_i) // 2
                    extra_pred[slice_y:slice_y + y_r, :] = pred_mip[:, slice_x:slice_x + x_i]
                else:
                    slice_y = (y_i - y_r) // 2
                    slice_x = (x_i - x_r) // 2
                    extra_pred[slice_y:slice_y + y_r, slice_x:slice_x + x_r] = pred_mip
            else:
                if y_r > y_i:
                    slice_y = (y_r - y_i) // 2
                    slice_x = (x_r - x_i) // 2
                    extra_pred = pred_mip[slice_y:slice_y + y_i, slice_x:slice_x + x_i]
                else:
                    slice_y = (y_i - y_r) // 2
                    slice_x = (x_i - x_r) // 2
                    extra_pred[slice_y:slice_y + y_r, slice_x:slice_x + x_r] = pred_mip

            new_pred_slice[extra_pred > 0] = j + 1

            if torch.sum(extra_pred) > 0:
                cover_range = torch.sum(pred_cover).float() / torch.sum(pred_mip_s).float()
                cover_range = min(cover_range.item(), 0.98)
            else:
                cover_range = 0.0
            cover_ranges_pred[count, j] = cover_range
        preds.append(new_pred_slice.cpu())
    MIP_images = torch.stack(mips, dim=-1).cpu().numpy().astype('int16')
    MIP_vessels = torch.stack(vmips, dim=-1).cpu().numpy().astype('int16')
    new_pred = torch.stack(preds, dim=-1).cpu().numpy().astype(np.int16)
    return MIP_images, MIP_vessels, new_pred, cover_ranges_pred


def _fast_write_series(series, path_dcm, path_nii, path_png, dcms_tofmra, calculated_spacing, y_i, x_i,
                       MIP_images, MIP_vessels, new_pred, cover_ranges_pred, pred_num):
    """_create_MIP_pred_impl's per-series output, verbatim but for the DICOM template, read once and copied for each
    frame (it was read again for each): landmark frame, the angle frames, dcm2niix, vessel and key-film NIfTI."""
    import copy
    SE, series_uid = (850, 3) if series == 'MIP_Pitch' else (851, 6)
    path_vesselMIP = os.path.join(path_dcm, series)
    if os.path.isdir(path_vesselMIP):
        shutil.rmtree(path_vesselMIP)
    os.makedirs(path_vesselMIP)

    png_path = os.path.join(path_png, series + '.png')
    png_landmark = cv2.imread(png_path) if os.path.isfile(png_path) else None
    if png_landmark is not None:
        png_landmark = png_landmark[:, :, 0]

    # ── Landmark overlay on first frame ──
    MIP_mark = MIP_images[:, :, 0].astype('int16').copy()
    fig_pitch = np.zeros((y_i, x_i)).astype('int16')

    if png_landmark is not None:
        percentage_x = y_i / 512
        y_displacement = int(250 * percentage_x)
        x_displacement = int(110 * percentage_x)

        pitch_resize = resize(
            png_landmark,
            (int((png_landmark.shape[0] * percentage_x) / 3),
             int((png_landmark.shape[1] * percentage_x) / 3)),
            order=0, mode='symmetric', cval=0, clip=False,
            preserve_range=False, anti_aliasing=None, anti_aliasing_sigma=None)

        fig_pitch[y_displacement:pitch_resize.shape[0] + y_displacement,
                  x_displacement:pitch_resize.shape[1] + x_displacement] = pitch_resize
        fig_pitch[fig_pitch > 0] = np.max(MIP_images[:, :, 0])
        output_pitch = cv2.add(MIP_mark, fig_pitch)
    else:
        output_pitch = MIP_mark

    template = pydicom.dcmread(dcms_tofmra[-1])
    new_dcm_seg = _img_to_MIPdicom(
        copy.deepcopy(template), output_pitch, series, series_uid, SE, '00', 0,
        fixed_slice_thickness=calculated_spacing, pixel_spacing=None, derivation=None)
    new_dcm_seg.save_as(os.path.join(
        path_vesselMIP, series + '_' + str(0).rjust(4, '0') + '_.dcm'))

    for k in range(int(MIP_images.shape[-1])):
        new_dcm_seg = _img_to_MIPdicom(
            copy.deepcopy(template), MIP_images[:, :, k], series, series_uid, SE, k, k + 1,
            fixed_slice_thickness=calculated_spacing, pixel_spacing=None, derivation=None)
        new_dcm_seg.save_as(os.path.join(
            path_vesselMIP, series + '_' + str(k).rjust(4, '0') + '.dcm'))

    # ── dcm2niix to get NIfTI with correct affine ──
    for _ext in ['.nii.gz', '.nii', '.json']:
        _old = os.path.join(path_nii, series + _ext)
        if os.path.isfile(_old):
            os.remove(_old)
    bash_line = 'dcm2niix -z y -f ' + series + ' -o ' + path_nii + ' ' + path_vesselMIP
    os.system(bash_line)

    img_pitch_nii = nib.load(os.path.join(path_nii, series + '.nii.gz'))

    # ── Save vessel MIP NIfTI ──
    vessel_landmark = np.zeros((y_i, x_i, 1))
    vessel_pitch = np.concatenate([vessel_landmark, MIP_vessels], axis=-1)
    vessel_pitch = _data_translate_back(vessel_pitch, img_pitch_nii).astype('int16')
    vessel_pitch_nii = _nii_img_replace(img_pitch_nii, vessel_pitch)
    nib.save(vessel_pitch_nii, os.path.join(path_nii, series + '_vessel.nii.gz'))

    # ── Key film selection for pred: best 3 frames per aneurysm ──
    pred_top = np.zeros((new_pred.shape)).astype(int)
    for l in range(pred_num):
        cover_list = cover_ranges_pred[:, l]
        cover_z = np.where(cover_list == np.max(cover_list))[0]
        predone = (new_pred == l + 1).astype(int).copy()
        areas = list(np.sum(predone[:, :, cover_z], axis=(0, 1)))

        index_area = cover_z[areas.index(max(areas))]
        pred_area = np.zeros((new_pred.shape))
        if index_area == 0:
            pred_area[:, :, 0:3] = predone[:, :, 0:3]
        elif index_area == new_pred.shape[-1] - 1:
            pred_area[:, :, -3:] = predone[:, :, -3:]
        else:
            pred_area[:, :, index_area - 1:index_area + 2] = predone[:, :, index_area - 1:index_area + 2]
        pred_top[pred_area > 0] = int(l + 1)

    pred_landmark = np.zeros((y_i, x_i, 1))
    pred_top = np.concatenate([pred_landmark, pred_top], axis=-1)
    pred_top_save = _data_translate_back(pred_top, img_pitch_nii).astype('int16')
    pred_top_save_nii = _nii_img_replace(img_pitch_nii, pred_top_save)
    nib.save(pred_top_save_nii, os.path.join(path_nii, series + '_pred.nii.gz'))


class _FastProf:
    """Stage times with the GPU synchronised at each mark (MIP_PROFILE=1), printed at the end."""

    def __init__(self, on, device):
        self.on, self.dev, self.t, self.last = on, device, {}, time.time()

    def mark(self, name):
        if not self.on:
            return
        if self.dev.type == 'cuda':
            torch.cuda.synchronize(self.dev)
        now = time.time()
        self.t[name] = self.t.get(name, 0.0) + now - self.last
        self.last = now

    def report(self, extra=''):
        if self.on:
            print('[MIP fast] ' + '  '.join('%s %.2fs' % kv for kv in self.t.items()) + extra, flush=True)


def _create_MIP_pred_fast(path_dcm, path_nii, path_png, gpu_num, *, mip_dtype=torch.float32):
    """_create_MIP_pred_impl's MIP_Pitch / MIP_Yaw DICOM and NIfTI, value for value, without rotated volumes (see the
    note above); the volume's own resolution, fp32 or fp64. What it does not reproduce exactly raises
    _FastMIPUnsupported before anything is written."""
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        gpu_num = 0
    if mip_dtype not in (torch.float32, torch.float64):
        raise _FastMIPUnsupported('dtype %s' % mip_dtype)
    angle = 180
    angle_step = 3
    start = time.time()
    path_dcms = os.path.join(path_dcm, 'MRA_BRAIN')
    _device = f'cuda:{gpu_num}'
    dev = torch.device(_device)
    prof = _FastProf(os.environ.get('MIP_PROFILE') == '1', dev)
    # MIP_FAST_BLOCK_MB bounds the per-block work (slices x output window); on top of it come the resident volumes
    # and per-angle plane-sized arrays (grid, mask, index maps: tens of MB for a 1222 x 1222 canvas)
    block_bytes = float(os.environ.get('MIP_FAST_BLOCK_MB', '256')) * 2 ** 20

    # ── Load: the three NIfTI at once (inflating releases the GIL) ──
    from concurrent.futures import ThreadPoolExecutor
    img_nii = nib.load(os.path.join(path_nii, 'MRA_BRAIN.nii.gz'))
    pred_nii = nib.load(os.path.join(path_nii, 'Pred.nii.gz'))
    vessel_nii = nib.load(os.path.join(path_nii, 'Vessel.nii.gz'))
    with ThreadPoolExecutor(3) as ex:
        futs = [ex.submit(lambda n=n: np.array(n.dataobj)) for n in (img_nii, pred_nii, vessel_nii)]
        img, pred, vessel = [f.result() for f in futs]
    if not (img.ndim == 3 and pred.shape == img.shape and vessel.shape == img.shape):
        raise _FastMIPUnsupported('shapes %s %s %s' % (img.shape, pred.shape, vessel.shape))
    prof.mark('load')

    # ── To the GPU in the legacy (Z, X, Y) layout. Vessel: > 0 for the dilation, values for the vessel MIP ──
    I, J, K = img.shape
    ves_pos = torch.empty((K, I, J), dtype=torch.bool, device=dev)
    ves_u8 = torch.empty((K, I, J), dtype=torch.uint8, device=dev)
    ves_small = True
    for z0, z1, t in _fast_translated_slabs(vessel, vessel_nii, dev):
        if t.is_floating_point() and not bool(torch.isfinite(t).all()):
            raise _FastMIPUnsupported('non-finite vessel values')
        ves_pos[z0:z1] = t > 0
        if ves_small:
            ok = (t >= 0) & (t <= 255)
            if t.is_floating_point():
                ok &= t == torch.round(t)
            ves_small = bool(ok.all())
        if ves_small:
            ves_u8[z0:z1] = t.to(torch.uint8)
    if ves_small:
        ves_val = ves_u8
    else:                                            # labels that are not uint8: kept as the legacy rotates them
        del ves_u8
        ves_val = torch.empty((K, I, J), dtype=mip_dtype, device=dev)
        for z0, z1, t in _fast_translated_slabs(vessel, vessel_nii, dev):
            ves_val[z0:z1] = t.to(mip_dtype)
    vessel_di = _fast_box_dilate(ves_pos)
    del ves_pos
    prof.mark('vessel+dilation')

    # MRA * dilated vessel. Legacy multiplies in the NIfTI's dtype and then casts: the same numbers (x * 1, x * 0) but
    # for the sign of a zero, which nothing downstream sees. Its z range is np.sum(...) > 0, i.e. any value > 0 as
    # long as no value is negative (checked) -- tested in the NIfTI's dtype, as the legacy sums in it.
    vol = torch.empty((K, I, J), dtype=mip_dtype, device=dev)
    zpos = torch.zeros(K, dtype=torch.bool, device=dev)
    bad = torch.zeros((), dtype=torch.bool, device=dev)
    zero = torch.zeros((), dtype=mip_dtype, device=dev)
    for z0, z1, t in _fast_translated_slabs(img, img_nii, dev):
        d = vessel_di[z0:z1]
        if t.is_floating_point():
            bad |= ~torch.isfinite(t).all()
        elif t.dtype == torch.int64:                   # legacy's int64 np.sum over a slice must not wrap around
            bad |= (t > 2 ** 62 // (t.shape[1] * t.shape[2])).any()
        bad |= ((t < 0) & d).any()
        zpos[z0:z1] = ((t > 0) & d).flatten(1).any(1)
        vol[z0:z1] = torch.where(d, t.to(mip_dtype), zero)
    del vessel_di
    if bool(bad):
        raise _FastMIPUnsupported('negative, non-finite or huge MRA values')

    # Pred: legacy's translated_pred is .to(int16) of the NIfTI values; its z range takes pred > 0 of those values
    pred_i16 = torch.empty((K, I, J), dtype=torch.int16, device=dev)
    ppos = torch.zeros(K, dtype=torch.bool, device=dev)
    pmax = None
    for z0, z1, t in _fast_translated_slabs(pred, pred_nii, dev):
        if t.is_floating_point() and not bool(torch.isfinite(t).all()):
            raise _FastMIPUnsupported('non-finite Pred values')
        m = t.max()
        if t.min().item() < -32768 or m.item() > 32767:   # as Python numbers: a scalar compared with an int16
            raise _FastMIPUnsupported('Pred values beyond int16')   # tensor would be cast to int16 first
        ppos[z0:z1] = (t > 0).flatten(1).any(1)
        pmax = m if pmax is None else torch.maximum(pmax, m)
        pred_i16[z0:z1] = t.to(torch.int16)
    del img, pred, vessel
    prof.mark('upload')

    print('np.max(pred):', pmax.item())
    pred_num = int(np.round(pmax.item()))

    zs = torch.nonzero(zpos).flatten().cpu().numpy()
    if not len(zs):
        logger.warning("No vessel signal found — MIP skipped")
        return
    z_lo, z_hi = int(zs[0]), int(zs[-1])
    pz = torch.nonzero(ppos).flatten().cpu().numpy()
    if len(pz):
        z_lo = min(z_lo, int(pz[0]))
        z_hi = max(z_hi, int(pz[-1]) + 1)
    if z_hi <= z_lo:
        raise _FastMIPUnsupported('empty z range %d:%d' % (z_lo, z_hi))
    if max(z_hi - z_lo, I, J) + 1 > 2 ** 24:          # index maps exact in fp32 (both series, before any write)
        raise _FastMIPUnsupported('volume %s' % ((z_hi - z_lo, I, J),))
    vol, ves_val, pred_i16 = vol[z_lo:z_hi], ves_val[z_lo:z_hi], pred_i16[z_lo:z_hi]
    y_i, x_i = J, I                      # legacy: y_i, x_i, z_i = img.shape after _data_translate
    pred_src = pred_i16.to(torch.uint8) if pred_num < 256 else pred_i16
    del pred_i16

    if os.environ.get('MIP_FAST_VERIFY') == '1':
        _fast_verify_prep(path_nii, mip_dtype, vol, ves_val, pred_src, pred_num, z_lo, z_hi)

    reader = sitk.ImageSeriesReader()
    dcms_tofmra = reader.GetGDCMSeriesFileNames(path_dcms)
    dcm0 = pydicom.dcmread(dcms_tofmra[0])
    calculated_spacing = float(dcm0.PixelSpacing[0])
    print(f"MIP using isotropic slice_thickness (=XY PixelSpacing): {calculated_spacing:.4f} mm")
    print('img.shape:', (y_i, x_i, K), 'translated_pred:', tuple(pred_src.shape))
    prof.mark('prep')

    # ── Both sweeps first: nothing is written until both have succeeded (a failure here leaves the folders as they
    # were, and the legacy MIP starts from there). Then each series' files on a thread of its own. ──
    angle_list = np.arange(0, angle, angle_step)
    outs = {}
    for series in ['MIP_Pitch', 'MIP_Yaw']:
        axis = 1 if series == 'MIP_Pitch' else 0
        fs = _FastSeries(vol, ves_val, pred_src, pred_num, axis, mip_dtype, dev, block_bytes)
        outs[series] = _fast_sweep(fs, angle_list, y_i, x_i)
        del fs
        prof.mark(series + ' gpu')
    peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == 'cuda' else float('nan')
    del vol, ves_val, pred_src
    if dev.type == 'cuda':
        torch.cuda.empty_cache()             # the card back to the other models before the writes

    tail_t = {}

    def write(series):
        t0 = time.time()
        _fast_write_series(series, path_dcm, path_nii, path_png, dcms_tofmra, calculated_spacing, y_i, x_i,
                           *outs[series], pred_num)
        tail_t[series] = time.time() - t0

    try:                                     # from the first write on, no failure may lead to a legacy retry
        with ThreadPoolExecutor(2) as pool:  # leaving the block waits for both: none still writing on a raise
            for f in [pool.submit(write, s) for s in outs]:
                f.result()
        prof.mark('write')
        prof.report('  | per series: ' + '  '.join('%s %.2fs' % kv for kv in tail_t.items())
                    + '  | peak GPU %.2f GB' % peak)
        logger.info("[MIP] fast MIP (peak GPU %.2f GB)", peak)
        logger.info("MIP done: %.0fs total", time.time() - start)
    except Exception as e:
        raise _FastMIPWriteError('%s: %s' % (type(e).__name__, e)) from e


def _fast_verify_prep(path_nii, mip_dtype, vol, ves_val, pred_src, pred_num, z_lo, z_hi):
    """MIP_FAST_VERIFY=1 (tests): the fast preparation against _create_MIP_pred_impl's numpy steps, value for value."""
    img_nii = nib.load(os.path.join(path_nii, 'MRA_BRAIN.nii.gz'))
    pred_nii = nib.load(os.path.join(path_nii, 'Pred.nii.gz'))
    vessel_nii = nib.load(os.path.join(path_nii, 'Vessel.nii.gz'))
    img = _data_translate(np.array(img_nii.dataobj), img_nii)
    pred = _data_translate(np.array(pred_nii.dataobj), pred_nii)
    vessel = _data_translate(np.array(vessel_nii.dataobj), vessel_nii)
    _fast_check(pred_num == int(np.round(np.max(pred))), 'pred_num')
    vessel_di = _dilation3d(vessel > 0)
    vessel_img = (img * vessel_di).copy()
    vessel_z = np.sum(vessel_img, axis=(0, 1))
    zl = [y for y, z in enumerate(vessel_z) if z > 0]
    lo, hi = zl[0], zl[-1]
    pz = np.where(np.sum(pred > 0, axis=(0, 1)) > 0)[0]
    if len(pz):
        lo, hi = min(lo, int(pz[0])), max(hi, int(pz[-1]) + 1)
    _fast_check((lo, hi) == (z_lo, z_hi), 'z range %s vs %s' % ((lo, hi), (z_lo, z_hi)))
    ref = torch.from_numpy(np.swapaxes(vessel_img[:, :, lo:hi], 0, -1).copy()).to(dtype=mip_dtype)
    _fast_check(torch.equal(ref, vol.cpu()), 'vessel_img')
    ref = torch.from_numpy(np.swapaxes(vessel[:, :, lo:hi], 0, -1).copy()).to(dtype=mip_dtype)
    _fast_check(torch.equal(ref, ves_val.cpu().to(mip_dtype)), 'vessel')
    ref = torch.from_numpy(np.swapaxes(pred[:, :, lo:hi], 0, -1).copy()).to(torch.int16)
    ref = ref.to(torch.uint8) if pred_num < 256 else ref
    _fast_check(torch.equal(ref, pred_src.cpu()), 'pred')
    print('[MIP fast] verify prep: same as legacy (z %d:%d)' % (z_lo, z_hi), flush=True)


_FAST_SELFTEST = {}


def _fast_check(ok, what):
    """assert that python -O does not remove."""
    if not ok:
        raise RuntimeError('fast MIP check failed: %s' % what)


def _fast_selftest(device, dtype):
    """The fast sweep against rotate() + amax on a small volume, every angle of both axes, bit for bit, once per
    device / dtype: catches a torch / torchvision whose rotate no longer matches the grid rebuilt here."""
    key = (str(device), dtype)
    if key in _FAST_SELFTEST:
        return _FAST_SELFTEST[key]
    ok = False
    try:
        g = torch.Generator().manual_seed(0)
        Z, X, Y = 9, 23, 31
        vol = (torch.rand((Z, X, Y), generator=g, dtype=torch.float64) * 1000).to(dtype)
        vol[:, :4] = 0
        vol[:, :, -5:] = 0
        vol[3] = 0
        ves = (torch.rand((Z, X, Y), generator=g) > 0.6).to(torch.uint8) * 3
        ves[:, :, :2] = 0
        pred = torch.zeros((Z, X, Y), dtype=torch.uint8)
        pred[3:6, 8:12, 10:15] = 1
        pred[1, 15:17, 20:22] = 3                    # label 2 absent, as legacy may meet it
        vol, ves, pred = vol.to(device), ves.to(device), pred.to(device)
        mip = _CreateMIP()
        mip.device = device
        for axis in (0, 1):
            fs = _FastSeries(vol, ves, pred, 3, axis, dtype, device, block_bytes=4096)   # tiny blocks: many
            for ang in np.arange(0, 180, 3):
                a = -float(ang)
                R, VM, VF, VL, les, oh, ow = fs.angle(a)
                les = list(les)
                _fast_check(len(les) == 3, 'lesion count')
                lay = (lambda x: x) if axis == 0 else (lambda x: x.t())
                ref_img = mip.rotation_3d(vol, axis, a, expand=True, label=False).amax(-1)
                rv = mip.rotation_3d(ves.to(dtype), axis, a, expand=True, label=True)
                rp = mip.rotation_3d(pred, axis, a, expand=True, label=True)
                _fast_check(torch.equal(lay(R), ref_img), 'image axis %d angle %s' % (axis, ang))
                _fast_check(torch.equal(lay(VM.to(dtype)), rv.amax(-1)), 'vessel axis %d angle %s' % (axis, ang))
                D = rv.shape[-1]
                _fast_check(D == ow, "depth")
                for k in (1, 2, 5, D // 2, D - 3):
                    _fast_check(torch.equal(lay(VF) < k, rv[:, :, :k].amax(-1) > 0), 'front %d %s %d' % (axis, ang, k))
                    _fast_check(torch.equal(lay(VL) >= k, rv[:, :, k:].amax(-1) > 0), 'back %d %s %d' % (axis, ang, k))
                for L in (1, 2, 3):
                    one = (rp == L).view(torch.uint8)
                    z = torch.nonzero(one.sum(dim=(0, 1)) > 0).reshape(-1)
                    if les[L - 1] is None:
                        _fast_check(z.numel() == 0, 'lesion %d missing' % L)
                        continue
                    pres, first, last = les[L - 1]
                    _fast_check((first, last) == (int(z[0]), int(z[-1])), 'lesion %d depth' % L)
                    _fast_check(torch.equal(lay(pres).to(torch.uint8), one.amax(-1)), 'lesion %d presence' % L)
        m = torch.rand((12, 40, 37), generator=g) > 0.995
        ref = torch.from_numpy(_dilation3d(m.numpy()))
        _fast_check(torch.equal(_fast_box_dilate(m.to(device)).cpu(), ref), 'dilation')
        ok = True
    except Exception as e:                           # noqa: BLE001 -- any failure: the legacy MIP
        logger.warning('[MIP] fast MIP self-test failed on %s %s (%s): legacy MIP', device, dtype, e)
    _FAST_SELFTEST[key] = ok
    return ok


def create_MIP_pred(path_dcm, path_nii, path_png, gpu_num, create_label_mip=False):
    """Public entry: env-default MIP dtype first; on CUDA OOM fp16, then fp16 on a
    volume downsampled to 512 on its largest x,y side.

    For very large TOF volumes (e.g. 800x900x800 Siemens Verio 3D-TOF multi-slab
    from 2014-2015) the fp32 pathway can OOM on 3090 24 GB (single rotation
    tensor 4.7 GB, 4 tensors + grid_sample output > 23 GB). fp16 halves that.
    Verified same visual quality on typical volumes but slightly noisier at
    boundaries -- acceptable for MIP display.

    fp16 alone was not enough for the largest (583M voxels after reslice, 24 GB
    card), hence the downsampled last attempt; _create_MIP_pred_impl keeps its
    geometry right (one factor on all axes, the MIP DICOM's PixelSpacing scaled
    with it). Before 2026-10-01 the fp16 attempt was already downsampled, and
    wrongly (AIAA round-2 AI-7). When the last attempt fails too, the MIP fails
    and so does the case.
    """
    _env_dtype = torch.float32 if os.environ.get('MIP_FP32', '1') == '1' else torch.float64
    # The fast MIP first (same files, a fraction of the time and GPU memory; see _create_MIP_pred_fast). What it does
    # not reproduce exactly, a failed self-test, or MIP_IMPL=legacy: the legacy chain below, as before.
    if os.environ.get('MIP_IMPL', 'fast') != 'legacy' and not create_label_mip:
        _dev = torch.device('cuda:0' if os.environ.get("CUDA_VISIBLE_DEVICES") else f'cuda:{gpu_num}')
        if _fast_selftest(_dev, _env_dtype):
            try:
                return _create_MIP_pred_fast(path_dcm, path_nii, path_png, gpu_num, mip_dtype=_env_dtype)
            except _FastMIPUnsupported as e:
                logger.info('[MIP] fast MIP does not take this input (%s): legacy MIP', e)
            except _FastMIPWriteError:
                raise
            except Exception:    # out of memory or anything unexpected must not cost the case its MIP: legacy,
                logger.exception('[MIP] fast MIP failed: legacy MIP')   # which rewrites every output file
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    # attempts: (dtype, downsample_xy), from best quality to least memory
    attempts = [(_env_dtype, None), (torch.float16, None), (torch.float16, 512)]
    for i, (dtype, downsample) in enumerate(attempts):
        try:
            return _create_MIP_pred_impl(path_dcm, path_nii, path_png, gpu_num,
                                        create_label_mip=create_label_mip,
                                        mip_dtype=dtype,
                                        downsample_xy=downsample)
        except torch.cuda.OutOfMemoryError as e:
            is_last = i == len(attempts) - 1
            if is_last:
                logger.error('[MIP] not enough GPU memory even downsampled to %s in fp16; '
                             'giving up. %s', downsample, e)
                raise
            logger.warning('[MIP] OOM with dtype=%s downsample_xy=%s (attempt %d/%d), '
                           'retrying with next: %s', dtype, downsample,
                           i + 1, len(attempts), e)
            torch.cuda.empty_cache()
            import gc; gc.collect()
            torch.cuda.empty_cache()

