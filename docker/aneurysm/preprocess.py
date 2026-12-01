#!/usr/bin/env python3
"""Aneurysm Preprocessing — minimal directory setup.

Layer 1 of 3 in the Aneurysm three-layer pipeline (CP5b).
CPU only — Aneurysm has no BET preprocessing (brain detection is Stage A of inference).

Input:  MRA_BRAIN NIfTI + DICOM directory
Output: process_dir with MRA_BRAIN.nii.gz + nnUNet directory structure
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys

logger = logging.getLogger("aneurysm.preprocess")


# Smallest through-plane coverage a TOF MRA may have and still be worth
# running. See the module docstring of the patch that introduced this for the
# measurement; briefly, legitimate volumes here start at 76.3 mm and the two
# truncated ones are 33.6 and 24.0, so 60 has 26 mm of margin on one side and
# 16 on the other. Env override for a site whose protocol is genuinely shorter.
MIN_TOF_SI_COVERAGE_MM = float(os.environ.get("ANEURYSM_MIN_TOF_COVERAGE_MM", "60"))


def _si_coverage_mm(path: str) -> float:
    """Extent of the volume along the patient's superior-inferior axis, in mm.

    Read off the affine rather than assuming axis 2 is the slice direction: a
    coronal or oblique acquisition would make the named axis mean nothing, and
    this number decides whether a study runs.
    """
    import nibabel as nib
    import numpy as np

    nii = nib.load(path)
    axis = int(np.argmax(np.abs(nii.affine[:3, :3][2, :])))
    return float(nii.shape[axis]) * float(nii.header.get_zooms()[axis])


def _study_uid_from_dicom_dir(dicom_dir: str) -> str:
    """StudyInstanceUID from any DICOM in a series directory.

    postprocess has _study_uid_from_mra, but that one takes the parent and
    looks for an MRA_BRAIN child; here the series directory itself is what the
    caller was given, and a failure this early must not depend on a naming
    convention holding.
    """
    try:
        import pydicom

        for name in sorted(os.listdir(dicom_dir)):
            ds = pydicom.dcmread(os.path.join(dicom_dir, name),
                                 stop_before_pixels=True)
            uid = str(getattr(ds, "StudyInstanceUID", "") or "")
            if uid:
                return uid
    except Exception as exc:
        logger.error("[preprocess] cannot read StudyInstanceUID from %s: %s",
                     dicom_dir, exc)
    return ""


def _place_mra_ras(mra_path: str, dests) -> str:
    """Put the MRA at every path in dests in RAS voxel order; return its original axis codes.

    The models were trained on RAS-ordered volumes and the pipeline after preprocess was developed and validated on
    RAS input (david 2026-12: 454 of 455 MRA). A RAS input is copied byte for byte, as before. Any other order (LPS,
    LSP, RIA ...) is reoriented exactly -- axis order and flips only, no resampling, the same world geometry, so the
    DICOM-SEG and MIP mapping is unchanged -- and the stored values stay as they were (a scaled input keeps its
    scaled values as float64: exactly what reading the RAS equivalent gives; float32 could move a value across an
    int16 rounding boundary). Fed as it was, a non-RAS volume reached the models mirrored or permuted.
    """
    import nibabel as nib
    import numpy as np

    img = nib.load(mra_path)
    codes = "".join(nib.aff2axcodes(img.affine))
    if codes == "RAS":
        for d in dests:
            shutil.copy(mra_path, d)
        return codes
    can = nib.as_closest_canonical(img)
    # nibabel moves scl_slope / scl_inter into the data proxy on load (the header then reads None): ask the proxy.
    slope = float(getattr(img.dataobj, "slope", 1.0))
    inter = float(getattr(img.dataobj, "inter", 0.0))
    scaled = not (slope == 1.0 and inter == 0.0)
    if scaled:
        hdr = can.header.copy()
        hdr.set_data_dtype(np.float64)
        hdr.set_slope_inter(1, 0)
        out = nib.Nifti1Image(can.get_fdata(dtype=np.float64), can.affine, hdr)
    else:
        out = nib.Nifti1Image(np.asanyarray(can.dataobj), can.affine, can.header)
    nib.save(out, dests[0])
    for d in dests[1:]:
        shutil.copy(dests[0], d)
    logger.warning("[preprocess] MRA_BRAIN is %s, not RAS: reoriented to RAS for the models "
                   "(axis order and flips only, no resampling)", codes)
    return codes


def aneurysm_preprocess(
    study_id: str,
    mra_path: str,
    dicom_dir: str,
    process_dir: str,
    platform_run_id: str = "",
) -> bool:
    try:
        logger.info("[preprocess] %s start", study_id)

        if not os.path.isfile(mra_path):
            logger.error("[preprocess] Missing MRA_BRAIN: %s", mra_path)
            return False

        # A volume that does not reach the circle of Willis cannot answer the
        # question being asked of it. Refusing is the whole point: a prediction
        # computed from the top of the head is reported against a study whose
        # base was never imaged, and nothing downstream says so.
        try:
            coverage = _si_coverage_mm(mra_path)
        except Exception as exc:
            logger.error("[preprocess] cannot measure MRA_BRAIN coverage (%s): %s",
                         mra_path, exc)
            coverage = None
        if coverage is not None and coverage < MIN_TOF_SI_COVERAGE_MM:
            reason = (
                "MRA_BRAIN covers only %.1f mm head-to-foot, below the %.0f mm "
                "minimum: the circle of Willis is unlikely to be inside the "
                "volume. Usually a truncated series -- check whether the study "
                "also holds a longer Ax TOF MRA under a higher series number."
                % (coverage, MIN_TOF_SI_COVERAGE_MM))
            logger.error("[preprocess] %s: %s", study_id, reason)
            from postprocess import _notify_platform_failed

            # the id only when there is one: an installed kit replaces this file
            # and postprocess.py separately, and an old one's notifier takes three
            _notify_platform_failed(
                _study_uid_from_dicom_dir(dicom_dir), "aneurysm_model", reason,
                **({"platform_run_id": platform_run_id} if platform_run_id else {}))
            return False

        # A rerun must not inherit the previous run's outputs: every later
        # stage reads them by name and cannot tell whose they are.
        from rerun_cleanup import reset_process_dir

        reset_process_dir(process_dir, study_id, logger)

        # --- Create directory structure ---
        path_nnunet = os.path.join(process_dir, "nnUNet")
        path_nii = os.path.join(path_nnunet, "Image_nii")
        path_dcm = os.path.join(path_nnunet, "Dicom")
        path_reslice = os.path.join(path_nnunet, "Image_reslice")
        path_excel = os.path.join(path_nnunet, "excel")
        path_json_out = os.path.join(path_nnunet, "JSON")

        for d in [process_dir, path_nnunet, path_nii, path_dcm,
                  path_reslice, path_excel, path_json_out]:
            os.makedirs(d, exist_ok=True)
            os.chmod(d, 0o775)  # group-writable — worker (gid=1001) needs access

        # --- Copy MRA_BRAIN, in RAS voxel order (see _place_mra_ras) ---
        _place_mra_ras(mra_path, [os.path.join(process_dir, "MRA_BRAIN.nii.gz"),
                                  os.path.join(path_nnunet, "MRA_BRAIN.nii.gz"),
                                  os.path.join(path_nii, "MRA_BRAIN.nii.gz")])

        # --- Copy DICOM（永遠重新複製 — retrigger 時 rename_dicom 可能已更新）---
        path_dcm_mra = os.path.join(path_dcm, "MRA_BRAIN")
        if os.path.isdir(dicom_dir):
            if os.path.isdir(path_dcm_mra):
                shutil.rmtree(path_dcm_mra)
            shutil.copytree(dicom_dir, path_dcm_mra)

        logger.info("[preprocess] %s done", study_id)
        return True

    except Exception as exc:
        logger.error("[preprocess] %s failed: %s", study_id, exc, exc_info=True)
        return False


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    )
    parser = argparse.ArgumentParser(description="Aneurysm Preprocessing (Layer 1/3)")
    parser.add_argument("--study_id", required=True)
    parser.add_argument("--mra_path", required=True)
    parser.add_argument("--dicom_dir", required=True)
    parser.add_argument("--process_dir", required=True)
    args = parser.parse_args()

    ok = aneurysm_preprocess(
        study_id=args.study_id, mra_path=args.mra_path,
        dicom_dir=args.dicom_dir, process_dir=args.process_dir,
    )
    sys.exit(0 if ok else 1)
