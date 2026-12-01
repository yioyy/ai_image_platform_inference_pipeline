#!/usr/bin/env python3
"""Aneurysm Postprocessing — Excel stats, platform_json, DICOM-SEG, deliver.

Input (from inference):
  - nnUNet/Pred.nii.gz, Prob.nii.gz
  - Vessel.nii.gz, Vessel_16.nii.gz
  - MIP_Pitch.nii.gz, MIP_Yaw.nii.gz
  - SynthSEG.nii.gz (from task_pipeline)
  - Dicom/MRA_BRAIN/, Dicom/MIP_Pitch/, Dicom/MIP_Yaw/

Output:
  - Pred_Aneurysm.nii.gz → output_dir
  - Aneurysm_Pred_list.xlsx (per-lesion stats with vessel location)
  - DICOM-SEG → Orthanc
  - platform_json → Laravel

Zero Chuan code dependencies.
"""

import argparse
import logging
import os
import pathlib
import shutil
import sys
import time
import uuid

import nibabel as nib
import numpy as np
import pandas as pd
from skimage.measure import regionprops_table

logger = logging.getLogger("aneurysm.postprocess")


def _completion(study_uid: str, model_name: str, result: str, inference_id: str,
                platform_run_id: str = "") -> dict:
    """The body of /inference-complete. platform_run_id is the platform's id for
    the send this run answers (RADAX-1032), sent back as received; it is added
    only when the request carried one, because the platform refuses a body with
    a field it does not know, and a completion without it is what it always was."""
    body = {"studyInstanceUid": study_uid, "modelName": model_name,
            "result": result, "inferenceId": inference_id}
    if platform_run_id:
        body["platform_run_id"] = platform_run_id
    return body


def _stamp_platform_run_id(json_path: str, platform_run_id: str) -> None:
    """Record the platform's id in a delivered prediction.json, top level, before
    the completion is sent. Nothing when the request carried none."""
    if not platform_run_id:
        return
    import json as _json
    with open(json_path, encoding="utf-8") as f:
        data = _json.load(f)
    data["platform_run_id"] = platform_run_id
    tmp = json_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        _json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, json_path)


def _notify_platform_failed(study_uid: str, model_name: str, reason: str,
                            platform_run_id: str = "") -> None:
    """Tell the platform this run failed, so the study stops reading "running".

    The completion POST is the only thing that moves an AiInferenceRecord off
    NOTIFIED; without one, a study we declined to deliver spins on the worklist
    until somebody notices (1.2.410...118338430 did, overnight).

    A fresh inferenceId, not the one from a bundle we are not delivering: the
    platform reads FAILED + an id as "this run is over, a rerun may start now",
    while FAILED without an id is held for a 24h grace.
    """
    url = os.environ.get("AI_APP_INFERENCE_COMPLETE")
    if not (url and study_uid):
        logger.error("[notify] cannot report failure (url=%s study_uid=%s): %s",
                     bool(url), bool(study_uid), reason)
        return
    try:
        import requests

        r = requests.post(
            url,
            json=_completion(study_uid, model_name, "failed", str(uuid.uuid4()), platform_run_id),
            timeout=30,
        )
        logger.info("[notify] %s failed-report -> %s (%d): %s",
                    model_name, url, r.status_code, reason)
    except Exception as exc:
        logger.error("[notify] %s failed-report could not be sent (%s): %s",
                     model_name, exc, reason)


def _study_uid_from_mra(path_dcm: str) -> str:
    """StudyInstanceUID off the MRA_BRAIN series, for reporting a failure.

    The bundle's prediction.json carries it, but the paths that fail do so
    before there is a bundle to read it from.
    """
    src = os.path.join(path_dcm, "MRA_BRAIN")
    try:
        import pydicom

        for name in sorted(os.listdir(src)):
            ds = pydicom.dcmread(os.path.join(src, name), stop_before_pixels=True)
            uid = str(getattr(ds, "StudyInstanceUID", "") or "")
            if uid:
                return uid
    except Exception as exc:
        logger.error("[postprocess] cannot read StudyInstanceUID from %s: %s", src, exc)
    return ""


def _notify_platform_complete(rdx_json_path: str, model_name: str, platform_run_id: str = ""):
    """POST inference completion to RAD backend (AI_APP_INFERENCE_COMPLETE).

    Returns True when the platform accepted it, False when it was not sent, rejected or failed, None when no
    callback URL is configured (nothing to confirm).

    Mirrors inline pipeline_*_tensorflow.py upload_inference_complete so the
    platform flips the case from "running" to "done". Best-effort: failure is
    logged but does not fail postprocess.
    """
    import json as _json
    url = os.environ.get("AI_APP_INFERENCE_COMPLETE")
    if not url:
        logger.warning("AI_APP_INFERENCE_COMPLETE not set — skip platform notify")
        return None
    study_uid = ""
    try:
        with open(rdx_json_path) as f:
            data = _json.load(f)
        study_uid = (data.get("input_study_instance_uid") or [""])[0]
        inference_id = str(data.get("inference_id") or "")
        if not (study_uid and inference_id):
            logger.warning("notify: missing study_uid or inference_id in %s", rdx_json_path)
            return False
        import requests
        # Backend schema InferenceSuccessRequest requires the literal `result: "success"`
        # field — without it the POST returns HTTP 400 and the case stays "running".
        r = requests.post(
            url,
            json=_completion(study_uid, model_name, "success", inference_id, platform_run_id),
            timeout=30,
        )
        if r.ok:
            logger.info("[notify] %s -> %s (%d)", model_name, url, r.status_code)
            return True
        else:
            # A rejected completion is not a completion. Logging it at INFO, as
            # this did, made a 400 read exactly like a 200 while the platform
            # record stayed NOTIFIED and the study span on the worklist.
            logger.error("[notify] %s -> %s (%d): %s",
                         model_name, url, r.status_code, r.text[:400])
            _notify_platform_failed(
                study_uid, model_name,
                "platform rejected the result: HTTP %d %s" % (r.status_code, r.text[:200]),
                platform_run_id)
    except Exception as exc:
        logger.error("[notify] %s failed: %s", model_name, exc)
        try:
            _notify_platform_failed(study_uid, model_name,
                                    "completion POST failed: %s" % exc, platform_run_id)
        except Exception:
            logger.error("[notify] %s could not report the failure either", model_name)
    return False

# Vessel 16-label → (location, sub_location) mapping, kept equal to util_aneurysm.py decode_location().
# ICA and MCA, sub-locations included (Pcom is ICA 'p'), carry the side the way CMB writes it:
# "left ICA", "right MCA" (2026-10-15). Which label is which side, measured on 40 cases by the
# label's centroid in RAS: 1 ICA, 2 MCA, 8 Pcom on the left; 3, 4, 9 on the right.

def _decode_vessel_location(val):
    if val == 1:        return 'left ICA', ''
    elif val == 3:      return 'right ICA', ''
    elif val == 2:      return 'left MCA', ''
    elif val == 4:      return 'right MCA', ''
    elif val in (5, 6): return 'ACA', '1'
    elif val == 7:      return 'ACA', ''
    elif val == 8:      return 'left ICA', 'p'
    elif val == 9:      return 'right ICA', 'p'
    elif val in (10, 11): return 'PCA', ''
    elif val in (12, 13): return 'BA', 's'
    elif val == 14:     return 'BA', ''
    elif val in (15, 16): return 'VA', ''
    else:               return '', ''


# Two junctions where the overlap vote names the wrong vessel: the vessel model paints the sac
# of a junction aneurysm with one of its vessels, and the label lists name it after the junction.
#  - an A1 call (5, 6) with the A2/Acom label (7) within 2 voxels is an Acom aneurysm -> ACA;
#  - a PCA call (10, 11) touching both PCAs and the BA trunk (14) sits on the basilar tip -> BA.
# Measured against the text locations (2026-11-06): 雙和 + 亞東 665 aneurysms 82.7% -> 85.9%,
# SHH validation 259 aneurysms 75.7% -> 79.9%.
def _junction_rule(val, mask, v16_arr):
    if val not in (5, 6, 10, 11):
        return val
    from scipy.ndimage import binary_dilation
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - 3, 0)
    hi = np.minimum(idx.max(0) + 4, mask.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    near = binary_dilation(mask[sl], structure=np.ones((3, 3, 3), bool), iterations=2)
    touch = set(np.unique(v16_arr[sl][near]).tolist())
    if val in (5, 6) and 7 in touch:
        return 7
    if val in (10, 11) and {10, 11, 14} <= touch:
        return 14
    return val


def aneurysm_postprocess(
    study_id: str,
    process_dir: str,
    output_dir: str,
    group_id: int = 56,
    input_json: str = "",
    platform_run_id: str = "",
) -> bool:
    try:
        t0 = time.time()
        logger.info("[postprocess] %s start", study_id)

        path_nnunet = os.path.join(process_dir, "nnUNet")
        path_nii = os.path.join(path_nnunet, "Image_nii")
        path_dcm = os.path.join(path_nnunet, "Dicom")
        path_excel = os.path.join(path_nnunet, "excel")
        path_json_out = os.path.join(path_nnunet, "JSON")

        for d in [path_excel, path_json_out, output_dir,
                  os.path.join(path_dcm, "Dicom-Seg")]:
            os.makedirs(d, exist_ok=True)

        # ── 1. Verify + load inference outputs ───────────────────────────
        pred_path = os.path.join(path_nnunet, "Pred.nii.gz")
        if not os.path.isfile(pred_path):
            logger.error("Missing Pred.nii.gz")
            return False

        # MIP is not optional downstream: the DICOM-SEG builder reads these
        # series and prediction.json declares them. They are absent only when
        # mip_utils hit "No vessel signal found — MIP skipped", i.e. the vessel
        # segmentation came back empty. That is a finding about the study --
        # usually the series classified as MRA_BRAIN is not a 3D TOF volume --
        # so it goes to a human as a failure, rather than being delivered
        # without its reformatted series or dying later inside SimpleITK.
        missing_mip = [name for name in ("MIP_Pitch", "MIP_Yaw")
                       if not os.path.isdir(os.path.join(path_dcm, name))]
        if missing_mip:
            reason = ("%s DICOM missing — the vessel segmentation produced no "
                      "signal, so MIP was skipped. Check whether the series "
                      "sent as MRA_BRAIN is a 3D TOF volume." % ", ".join(missing_mip))
            logger.error("[postprocess] %s: %s", study_id, reason)
            _notify_platform_failed(_study_uid_from_mra(path_dcm),
                                    "aneurysm_model", reason, platform_run_id)
            return False

        pred_nii = nib.load(pred_path)
        pred_arr = np.asanyarray(pred_nii.dataobj)

        # ── 2. Copy outputs to output_dir ────────────────────────────────
        for src, name in [
            (pred_path, "Pred_Aneurysm.nii.gz"),
            (os.path.join(path_nnunet, "Prob.nii.gz"), "Prob_Aneurysm.nii.gz"),
            (os.path.join(process_dir, "Vessel.nii.gz"), "Pred_Aneurysm_Vessel.nii.gz"),
            (os.path.join(process_dir, "Vessel_16.nii.gz"), "Pred_Aneurysm_Vessel16.nii.gz"),
        ]:
            if os.path.isfile(src):
                shutil.copy(src, os.path.join(output_dir, name))

        # The registration check wants the ASEG numbering: it asserts the five
        # landmark labels {2, 3, 41, 42, 16} are present, and nnUNet/SynthSEG.nii.gz
        # is the PARCELLATION output (98 labels, max 2035) whose 2000-series
        # cortical parcels replace whole-cortex 3 and 42 entirely. Delivering it
        # failed every comparison pair with LABELS_MISMATCH.
        #
        # ⚠️ Chosen by measurement, not by name: NEW_MRA_BRAIN_synthseg33_1mm and
        # MRA_BRAIN_synthseg33_native both say "synthseg33" and are the 98-label
        # parcellation. Only this one carries the landmarks (33 labels, max 60).
        synthseg_src = os.path.join(
            process_dir, "synthseg", "MRA_BRAIN_resample_synthseg33_1mm.nii.gz"
        )
        if not os.path.isfile(synthseg_src):
            # The old path, kept as a fallback so a case whose synthseg/ stage
            # did not run still delivers SOMETHING rather than nothing -- the
            # platform will refuse it at registration and say why, which beats
            # an absent file it can only report as not_delivered.
            logger.warning(
                "aseg SynthSeg missing (%s); falling back to the parcellation, "
                "which comparison registration will refuse with LABELS_MISMATCH",
                synthseg_src,
            )
            synthseg_src = os.path.join(path_nnunet, "SynthSEG.nii.gz")
        if os.path.isfile(synthseg_src):
            shutil.copy(synthseg_src, os.path.join(output_dir, "SynthSEG_Aneurysm.nii.gz"))
            # Also copy to Image_nii for dicomseg
            dest = os.path.join(path_nii, "NEW_MRA_BRAIN_synthseg33_1mm.nii.gz")
            if not os.path.isfile(dest):
                shutil.copy(synthseg_src, dest)

        # ── 3. Generate Excel (per-lesion stats) ─────────────────────────
        # Old pipeline does data_translate (flip_to_cnn) on pred and v16 before analysis
        from nifti_utils import flip_to_cnn
        pred_cnn = flip_to_cnn(pred_arr, pred_nii)
        v16_path = os.path.join(process_dir, "Vessel_16.nii.gz")
        v16_cnn = None
        if os.path.isfile(v16_path):
            v16_nii = nib.load(v16_path)
            v16_cnn = flip_to_cnn(np.asanyarray(v16_nii.dataobj), v16_nii)
        _generate_excel(pred_cnn, pred_nii, process_dir, path_nnunet, study_id, v16_cnn)

        # ── 4. RAD Platform JSON + DICOM-SEG via make_aneurysm_pred_json ──
        # Replaces ws2030 execute_dicomseg_platform_json (incompatible schema).
        # RAD wrappers write rdx_aneurysm_pred_json.json + rdx_vessel_dilated_json.json
        # under nnUNet/, and DICOM-SEG files under nnUNet/Dicom/Dicom-Seg/.
        n_lesions = len(np.unique(pred_arr)) - 1  # exclude background

        from code_ai.pipeline.dicomseg.build_aneurysm import main as make_aneurysm_pred_json
        from code_ai.pipeline.dicomseg.build_vessel_dilated import main as make_vessel_pred_json
        # NOTE: build_aneurysm.main 3rd arg is `model_id: str`, NOT group_id.
        # Earlier we passed group_id (int 56) which wrote model_id:56 into the rdx
        # JSON and broke backend validation. Use the default model_id UUID.
        make_aneurysm_pred_json(study_id, pathlib.Path(path_nnunet))
        make_vessel_pred_json(study_id, pathlib.Path(path_nnunet))
        logger.info("RAD platform JSON + DICOM-SEG done (%d lesions)", n_lesions)

        # ── 5. RAD upload to AI_INFERENCE_RESULT_PATH ──
        # Replaces ws2030 deliver_results (Laravel API).
        # Mirrors pipeline_aneurysm_tensorflow.py lines ~439-580 logic:
        # writes ai-inference-result/<study_uid>/{aneurysm_model,vessel_model}/<infer_id>/
        # RAD backend monitors this dir and handles Orthanc upload separately.
        import json as _json

        upload_dir = os.environ.get(
            "RADX_UPLOAD_DIR",
            os.environ.get("AI_INFERENCE_RESULT_PATH", os.path.join("/home", os.environ.get("WORKER_USER", "david"), "ai-inference-result")),
        )
        path_dicomseg_n = os.path.join(path_dcm, "Dicom-Seg")
        aneurysm_json_file = os.path.join(path_nnunet, "rdx_aneurysm_pred_json.json")
        vessel_json_file = os.path.join(path_nnunet, "rdx_vessel_dilated_json.json")

        if not os.path.isfile(aneurysm_json_file):
            logger.error("RAD JSON not found: %s", aneurysm_json_file)
            return False

        with open(aneurysm_json_file, "r", encoding="utf-8") as f:
            aneurysm_data = _json.load(f)

        study_instance_uid = (aneurysm_data.get("input_study_instance_uid") or [""])[0]
        aneurysm_inference_id = str(aneurysm_data.get("inference_id") or "unknown")

        study_dir = os.path.join(upload_dir, study_instance_uid)
        aneurysm_model_root = os.path.join(study_dir, "aneurysm_model")
        aneurysm_infer_dir = os.path.join(aneurysm_model_root, aneurysm_inference_id)
        os.makedirs(aneurysm_infer_dir, exist_ok=True)
        shutil.copy(aneurysm_json_file, os.path.join(aneurysm_infer_dir, "prediction.json"))
        _stamp_platform_run_id(os.path.join(aneurysm_infer_dir, "prediction.json"), platform_run_id)

        # MRA_BRAIN DICOM-SEG
        for det in aneurysm_data.get("detections", []) or []:
            label = str(det.get("label") or "")
            seg_series_uid = str(det.get("series_instance_uid") or "")
            if not label or not seg_series_uid:
                continue
            src = os.path.join(path_dicomseg_n, f"MRA_BRAIN_{label}.dcm")
            if os.path.exists(src):
                shutil.copy(src, os.path.join(aneurysm_infer_dir, f"{seg_series_uid}_{label}.dcm"))

        # MIP Pitch/Yaw — series DICOM folder + DICOM-SEG flat
        for series_item in aneurysm_data.get("reformatted_series", []) or []:
            series_folder_uid = str(series_item.get("series_instance_uid") or "")
            if not series_folder_uid:
                continue
            sd = str(series_item.get("series_description") or "").lower()
            if sd == "mip_pitch":
                src_prefix = "MIP_Pitch"
            elif sd == "mip_yaw":
                src_prefix = "MIP_Yaw"
            else:
                continue
            series_dir = os.path.join(aneurysm_infer_dir, series_folder_uid)
            os.makedirs(series_dir, exist_ok=True)
            src_dicom_dir = os.path.join(path_nnunet, "Dicom", src_prefix)
            if os.path.isdir(src_dicom_dir):
                for fn in sorted(os.listdir(src_dicom_dir)):
                    src_fp = os.path.join(src_dicom_dir, fn)
                    if os.path.isfile(src_fp):
                        shutil.copy(src_fp, os.path.join(series_dir, fn))
            for det in series_item.get("detections", []) or []:
                label = str(det.get("label") or "")
                seg_series_uid = str(det.get("series_instance_uid") or "")
                if not label or not seg_series_uid:
                    continue
                src = os.path.join(path_dicomseg_n, f"{src_prefix}_{label}.dcm")
                if os.path.exists(src):
                    shutil.copy(src, os.path.join(aneurysm_infer_dir, f"{seg_series_uid}_{label}.dcm"))

        # Vessel model — Vessel JSON + single DICOM-SEG (MRA_BRAIN_Vessel_A1.dcm)
        vessel_inference_id = vessel_infer_dir = None
        if os.path.isfile(vessel_json_file):
            with open(vessel_json_file, "r", encoding="utf-8") as f:
                vessel_data = _json.load(f)
            vessel_inference_id = str(vessel_data.get("inference_id") or "unknown")
            vessel_model_root = os.path.join(study_dir, "vessel_model")
            vessel_infer_dir = os.path.join(vessel_model_root, vessel_inference_id)
            os.makedirs(vessel_infer_dir, exist_ok=True)
            shutil.copy(vessel_json_file, os.path.join(vessel_infer_dir, "prediction.json"))
            _stamp_platform_run_id(os.path.join(vessel_infer_dir, "prediction.json"), platform_run_id)
            vessel_src = os.path.join(path_dicomseg_n, "MRA_BRAIN_Vessel_A1.dcm")
            try:
                _vessel_det = (vessel_data.get("detections") or [{}])[0]
                vessel_seg_uid = str(_vessel_det.get("series_instance_uid") or "")
                vessel_label = str(_vessel_det.get("label") or "")
            except Exception:
                vessel_seg_uid = ""
                vessel_label = ""
            if os.path.exists(vessel_src) and vessel_seg_uid and vessel_label:
                # '<uid>_<label>.dcm' — seg-naming.md rule 1. The underscore is
                # not decoration: since RADAX-615 the platform pairs SEGs with
                # startsWith(uid + "_"), so a bare '<uid>.dcm' is skipped, and
                # skipped silently — the finding imports with no mask behind it.
                shutil.copy(
                    vessel_src,
                    os.path.join(vessel_infer_dir, f"{vessel_seg_uid}_{vessel_label}.dcm"),
                )
            elif os.path.exists(vessel_src):
                logger.error(
                    "vessel SEG not delivered: series_instance_uid=%r label=%r — "
                    "both are required to name the file, and a missing name means "
                    "the platform shows a finding with no mask",
                    vessel_seg_uid, vessel_label,
                )

            # The study's vessel mask and its 16 territories as NIfTI, beside the vessel prediction.json
            # (2026-12-01). Neither name is Pred_* or SynthSEG_*, the only NIfTI names the platform collects,
            # so it leaves them alone (a second Pred_* in one folder would fail the whole import).
            for _src, _name in ((os.path.join(process_dir, "Vessel.nii.gz"), "Vessel.nii.gz"),
                                (os.path.join(process_dir, "Vessel_16.nii.gz"), "Vessel16.nii.gz")):
                if os.path.isfile(_src):
                    shutil.copy(_src, os.path.join(vessel_infer_dir, _name))
                else:
                    logger.error("vessel NIfTI missing for delivery: %s", _src)

            # The previous vessel run was imported when its callback returned
            # (the platform imports synchronously and runs are serialized), so
            # older folders here are nobody's input any more. aneurysm_model is
            # NOT pruned here: the comparison backfill may still read an older
            # aneurysm run, and only the nightly janitor can ask the DB.
            from rerun_cleanup import prune_previous_results

            prune_previous_results(vessel_model_root, vessel_inference_id, logger)

        # Copy RAD JSONs to output_dir (rename_nifti — for legacy consumers)
        shutil.copy(
            aneurysm_json_file,
            os.path.join(output_dir, "Pred_Aneurysm_rdx_aneurysm_pred_json.json"),
        )
        if os.path.isfile(vessel_json_file):
            shutil.copy(
                vessel_json_file,
                os.path.join(output_dir, "Pred_Vessel_dilated_rdx_vessel_dilated_pred_json.json"),
            )
        # ── 5b. Native + anatomy NIfTI, beside prediction.json ───────────
        # The platform ingests these at callback time into
        # AiPredictionNiftiArtifact / AiPredictionAnatomyArtifact; without them
        # every prediction imports with both recorded `not_delivered`, and the
        # comparison pair for that exam can never be built. Step 2 already put
        # them in output_dir, which the platform does not read.
        #
        # ⚠️ ONE anatomy file only: selectAnatomyNifti stores NOTHING when a
        # model resolves to several candidates, and this process dir holds
        # SynthSEG_stage1_5class.nii.gz and friends. Name the two files; never
        # glob.
        for _src, _name in [
            (os.path.join(output_dir, "Pred_Aneurysm.nii.gz"), "Pred_Aneurysm.nii.gz"),
            (os.path.join(output_dir, "SynthSEG_Aneurysm.nii.gz"), "SynthSEG_Aneurysm.nii.gz"),
        ]:
            if os.path.isfile(_src):
                shutil.copy(_src, os.path.join(aneurysm_infer_dir, _name))
            else:
                # Loud, but not fatal: the DICOM SEG delivery above is what the
                # radiologist sees, and it has already succeeded by this point.
                logger.error(
                    "native/anatomy NIfTI missing for delivery: %s — the platform "
                    "will record it not_delivered and no comparison pair can form",
                    _src,
                )

        logger.info("RAD upload done -> %s", aneurysm_infer_dir)

        # ── 6. Notify RAD backend (inference complete) ───────────────────
        # Inline pipeline_aneurysm_tensorflow.py calls upload_inference_complete
        # after rdx upload — container path must mirror it so the platform
        # flips the case from "running" to "done". Backend schema accepts
        # both aneurysm_model and vessel_model.
        notified = [_notify_platform_complete(aneurysm_json_file, "aneurysm_model", platform_run_id)]
        if os.path.isfile(vessel_json_file):
            # the same id as aneurysm's: one request, two results (RADAX-1152)
            notified.append(_notify_platform_complete(vessel_json_file, "vessel_model", platform_run_id))

        # ── 7. Followup — CP9 ────────────────────────────────────────────
        if input_json:
            logger.info("Followup skipped — CP9")

        # ── 8. The delivered files in the case folder, then the folder down to what is worth keeping ──
        # (2026-12-01) The result folder is keyed by Study Instance UID and inference id: from a case it is hard
        # to find, so the case folder keeps the same files. Both after the callbacks: neither may delay what the
        # platform gets. Neither is fatal, the delivery is done; without the copy, or after a callback that
        # failed, the case folder is left whole.
        delivered = [("aneurysm_model", aneurysm_inference_id, aneurysm_infer_dir)]
        if vessel_infer_dir:
            delivered.append(("vessel_model", vessel_inference_id, vessel_infer_dir))
        try:
            copied = _keep_delivered_copy(path_nnunet, study_instance_uid, delivered, upload_dir, platform_run_id)
        except Exception as exc:  # noqa: BLE001
            copied = False
            logger.error("[result copy] %s: %s (case folder left as it is)", process_dir, exc, exc_info=True)
        if False in notified:
            logger.warning("[cleanup] a platform callback failed: case folder left as it is")
        elif copied and os.environ.get("ANEURYSM_PROCESS_CLEANUP", "1") == "1":
            try:
                _cleanup_process_dir(process_dir, keep_also=(output_dir,))
            except Exception as exc:  # noqa: BLE001  (delivered already: a cleanup failure must not fail the case)
                logger.error("[cleanup] %s: %s", process_dir, exc, exc_info=True)

        logger.info("[postprocess] %s done (%.0fs)", study_id, time.time() - t0)
        return True

    except Exception as exc:
        logger.error("[postprocess] %s failed: %s", study_id, exc, exc_info=True)
        return False


# ── Case folder after a delivered run (2026-12-01) ─────────────────────────
# Kept: every model's output NIfTI (brain mask, gate vessel, vessel and Vessel16, aneurysm probability and
# prediction, SynthSeg, MIP predictions), the input NIfTI and DICOM, DICOM-SEG, prediction.json, the LoRA judge's
# pictures and record, the copy of what was delivered (nnUNet/result), and the few files a postprocess-only rerun
# reads (Image_nii/Pred and /Vessel for the two SEG builders, Image_reslice/MIP_*_pred, excel). Everything else goes: the nnU-Net stage inputs (Image,
# Image_bn, Ones, Ones_native, Normalized_Image), the raw stage outputs (Brain, Vessel, DeepAneurysm_00001),
# resampled and duplicate copies, and the MIP image volumes.
_KEEP_FILES = frozenset((
    "MRA_BRAIN.nii.gz", "Vessel.nii.gz", "Vessel_16.nii.gz",
    "synthseg/MRA_BRAIN_synthseg33_native.nii.gz", "synthseg/MRA_BRAIN_resample_synthseg33_1mm.nii.gz",
    "synthseg/MRA_BRAIN_resample_synthseg.nii.gz",
    "nnUNet/Pred.nii.gz", "nnUNet/Prob.nii.gz", "nnUNet/brain_mask.nii.gz", "nnUNet/Vessel.nii.gz",
    "nnUNet/Vessel_16.nii.gz", "nnUNet/SynthSEG.nii.gz", "nnUNet/MIP_Pitch_pred.nii.gz", "nnUNet/MIP_Yaw_pred.nii.gz",
    "nnUNet/rdx_aneurysm_pred_json.json", "nnUNet/rdx_vessel_dilated_json.json", "nnUNet/aneurysm_gate.json",
    "nnUNet/lora_cand.nii.gz", "nnUNet/Image_nii/Pred.nii.gz", "nnUNet/Image_nii/Vessel.nii.gz",
    "nnUNet/Image_reslice/MIP_Pitch_pred.nii.gz", "nnUNet/Image_reslice/MIP_Yaw_pred.nii.gz",
))
_KEEP_DIRS = ("nnUNet/Dicom", "nnUNet/LoRA", "nnUNet/excel", "nnUNet/result")   # kept whole


def _keep_delivered_copy(path_nnunet, study_instance_uid, delivered, upload_dir, platform_run_id):
    """Copy what this run delivered to nnUNet/result/<study uid>/<model>/<inference id>/ and record in
    nnUNet/result/result.json where it went. Raises on any failure (the caller then leaves the case folder whole)."""
    import json as _json
    import re as _re
    safe = _re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    for v in [study_instance_uid] + [i for _, i, _ in delivered]:
        if not safe.match(str(v)):
            raise ValueError("not a single safe path component: %r" % (v,))
    root = os.path.join(path_nnunet, "result")
    if os.path.islink(root):
        raise ValueError("%s is a link" % root)
    os.makedirs(root, exist_ok=True)
    root_real = os.path.realpath(root)
    if not root_real.startswith(os.path.realpath(path_nnunet) + os.sep):
        raise ValueError("%s is not inside %s" % (root_real, path_nnunet))
    rec = dict(study_instance_uid=study_instance_uid, upload_dir=upload_dir, platform_run_id=platform_run_id or "",
               time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), delivered=[])
    for model, inference_id, src in delivered:
        dst = os.path.join(root, study_instance_uid, model, inference_id)
        dst_real, src_real = os.path.realpath(dst), os.path.realpath(src)
        if not dst_real.startswith(root_real + os.sep) or dst_real == src_real \
                or dst_real.startswith(src_real + os.sep) or src_real.startswith(dst_real + os.sep):
            raise ValueError("copy destination %s would leave %s or alias %s" % (dst_real, root_real, src_real))
        if os.path.lexists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst, symlinks=True)
        rec["delivered"].append(dict(model=model, inference_id=inference_id, result_path=src,
                                     copy=os.path.relpath(dst, path_nnunet), files=sorted(os.listdir(dst))))
    tmp = os.path.join(root, "result.json.tmp")
    with open(tmp, "w", encoding="utf-8") as fo:
        _json.dump(rec, fo, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(root, "result.json"))
    return True


def _cleanup_process_dir(process_dir, keep_also=()):
    """Delete from a delivered case folder everything not listed in _KEEP_FILES / _KEEP_DIRS. Only inside the
    folder itself: symbolic links are removed as links, never followed, and every deletion goes through the
    descriptor of the folder it is in. A folder in keep_also (the run's output_dir) is kept whole when it is inside
    the case folder; when it is the case folder itself nothing is deleted."""
    root = os.path.realpath(process_dir)
    if root.count(os.sep) < 3 or not os.path.isfile(os.path.join(root, "nnUNet", "Pred.nii.gz")) \
            or not os.path.isfile(os.path.join(root, "nnUNet", "result", "result.json")):
        logger.warning("[cleanup] %s does not look like a delivered aneurysm case folder; left as it is", process_dir)
        return

    keep_dirs = list(_KEEP_DIRS)
    for extra in keep_also:
        if not extra:
            continue
        er = os.path.realpath(extra)
        if er == root:
            logger.warning("[cleanup] %s is also the output folder; left as it is", process_dir)
            return
        if er.startswith(root + os.sep):
            keep_dirs.append(os.path.relpath(er, root).replace(os.sep, "/"))

    def kept(rel):
        return rel in _KEEP_FILES or any(rel == d or rel.startswith(d + "/") for d in keep_dirs)

    def holds_kept(rel):      # a folder on the way to something kept
        return any(k.startswith(rel + "/") for k in _KEEP_FILES) or any(d.startswith(rel + "/") for d in keep_dirs)

    import stat as _stat
    # Through directory descriptors, never by path: a folder swapped for a link during the walk cannot send a
    # deletion outside the case folder (fwalk does not descend into links; unlink/rmdir act on the opened folder).
    n, size = 0, 0
    for cur, dirs, files, dfd in os.fwalk(root, topdown=False, follow_symlinks=False):
        rel_cur = os.path.relpath(cur, root).replace(os.sep, "/")
        rel_cur = "" if rel_cur == "." else rel_cur + "/"
        for name in files + dirs:
            rel = rel_cur + name
            try:
                st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if _stat.S_ISDIR(st.st_mode):         # a real folder, already emptied bottom-up
                if not kept(rel) and not holds_kept(rel):
                    try:
                        os.rmdir(name, dir_fd=dfd)
                    except OSError:
                        pass                         # not empty: something in it is kept, or new
                continue
            if kept(rel):
                continue
            size += st.st_size
            os.unlink(name, dir_fd=dfd)          # a file or a link (removed as a link)
            n += 1
    logger.info("[cleanup] %s: removed %d files (%.0f MB) not worth keeping", process_dir, n, size / 1e6)


def _generate_excel(pred_arr, pred_nii, process_dir, path_nnunet, study_id, v16_arr=None):
    """Generate Aneurysm_Pred_list.xlsx with per-lesion stats + vessel location.

    IMPORTANT: Use original label values from Pred.nii.gz directly — do NOT redo
    connected component labeling. Pred.nii.gz is already CC-labeled by gpu_aneurysm.py
    filter_aneurysm() with sequential labels (1, 2, 3...). Re-doing CC labeling after
    flip_to_cnn changes spatial order and causes label mismatch with DICOM-SEG.
    (Bug AP-040: lesion number vs mask mismatch)
    """
    # Use original labels from Pred.nii.gz (already CC-labeled by inference)
    unique_labels = np.unique(pred_arr)
    unique_labels = unique_labels[unique_labels > 0]
    n_lesions = len(unique_labels)

    # Load Prob for confidence scores
    prob_path = os.path.join(path_nnunet, "Prob.nii.gz")
    if os.path.isfile(prob_path):
        from nifti_utils import flip_to_cnn as _flip
        prob_nii = nib.load(prob_path)
        prob_arr = _flip(np.asanyarray(prob_nii.dataobj), prob_nii)
    else:
        prob_arr = None

    # v16_arr passed from caller (already in CNN space)

    # Spacing for diameter calculation (aneurysm size = max diameter in mm, not volume)
    spacing = pred_nii.header.get_zooms()[:3]

    row = {
        "PatientID": study_id.split("_")[0] if "_" in study_id else study_id,
        "StudyDate": study_id.split("_")[1] if len(study_id.split("_")) > 1 else "",
        "AccessionNumber": study_id.split("_")[3] if len(study_id.split("_")) > 3 else "",
        "Aneurysm_Number": n_lesions,
    }

    if n_lesions > 0:
        import cv2
        from collections import Counter
        from scipy.ndimage import binary_dilation

        for lbl in unique_labels:
            idx = int(lbl)  # label value = lesion index (1, 2, 3...)
            mask = pred_arr == lbl

            # Prob stats for this lesion
            if prob_arr is not None:
                prob_vals = prob_arr[mask]
                prob_max = round(float(np.max(prob_vals)), 2)
                prob_mean = round(float(np.mean(prob_vals)), 2)
            else:
                prob_max = 1.0
                prob_mean = 1.0

            # Aneurysm size: per-slice minEnclosingCircle, take max, then -0.5
            # (exact copy of old pipeline calculate_aneurysm_long_axis_make_pred)
            cluster_matrix = np.zeros(pred_arr.shape, dtype=np.uint8)
            cluster_matrix[mask] = 254
            z_slices = np.where(np.sum(cluster_matrix, axis=(0, 1)) > 0)[0]
            max_diameter_mm = 0.0
            for zs in z_slices:
                slice_img = cluster_matrix[:, :, zs].copy()
                ret, thresh = cv2.threshold(slice_img, 127, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, 1, 2)
                if contours:
                    (_, _), radius = cv2.minEnclosingCircle(contours[0])
                    d_mm = 2 * radius * spacing[0]
                    if d_mm > max_diameter_mm:
                        max_diameter_mm = d_mm
            size_mm = round(max_diameter_mm, 1) - 0.5

            # Vessel location from 16-label map (old pipeline: overlap → Counter → decode_location)
            location = ""
            sub_location = ""
            if v16_arr is not None:
                overlap = mask * v16_arr
                non_zero = overlap[overlap != 0]
                if len(non_zero) > 0:
                    counter = Counter(non_zero.astype(int).tolist())
                    most_common_val = counter.most_common(1)[0][0]
                    location, sub_location = _decode_vessel_location(
                        _junction_rule(most_common_val, mask, v16_arr))
                else:
                    # Dilation fallback (old pipeline: dilate until hitting vessel)
                    dilated = mask.copy()
                    for _ in range(50):  # max 50 iterations
                        dilated = binary_dilation(dilated)
                        overlap = dilated * v16_arr
                        non_zero = overlap[overlap != 0]
                        if len(non_zero) > 0:
                            counter = Counter(non_zero.astype(int).tolist())
                            most_common_val = counter.most_common(1)[0][0]
                            location, sub_location = _decode_vessel_location(
                                _junction_rule(most_common_val, mask, v16_arr))
                            break

            row[f"{idx}_size"] = size_mm
            row[f"{idx}_Prob_max"] = prob_max
            row[f"{idx}_Prob_mean"] = prob_mean
            row[f"{idx}_Confirm"] = ""
            row[f"{idx}_type"] = "saccular"
            row[f"{idx}_Location"] = location
            row[f"{idx}_SubLocation"] = sub_location
            row[f"{idx}_Location4labels"] = ""
            row[f"{idx}_Location6labels"] = ""
            row[f"{idx}_Comment"] = ""

    excel_path = os.path.join(path_nnunet, "excel", "Aneurysm_Pred_list.xlsx")
    os.makedirs(os.path.dirname(excel_path), exist_ok=True)
    pd.DataFrame([row]).to_excel(excel_path, index=False)
    logger.info("Excel: %s (%d aneurysms)", excel_path, n_lesions)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--study_id", required=True)
    p.add_argument("--process_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--group_id", type=int, default=56)
    p.add_argument("--input_json", default="")
    p.add_argument("--code_dir", default="")
    p.add_argument("--json_dir", default="")
    a = p.parse_args()
    sys.exit(0 if aneurysm_postprocess(a.study_id, a.process_dir, a.output_dir, a.group_id, a.input_json) else 1)
