"""ANEURYSM_PIPELINE=r3b stages (see gate_r3b.py for the rules). Called from inference.py, which passes itself as `inf`
(predict_3d, filter_aneurysm, flip helpers, SynthSeg / C.5 helpers).

  prepare  brain mask + SynthSeg -> the two lines (brain-range bottom, aneurysm lower line)
  stage_b  replaces Stage B: the gate vessel (third vessel model, new brain range) is THE vessel of the study; it is
           written where Stage B writes its mask, so Stage B2 (Vessel16), Stage C's gate, Stage D and the postprocess
           (vessel SEG, locations) all use it unchanged
  stage_c  aneurysm model on the gate vessel, lower line, top-4, territory thresholds, LoRA judge -> Pred.nii.gz

Writes, besides the usual files: nnUNet/LoRA/ (judge panels + lora_judge.json), nnUNet/aneurysm_gate.json (lines, every
top-4 lesion with territory, threshold, LoRA votes, decision, timings); nnUNet/Prob_uncut.nii.gz only with
ANEURYSM_KEEP_UNCUT=1.
Env:
  ANEURYSM_GATE_VESSEL_MODEL   nnUNet result dir of the gate vessel model (Dataset141 ... 3d_fullres)
  ANEURYSM_GATE_VESSEL_CKPT    checkpoint_final.pth
  ANEURYSM_GATE_RANGE_BASE     line (default, 2026-11-30 user decision): the brain range stops at the aneurysm lower
                               line | min: at min(SynthSeg, brain-mask bottom), as in the 11-19 evaluation
  ANEURYSM_LOC_THRESHOLDS      ICA:0.87,MCA:0.85,ACA:0.66,posterior:0.81   (strict >)
  ANEURYSM_LORA_URL            http://127.0.0.1:5008  ('' = no LoRA)
  ANEURYSM_LORA_TIMEOUT        900
  ANEURYSM_LORA_FALLBACK       fail (default): a LoRA judge failure fails the whole case (no results uploaded).
                               Only the exact value "v4" opts out (apply the C.5 v4 neck filter instead), and
                               even then the case fails if v4 cannot run. Any other value is treated as fail.
  ANEURYSM_GATE_PREDICT_MASK   ones (default, = evaluation) | range
  ANEURYSM_MODEL               single (default): Stage C is the Dataset080 fold 13 model, as before
                               ens4: the mean of four brain-normalised models (ens_stage.py), with its own thresholds.
                               A case runs the single model, with the single model's thresholds, when ens4 cannot run
                               (a file missing, not on TensorRT) or fails on it; the log and aneurysm_gate.json say so.
  ANEURYSM_ENS_LOC_THRESHOLDS  ICA:0.91,MCA:0.96,ACA:0.69,posterior:0.73   (strict >; ens4 with its four default members)
  ANEURYSM_ENS_FALLBACK        single (default) | anything else: when ens4 cannot run or fails, the case fails
"""
import json
import logging
import os
import shutil
import time

import nibabel as nib
import numpy as np

import gate_r3b as G

logger = logging.getLogger("aneurysm.r3b")
LORA_THR = 2.0265     # O5g9_ax9_exp2w epoch 3, pooled 4-fold OOF q0.5 (lora519/report/oof5g9/oof_thresholds.csv)
LORA_VOTE = 3
SINGLE_THRESHOLDS = "ICA:0.87,MCA:0.85,ACA:0.66,posterior:0.81"
# ens4 = pl2 + ps1 + sz1r + szcF, new vessel + LoRA: the rule the single model's thresholds came from (SHH table A =
# E85, ws2040 ens_eval_20261126/ens_eval_v3bn.log, step Ev3bnL): SHH 276/306 lesions, 130 FP (single model 276/306, 142)
ENS_THRESHOLDS = "ICA:0.91,MCA:0.96,ACA:0.69,posterior:0.73"
ENS_MEMBERS = ("pl2", "ps1", "sz1r", "szcF")


def ens_thresholds():
    """The ensemble's four territory thresholds, each a number strictly between 0 and 1 (ValueError otherwise: a NaN
    would pass every comparison as 'not above' and drop that territory's lesions without a word)."""
    text = os.environ.get("ANEURYSM_ENS_LOC_THRESHOLDS", ENS_THRESHOLDS)
    th = {}
    try:
        for part in text.split(","):
            k, v = part.split(":")
            k = k.strip()
            if k in th:                  # read entry by entry: a repeated territory is not silently overwritten
                raise ValueError("%s twice" % k)
            th[k] = float(v)
        ok = sorted(th) == sorted(G.TERRITORIES) and all(np.isfinite(v) and 0.0 < v < 1.0 for v in th.values())
    except ValueError:
        ok = False
    if not ok:
        raise ValueError("ANEURYSM_ENS_LOC_THRESHOLDS=%r is not one threshold between 0 and 1 for each of %s"
                         % (text, ", ".join(G.TERRITORIES)))
    return th


def stage_c_model():
    """The Stage C model of this case: ('single', None), ('ens4', None), or ('single', why) when ens4 was asked for
    (ANEURYSM_MODEL=ens4) and cannot run."""
    want = os.environ.get("ANEURYSM_MODEL", "single").strip().lower()
    if want in ("", "single"):
        return "single", None
    if want != "ens4":
        return "single", "ANEURYSM_MODEL=%r is neither single nor ens4" % want
    try:
        import ens_stage
        miss = ens_stage.missing()
        if not miss and ens_stage.members() != ENS_MEMBERS and not os.environ.get("ANEURYSM_ENS_LOC_THRESHOLDS"):
            miss = ["ANEURYSM_ENS_LOC_THRESHOLDS for the members %s (the built-in thresholds are for %s)"
                    % (",".join(ens_stage.members()), ",".join(ENS_MEMBERS))]
        ens_thresholds()
    except Exception as exc:  # noqa: BLE001
        return "single", "ens4 cannot be set up: %r" % (exc,)
    if miss:
        return "single", "ens4 needs " + "; ".join(miss)
    return "ens4", None


def _post(url, payload, timeout):
    from urllib.request import Request, urlopen
    req = Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_judge_answer(res, labels):
    """All or nothing: the judge's decisions for `labels`, or RuntimeError. The rule must be the evaluation's
    (score > 2.0265, >= 3 of 4 folds); every vote / kill is recomputed from the four finite scores."""
    if res.get("thr") != LORA_THR or res.get("vote") != LORA_VOTE:
        raise RuntimeError("judge rule thr=%r vote=%r, expected %r / %r" % (res.get("thr"), res.get("vote"), LORA_THR, LORA_VOTE))
    by = {}
    for y in res["lesions"]:
        by[int(y["label"])] = y
    dec = {}
    for k in labels:
        j = by.get(k)
        sc = j.get("scores") if isinstance(j, dict) else None
        ok = (isinstance(sc, list) and len(sc) == 4
              and all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in sc))
        if ok:
            v = sum(x > LORA_THR for x in sc)
            ok = j.get("votes") == v and j.get("kill") is (v >= LORA_VOTE)
        if not ok:
            raise RuntimeError("judge answer incomplete or inconsistent for lesion %s: %r" % (k, j))
        dec[k] = j
    return dec


def synthseg_early(inf, process_dir, path_nnunet):
    """SynthSeg before Stage B (the brain range needs its bottom). bp_worker pre-runs SynthSeg outside the GPU lock,
    so this is normally a cache hit. Returns the native SynthSeg path or None."""
    if os.environ.get("ANEURYSM_SYNTHSEG_ENABLED", "1") != "1":
        return None
    t = time.time()
    try:
        paths = inf._call_synthseg(process_dir, os.path.basename(process_dir),
                                   os.environ.get("SYNTHSEG_URL", "http://127.0.0.1:5005"))
        native = paths.get("synthseg33_native")
        if native:
            dst = os.path.join(path_nnunet, "SynthSEG.nii.gz")
            if not os.path.exists(dst):
                shutil.copy(native, dst)
        if native:
            logger.info("[r3b] synthseg ok (%.0fs)", time.time() - t)
        else:
            logger.warning("[r3b] synthseg returned no native output (%.0fs): lines fall back to the"
                           " brain-mask bottom", time.time() - t)
        return native
    except Exception as exc:  # noqa: BLE001
        logger.warning("[r3b] synthseg failed, lines fall back to the brain-mask bottom: %s", exc, exc_info=True)
        return None


def prepare(inf, path_nnunet, syn_native):
    """The two lines from the Stage A brain mask and SynthSeg (None = failed / other grid -> brain-mask bottom)."""
    brain_img = nib.load(os.path.join(path_nnunet, "brain_mask.nii.gz"))
    brain = np.asarray(brain_img.dataobj) > 0
    zooms = brain_img.header.get_zooms()[:3]
    syn = None
    if syn_native:
        si = nib.load(syn_native)
        if si.shape[:3] == brain.shape and np.allclose(si.affine, brain_img.affine, atol=1e-3):
            syn = np.asarray(si.dataobj)
        else:
            logger.warning("[r3b] SynthSeg grid %s differs from the brain mask %s: not used", si.shape, brain.shape)
    L = G.lines(brain, syn, brain_img.affine, zooms, inf._resolve_si_axis, inf._synthseg_bottom_trusted)
    rule = os.environ.get("ANEURYSM_GATE_RANGE_BASE", "line")
    L["range_bottom"] = L["line"] if rule == "line" else L["base"]
    L["range_rule"] = rule
    return dict(brain_img=brain_img, brain=brain, zooms=zooms, syn=syn, syn_native=syn_native, L=L, T={})


def stage_b(inf, process_dir, path_nnunet, path_vessel_dir, ctx):
    """Gate vessel = the study's vessel: Vessel/DeepAneurysm_00001_0000.nii.gz and nnUNet/Vessel.nii.gz, as Stage B."""
    T, L, brain_img, brain, zooms = ctx["T"], ctx["L"], ctx["brain_img"], ctx["brain"], ctx["zooms"]
    ax, sign = L["si_axis"], L["si_sign"]
    t = time.time()
    raw_img = nib.load(os.path.join(process_dir, "MRA_BRAIN.nii.gz"))
    raw = np.asanyarray(raw_img.dataobj)
    if raw.shape != brain.shape:
        raise RuntimeError("MRA %s vs brain mask %s" % (raw.shape, brain.shape))
    d_in, d_ones = (os.path.join(process_dir, n) for n in ("Image_bn", "Ones_native"))
    for d in (d_in, d_ones, path_vessel_dir):
        os.makedirs(d, exist_ok=True)
    bn = nib.Nifti1Image(G.brain_normalise(raw, brain), raw_img.affine, raw_img.header)
    bn.set_data_dtype(np.float32)
    bn.header.set_slope_inter(1, 0)
    nib.save(bn, os.path.join(d_in, "DeepAneurysm_00001_0000.nii.gz"))
    reg = G.new_range(brain, zooms, ax, sign, L["range_bottom"])
    # Whole volume, as the evaluation ('ones'). Predicting only the patches that touch the brain range was tried
    # (2026-11-30): no faster (the range covers most of a head scan) and 4-15 gate-vessel voxels differed in 6 of 12
    # cases (TensorRT batches made of other patches), which moved one LoRA score by up to 1.0.
    pmask = reg if os.environ.get("ANEURYSM_GATE_PREDICT_MASK", "ones") == "range" else np.ones(brain.shape, bool)
    nib.save(inf.nii_replace(brain_img, pmask.astype(np.asarray(brain_img.dataobj).dtype)),
             os.path.join(d_ones, "DeepAneurysm_00001_0000.nii.gz"))
    T["prep_b"] = round(time.time() - t, 1)
    t = time.time()
    inf.predict_3d(d_in, d_ones, path_vessel_dir, os.environ["ANEURYSM_GATE_VESSEL_MODEL"],
                   checkpoint=os.environ.get("ANEURYSM_GATE_VESSEL_CKPT", "checkpoint_final.pth"), batch_size=32)
    T["predict_b"] = round(time.time() - t, 1)
    t = time.time()
    pn = nib.load(os.path.join(path_vessel_dir, "DeepAneurysm_00001.nii.gz"))
    prob = inf.flip_to_cnn(np.asanyarray(pn.dataobj).astype(np.float32) * reg, pn, qfac_both=True)
    brain_cnn = inf.flip_to_cnn(np.array(brain_img.dataobj), brain_img, qfac_both=True)
    vp = prob > 0.1
    seed = inf.get_vessel_seed(vp, mask=brain_cnn, spacing=pn.header.get_zooms()[:3])
    vm = inf.combine_vessel_brain(vp, seed_mask=seed, brain_mask=None)
    vn = inf.flip_to_native(vm, pn).astype(np.uint8)
    nib.save(inf.nii_replace(pn, vn), os.path.join(path_vessel_dir, "DeepAneurysm_00001_0000.nii.gz"))
    shutil.copy(os.path.join(path_vessel_dir, "DeepAneurysm_00001_0000.nii.gz"), os.path.join(path_nnunet, "Vessel.nii.gz"))
    os.remove(os.path.join(path_vessel_dir, "DeepAneurysm_00001.nii.gz"))
    T["post_b"] = round(time.time() - t, 1)
    logger.info("[r3b] B gate vessel %d vox (range bottom %s by rule %s; lower line %s by %s; min line %s)",
                int(vn.sum()), L["range_bottom"], L["range_rule"], L["line"], L["line_by"], L["base"])


def stage_c(inf, process_dir, path_nnunet, path_vessel_dir, path_normimg, aneurysm_model, ctx):
    T, L, brain, syn, syn_native = ctx["T"], ctx["L"], ctx["brain"], ctx["syn"], ctx["syn_native"]
    ax, sign = L["si_axis"], L["si_sign"]
    t_all = time.time()
    # Invalidate any prediction from an earlier attempt up front, before this run recomputes, so a crash anywhere
    # in Stage C (above all the LoRA request) cannot leave a stale Pred.nii.gz for a later postprocess-only call;
    # the new one is published by atomic rename only on success.
    pred = os.path.join(path_nnunet, "Pred.nii.gz")
    partial = os.path.join(path_nnunet, "Pred.partial.nii.gz")
    for pth in (pred, partial):
        if os.path.exists(pth):
            os.remove(pth)
    th_single = G.parse_thresholds(os.environ.get("ANEURYSM_LOC_THRESHOLDS", SINGLE_THRESHOLDS))
    model, model_note = stage_c_model()
    ens_policy = os.environ.get("ANEURYSM_ENS_FALLBACK", "single")
    if model_note:
        if ens_policy != "single":      # the same policy whether ens4 cannot start or fails on the case
            raise RuntimeError("%s (ANEURYSM_ENS_FALLBACK=%s: the case fails)" % (model_note, ens_policy))
        logger.error("[r3b] %s: this case runs the single model", model_note)
    th_ens = ens_thresholds() if model == "ens4" else None
    d_out = path_vessel_dir

    # ── Stage C on the gate vessel, cut at the lower line ─────────────
    t = time.time()
    # The two models' probabilities are on different scales and read against different thresholds, so each has its
    # own file: DeepAneurysm_00001.nii.gz is only ever the single model's (predict_3d writes it, and skips a case
    # whose output is already there, as before), DeepAneurysm_00001_ens4.nii.gz only ever the ensemble's (always
    # recomputed, moved into place when complete). Whatever interrupted an earlier attempt, neither can be read as
    # the other.
    src = os.path.join(process_dir, "DeepAneurysm_00001.nii.gz")
    ens_timing = None
    if model == "ens4":
        import ens_stage
        src_ens = os.path.join(process_dir, "DeepAneurysm_00001_ens4.nii.gz")
        try:
            if os.path.exists(src_ens):
                os.remove(src_ens)
            ens_timing = ens_stage.predict(process_dir, brain, os.path.join(d_out, "DeepAneurysm_00001_0000.nii.gz"), src_ens,
                                           os.path.join(path_normimg, "DeepAneurysm_00001_0000.nii.gz"))
            src = src_ens
        except Exception as exc:  # noqa: BLE001
            if ens_policy != "single":
                raise
            logger.error("[r3b] ens4 failed on this case, which runs the single model: %s", exc, exc_info=True)
            model, model_note = "single", "ens4 failed: %r" % (exc,)
    if model == "single":
        if model_note and os.path.exists(src):
            # standing in for the ensemble: predict now, not an earlier attempt's map (predict_3d would skip the case)
            os.remove(src)
        inf.predict_3d(path_normimg, d_out, process_dir, aneurysm_model,
                       folds=(13,), checkpoint="checkpoint_best.pth", plans_json="nnUNetPlans_5L-b900.json", batch_size=112)
    th = th_ens if model == "ens4" else th_single
    T["predict_c"] = round(time.time() - t, 1)
    t = time.time()
    uncut = os.path.join(path_nnunet, "Prob_uncut.nii.gz")
    if os.environ.get("ANEURYSM_KEEP_UNCUT", "0") == "1":
        shutil.copy(src, uncut)
    elif os.path.exists(uncut):
        # an earlier run's: preprocess clears the folder, but a phase-only inference rerun does not
        os.remove(uncut)
    prob_nii = nib.load(src)
    pa = np.asanyarray(prob_nii.dataobj)
    if pa.shape != brain.shape:
        raise RuntimeError("Prob %s vs brain mask %s" % (pa.shape, brain.shape))
    if model == "ens4":
        # The ensemble's file is float32 (its probabilities are never scaled into the MRA's integer type). The
        # files derived from prob_nii below (Prob, lora_cand, Pred) keep the header they have with the single model,
        # whose probability file carries the header of Normalized_Image.
        like = nib.load(os.path.join(path_normimg, "DeepAneurysm_00001_0000.nii.gz"))
        prob_nii = nib.Nifti1Image(pa, prob_nii.affine, like.header.copy())
    cut = G.cut_below(pa, ax, sign, L["line"]).astype(pa.dtype)
    nib.save(inf.nii_replace(prob_nii, cut), os.path.join(path_nnunet, "Prob.nii.gz"))
    prob_c = inf.flip_to_cnn(cut, prob_nii, qfac_both=True)     # = what Prob.nii.gz reads back (same dtype, no scaling)
    pixdim = prob_nii.header.copy()["pixdim"]
    _, df, lab_c = inf.filter_aneurysm(prob_c, [pixdim[1], pixdim[2]], conf_th=0.1, min_diameter=2, top_k=4,
                                       obj_th=min(th.values()) - 1e-9)
    lab = inf.flip_to_native(lab_c, prob_nii).astype(np.int16)
    # territory: Vessel16 of the study's (gate) vessel. Against the first-version Vessel16 the evaluation used, on the
    # 519 test cases (2026-11-30): SHH reported lesions identical, FEMH +1 FP (73 changed panels rescored).
    v4 = G.vessel4_on(nib.load(os.path.join(process_dir, "Vessel_16.nii.gz")), prob_nii)
    les = []
    for r in df.itertuples():
        k = int(r.Pred_label)
        tid, dil = G.territory(lab, k, v4)
        tname = G.TERRITORIES[tid - 1] if tid else None
        # no territory (no Vessel16 label reached): never seen in the evaluation; take the strictest threshold
        thr = th[tname] if tname else max(th.values())
        if not tname:
            logger.warning("[r3b] lesion %d reaches no Vessel16 territory: strictest threshold %.2f", k, thr)
        les.append(dict(label=k, prob_max=float(r.Pred_max), prob_mean=float(r.Pred_mean), diameter=float(r.Pred_diameter),
                        territory=tname, dilation=int(dil), threshold=thr, above=bool(float(r.Pred_max) > thr)))
    T["cut_filter_territory"] = round(time.time() - t, 1)

    # ── C.6: LoRA judge on the lesions above their threshold ──────────
    t = time.time()
    judged = [x for x in les if x["above"]]
    url = os.environ.get("ANEURYSM_LORA_URL", "http://127.0.0.1:5008")
    lora = dict(status="skipped" if not judged else ("disabled" if not url else "pending"))
    if judged and url:
        cand_path = os.path.join(path_nnunet, "lora_cand.nii.gz")
        keep_k = [x["label"] for x in judged]
        nib.save(inf.nii_replace(prob_nii, np.where(np.isin(lab, keep_k), lab, 0).astype(np.int16)), cand_path)
        try:
            res = _post(url.rstrip("/") + "/judge", dict(
                image=os.path.join(process_dir, "MRA_BRAIN.nii.gz"), label=cand_path,
                vessel=os.path.join(path_nnunet, "Vessel.nii.gz"), vessel16=os.path.join(process_dir, "Vessel_16.nii.gz"),
                lesions=[dict(label=x["label"], prob_max=x["prob_max"], prob_mean=x["prob_mean"], diameter=x["diameter"])
                         for x in judged],
                out_dir=os.path.join(path_nnunet, "LoRA")), float(os.environ.get("ANEURYSM_LORA_TIMEOUT", "900")))
            if not res.get("ok"):
                raise RuntimeError(res.get("error"))
            dec = check_judge_answer(res, [x["label"] for x in judged])
            for x in judged:
                j = dec[x["label"]]
                x.update(lora_scores=j["scores"], lora_votes=j["votes"], lora_kill=j["kill"])
            lora = dict(status="ok", timing=res.get("timing"))
        except Exception as exc:  # noqa: BLE001
            lora = dict(status="failed", error=repr(exc))
            logger.error("[r3b] LoRA judge failed: %s", exc)
    T["lora"] = round(time.time() - t, 1)

    # ── final lesions: above their territory threshold and not removed by LoRA, renumbered 1..m ──
    kept = [x for x in les if x["above"] and not x.get("lora_kill", False)]
    out = np.zeros_like(lab)
    for new, x in enumerate(kept, 1):
        out[lab == x["label"]] = new
        x["final_label"] = new
    # Build Pred.nii.gz (the file postprocess consumes) under a private temp name and move it into place with an
    # atomic rename only once the result is valid, so a crash, a kill or an os.remove failure cannot leave an
    # unjudged prediction at Pred.nii.gz. A stale one from an earlier attempt was already cleared at the top of
    # stage_c.
    published = False
    try:
        nib.save(inf.nii_replace(prob_nii, out.astype(int)), partial)
        fallback = None
        lora_policy = os.environ.get("ANEURYSM_LORA_FALLBACK", "fail")
        lora["policy"] = lora_policy
        if lora["status"] == "failed" and lora_policy == "v4":
            # without the judge, the scan-edge lesions it would remove are dropped by the C.5 v4 neck filter, as
            # before r3b. It needs a usable SynthSeg (on the brain-mask grid); without one v4 cannot run and the
            # judge failure stands. _apply_neck_filter rewrites Pred.nii.gz by name, so move the temp into place for
            # it; if it cannot run the file is dropped again below and the case fails.
            os.replace(partial, pred)
            if syn is not None:
                fallback = inf._apply_neck_filter(process_dir, syn_native, int(os.environ.get("ANEURYSM_BRAIN_Z_MARGIN", "5")),
                                                  os.path.join(path_nnunet, "brain_mask.nii.gz"),
                                                  int(os.environ.get("ANEURYSM_BRAIN_MASK_Z_MARGIN", "6")),
                                                  rule=os.environ.get("ANEURYSM_NECK_RULE", "trusted"))
            applied = bool(fallback) and "cutoff" in fallback
            lora["fallback"] = "v4" if applied else "none (no usable SynthSeg)"
            if applied:                 # the record follows Pred.nii.gz: labels v4 dropped / renumbered
                dropped, ren = set(fallback.get("dropped") or []), fallback.get("renumbered") or {}
                for x in kept:
                    if x["final_label"] in dropped:
                        x.update(final_label=None, dropped_by_v4=True)
                    else:
                        x["final_label"] = ren.get(x["final_label"], x["final_label"])
                logger.warning("[r3b] LoRA unavailable: C.5 v4 applied instead: dropped=%s", fallback.get("dropped"))
            else:
                logger.error("[r3b] LoRA unavailable and C.5 v4 could not run (%s): the judge failure stands, failing the case",
                             (fallback or {}).get("reason", "no usable SynthSeg"))
        T["total_c"] = round(time.time() - t_all, 1)
        rec = dict(pipeline="r3b", model=model, model_note=model_note, ens_timing=ens_timing, lines=L, thresholds=th,
                   lesions=les, lora=lora, fallback_v4=fallback, timing=T)
        with open(os.path.join(path_nnunet, "aneurysm_gate.json"), "w", encoding="utf-8") as fo:
            json.dump(rec, fo, ensure_ascii=False, indent=1, default=str)
        logger.info("[r3b] top4 %d, above threshold %d, LoRA removed %d, final %d | %s | model %s",
                    len(les), len(judged), sum(1 for x in judged if x.get("lora_kill")), len(kept), T, model)
        # fail-closed: a judge failure fails the case unless an explicit v4 fallback was actually applied. Any other
        # policy value (fail, a typo, empty) fails too.
        v4_applied = lora_policy == "v4" and bool(fallback) and "cutoff" in fallback
        if lora["status"] == "failed" and not v4_applied:
            raise RuntimeError("LoRA judge failed (policy=%r, no v4 fallback applied); case marked failed: %s"
                               % (lora_policy, lora.get("error")))
        if os.path.exists(partial):     # a valid result without v4: publish atomically (v4 already placed its file)
            os.replace(partial, pred)
        published = True
        return rec
    finally:
        if not published:               # failed or raised: leave no prediction, and no temp, behind
            for pth in (pred, partial):
                if os.path.exists(pth):
                    try:
                        os.remove(pth)
                    except OSError:
                        logger.error("[r3b] could not remove %s after a failed case", pth)
