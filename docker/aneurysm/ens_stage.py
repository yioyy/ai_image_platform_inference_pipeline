"""ANEURYSM_MODEL=ens4 (with ANEURYSM_PIPELINE=r3b): the Stage C aneurysm probability is the mean of four
brain-normalised models instead of the single Dataset080 fold 13 model. Called from r3b_stage.stage_c; it writes what
the single model writes (the probability of the aneurysm class on the MRA grid, with the same header) to a file of its
own, so the lower line, top-4, territory thresholds, LoRA judge and everything after them run unchanged.

The four members (mutp experiments aneurysm_v4_*, 5-level residual U-Net, patch 16x32x32, all started from Dataset136
fold 0 = the brain-normalised fine-tune):
  pl2   patch_lr1e5_seed2, best      patch prompt
  ps1   patch_seed1, best            patch prompt
  sz1r  r6_spadeZ_seed1_rerun, best  patch prompt + SPADE decoder on the 4-territory vessel label
  szcF  r6_spadeZ_seed1_cont100, final (the same, trained on to 100 epochs)

What is reproduced here is the mutp inference the ensemble was evaluated with on the current pipeline (ws2040
ens_eval_20261126 / ens_ext_20261127, mutp custom_predict.py), step by step:
  input      ch0 = MRA rescaled linearly so that the 0.5 / 99.375 percentiles of its positive voxels inside the Stage A
                   brain mask map to 0 / 0.5 (mutp scripts/normalize_aneurysm_test_custom1.py; no clipping)
             ch1 = Vessel16 -> 4 territories (0 none, 1 ICA, 2 MCA, 3 ACA, 4 posterior)
             mask = the study's vessel (the r3b gate vessel), as for the single model
  nnU-Net    the members' plans: crop to nonzero, resample to 0.70 x 0.449 x 0.449 mm (ch0 cubic, ch1 as a label,
             the mask as a segmentation), no intensity normalisation
  window     16x32x32, step 0.25, gaussian weights, only the patches that touch the mask, no mirroring
  prompt     13 numbers per patch from ch1 (mutp data/prompt_features.py: position in the vessel crop frame, territory
             at the centre, territory fractions and vessel coverage within +-16 voxels)
  member     softmax probability of every patch, accumulated with the gaussian weights (float16), divided, multiplied
             by the mask on the resampled grid, resampled back linearly: each member on its own, as the research ran
             one member per run. The window, the patches and the prompt are computed once and shared.
  ensemble   the mean of the four members' maps on the MRA grid (float32, member after member)
Only the aneurysm class is accumulated and resampled (the background channel is never read).

The members run as TensorRT engines (FP16; inputs `input` [B,2,16,32,32] and `patch_vec` [B,13], output `prob`
[B,2,16,32,32] = softmax; the two patch-prompt members read ch0 only). Their plan bytes stay in RAM; the engines are on
the GPU only while a case's Stage C runs. An engine is used only after it has reproduced its own member's PyTorch
probabilities on the 224 patches of testvec.npz (_verify: once per process, again when its file changes); plans.json
and dataset.json are checked field by field (_contract_breaches); the map is published only if it is a probability map.
Against the research PyTorch maps of 12 SHH test cases, from the same inputs: every lesion's highest probability
within 0.003, Dice at 0.5 >= 0.995 (2026-12-07, tests/ens_unit.py).

The same numbers, faster: the three volumes go to the preprocessing in memory, its resizes run side by side and in
pieces (_preprocess_fast, _resize_pieces: array-equal to nnU-Net's run_case, tests/pre_equal.py), the patch prompt
comes from summed-volume tables (_features_table: equal to patch_features, checked on every case). Each has the plain
implementation behind it, used whenever the fast one does not apply or does not check out.

Env:
  ANEURYSM_ENS_DIR         folder with plans.json, dataset.json, testvec.npz and m_<member>.plan
                           (default <NNUNET_TRT_PLAN_DIR>/aneurysm_ens4)
  ANEURYSM_ENS_MEMBERS     pl2,ps1,sz1r,szcF
  ANEURYSM_ENS_BATCH       112 (patches per TensorRT call; the engines take up to 128)
  ANEURYSM_ENS_PREPROCESS  fast (default) | reference: nnU-Net's own run_case on files
  ANEURYSM_ENS_FEATURES    table (default) | scalar: patch_features patch by patch
  ANEURYSM_ENS_THREADS     threads for the resizes (default min(12, CPUs))
  ANEURYSM_ENS_KEEP_INPUTS 1: keep the two input channels as NIfTI in <process_dir>/Ens_Image
"""
import json
import logging
import os
import threading
import time

import nibabel as nib
import numpy as np

logger = logging.getLogger("aneurysm.ens")

MEMBERS_DEFAULT = ("pl2", "ps1", "sz1r", "szcF")
# What each member is, is settled by what it computes: testvec.npz (ens4_tools/ens4_onnx.py, 2026-12-07: 224 real
# patches with their patch prompts and each member's PyTorch float32 probabilities; the same file for every site, its
# md5 below). A TensorRT engine belongs to one TensorRT version and GPU model and cannot be named here; before an
# engine is used it has to reproduce its own member's probabilities on those patches (_verify). An engine under
# another member's name, from another checkpoint, or broken in the FP16 conversion, is refused.
TESTVEC_MD5 = "0e66be8448dff2a31700c81d0a4940fe"
VERIFY_PATCH_MAX = 0.02           # highest probability of a patch, engine vs PyTorch: 0.0004-0.0009 for the right member
VERIFY_MEAN = 1e-3                # mean absolute difference over all voxels: about 1e-5 for the right member
PATCH = (16, 32, 32)
STEP = 0.25
NEIGHBORHOOD_HALF = 16
LABEL_CHANNELS = (1,)             # recipe data.label_channels: ch1 is an integer label
N_PATCH = 13
V4_CLASSES = 5
_LOCK = threading.Lock()
_ENGINES = {}                     # member -> (file signature, _Engine)
_PLANS = {}                       # ens dir -> (signature, plans manager, configuration manager, dataset json)


def ens_dir():
    return os.environ.get("ANEURYSM_ENS_DIR") or os.path.join(
        os.environ.get("NNUNET_TRT_PLAN_DIR", "/opt/trt_engines"), "aneurysm_ens4")


def members():
    names = tuple(x.strip() for x in os.environ.get("ANEURYSM_ENS_MEMBERS", ",".join(MEMBERS_DEFAULT)).split(",") if x.strip())
    if not names or len(set(names)) != len(names):
        raise ValueError("ANEURYSM_ENS_MEMBERS %r" % os.environ.get("ANEURYSM_ENS_MEMBERS"))
    return names


def missing():
    """What the ensemble cannot run without, as a list of words ([] = ready). Nothing is loaded."""
    out = []
    if os.environ.get("NNUNET_BACKEND", "warm").lower() != "trt":
        out.append("NNUNET_BACKEND=trt (the members exist as TensorRT engines only)")
    d = ens_dir()
    try:
        names = members()
    except ValueError as exc:
        return out + [str(exc)]
    unknown = [m for m in names if m not in MEMBERS_DEFAULT]
    if unknown:
        return out + ["members %s (known: %s)" % (",".join(unknown), ",".join(MEMBERS_DEFAULT))]
    for n in ("plans.json", "dataset.json", "testvec.npz") + tuple("m_%s.plan" % m for m in names):
        p = os.path.join(d, n)
        if not (os.path.isfile(p) and os.path.getsize(p) > 0):
            out.append(p)
    return out


# ------------------------------------------------------------------ input channel 0
def custom_normalize_1(volume, mask=None, new_min=0., new_max=0.5,
                       min_percentile=0.5, max_percentile=99.375, use_positive_only=True):
    """mutp scripts/normalize_aneurysm_test_custom1.py custom_normalize_1, unchanged: the brain-normalised input of
    Dataset136 and of the four members (the percentiles of the positive voxels inside the mask; no clipping)."""
    new_volume = volume.astype(np.float32, copy=True)
    if mask is not None and use_positive_only:
        intensities = new_volume[(mask > 0) & (new_volume > 0)]
    elif mask is not None:
        intensities = new_volume[mask > 0]
    elif use_positive_only:
        intensities = new_volume[new_volume > 0]
    else:
        intensities = new_volume.ravel()

    if len(intensities) == 0:
        return np.zeros_like(new_volume)

    robust_min = np.min(intensities) if min_percentile == 0 else np.percentile(intensities, min_percentile)
    robust_max = np.max(intensities) if max_percentile == 100 else np.percentile(intensities, max_percentile)
    if robust_min == robust_max:
        return np.zeros_like(new_volume)
    return new_min + (new_volume - robust_min) / (robust_max - robust_min) * (new_max - new_min)


# ------------------------------------------------------------------ patch prompt (mutp data/prompt_features.py)
def vessel_crop_frame(v4, margins=(8, 16, 16), border=24):
    """(centre, half size) of the box the training images were cropped to: the 4-territory vessel's bounding box
    (ignoring a 24-voxel border in-plane), +-16 in-plane, +-8 through-plane. Axes (z, y, x) of the preprocessed
    volume. None without any vessel. = mutp vessel_crop_frame."""
    m = np.asarray(v4) > 0
    if m.ndim != 3 or not m.any():
        return None
    mm = m
    if m.shape[1] > 2 * border + 2 and m.shape[2] > 2 * border + 2:
        mm = np.zeros_like(m)
        mm[:, border:-border - 1, border:-border - 1] = m[:, border:-border - 1, border:-border - 1]
        if not mm.any():
            mm = m
    idx = np.where(mm)
    lo = [max(0, int(i.min()) - g) for i, g in zip(idx, margins)]
    hi = [min(sh - 1, int(i.max()) + g) for i, g, sh in zip(idx, margins, m.shape)]
    center = np.array([(a + b) / 2.0 for a, b in zip(lo, hi)], dtype=np.float32)
    half = np.array([max((b - a) / 2.0, 1.0) for a, b in zip(lo, hi)], dtype=np.float32)
    return center, half


def patch_features(v4, center, vol_shape=None, half=16, frame=None):
    """The 13 patch-prompt numbers of the patch centred at `center` (z, y, x of the preprocessed volume):
    0-2 position in the frame (y, x, z; clipped to +-2), 3-7 one-hot of the territory at the centre voxel (none, ICA,
    MCA, ACA, posterior), 8-11 fraction of each territory within +-half voxels, 12 vessel coverage there.
    = mutp patch_features."""
    v4 = np.asarray(v4)
    shape = np.asarray(vol_shape if vol_shape is not None else v4.shape, dtype=np.float32)
    c = np.asarray(center, dtype=np.float32)
    out = np.zeros(N_PATCH, dtype=np.float32)

    if frame is not None:
        vol_center, vol_half = frame
    else:
        vol_center, vol_half = shape / 2.0, np.maximum(shape / 2.0, 1.0)
    r = np.clip((c - vol_center) / vol_half, -2.0, 2.0)
    out[0], out[1], out[2] = r[1], r[2], r[0]

    ci = np.clip(np.rint(c).astype(int), 0, np.asarray(v4.shape) - 1)
    dom = int(round(float(v4[tuple(ci)])))
    if 0 <= dom < V4_CLASSES:
        out[3 + dom] = 1.0

    sl = tuple(slice(max(int(ci[d]) - half, 0), min(int(ci[d]) + half + 1, v4.shape[d]))
               for d in range(3))
    nb = np.rint(v4[sl]).astype(np.int16)
    if nb.size:
        cnt = np.bincount(nb.ravel().astype(np.int64), minlength=V4_CLASSES)[:V4_CLASSES]
        out[8:12] = cnt[1:V4_CLASSES] / float(nb.size)
        out[12] = float((nb > 0).sum()) / float(nb.size)
    return out


def _features_scalar(v4p, centers, frame):
    out = np.zeros((len(centers), N_PATCH), np.float32)
    for i, c in enumerate(centers):
        out[i] = patch_features(v4p, c, vol_shape=v4p.shape, half=NEIGHBORHOOD_HALF, frame=frame)
    return out


def _features_table(v4p, centers, frame, device):
    """patch_features for all centres at once: the neighbourhood counts come from summed-volume tables on the GPU
    (integers, exact), the divisions and the float32 arithmetic are the ones patch_features does."""
    import torch
    n = len(centers)
    shape = np.asarray(v4p.shape)
    c = np.asarray(centers, dtype=np.float32).reshape(n, 3)
    out = np.zeros((n, N_PATCH), np.float32)
    if frame is not None:
        vc, vh = frame
    else:
        sh = np.asarray(v4p.shape, dtype=np.float32)
        vc, vh = sh / 2.0, np.maximum(sh / 2.0, 1.0)
    r = np.clip((c - vc) / vh, -2.0, 2.0)
    out[:, 0], out[:, 1], out[:, 2] = r[:, 1], r[:, 2], r[:, 0]
    ci = np.clip(np.rint(c).astype(int), 0, shape - 1)
    dom = v4p[ci[:, 0], ci[:, 1], ci[:, 2]].astype(int)
    hit = (dom >= 0) & (dom < V4_CLASSES)
    out[np.where(hit)[0], 3 + dom[hit]] = 1.0
    lo = np.maximum(ci - NEIGHBORHOOD_HALF, 0)
    hi = np.minimum(ci + NEIGHBORHOOD_HALF + 1, shape)
    size = np.prod(hi - lo, axis=1).astype(np.float64)
    v = torch.from_numpy(np.ascontiguousarray(v4p)).to(device)
    lo_t, hi_t = torch.from_numpy(lo).to(device), torch.from_numpy(hi).to(device)
    z0, y0, x0 = lo_t[:, 0], lo_t[:, 1], lo_t[:, 2]
    z1, y1, x1 = hi_t[:, 0], hi_t[:, 1], hi_t[:, 2]

    def count(ind):
        s = torch.zeros(tuple(int(d) + 1 for d in v.shape), dtype=torch.int32, device=device)
        s[1:, 1:, 1:] = ind.to(torch.int32).cumsum(0, dtype=torch.int32).cumsum(1, dtype=torch.int32).cumsum(2, dtype=torch.int32)
        g = lambda a, b, d: s[a, b, d].to(torch.int64)  # noqa: E731
        return (g(z1, y1, x1) - g(z0, y1, x1) - g(z1, y0, x1) - g(z1, y1, x0)
                + g(z0, y0, x1) + g(z0, y1, x0) + g(z1, y0, x0) - g(z0, y0, x0)).cpu().numpy()

    for k in range(1, V4_CLASSES):
        out[:, 7 + k] = count(v == k).astype(np.float64) / size
    out[:, 12] = count(v > 0).astype(np.float64) / size
    del v
    return out


def _features(v4p, centers, frame, device):
    """The 13 patch-prompt numbers of every patch -> (array [n, 13], how). The table version is checked against
    patch_features itself on a sample of this case's patches; any difference and the whole case is computed by
    patch_features."""
    n = len(centers)
    if n == 0:
        return np.zeros((0, N_PATCH), np.float32), "none"
    if os.environ.get("ANEURYSM_ENS_FEATURES", "table") == "table":
        try:
            out = _features_table(v4p, centers, frame, device)
            pick = sorted(set(np.linspace(0, n - 1, min(n, 48)).astype(int).tolist()))
            if np.array_equal(out[pick], _features_scalar(v4p, [centers[i] for i in pick], frame)):
                return out, "table"
            logger.error("[ens] the patch-prompt table differs from patch_features on this case: patch_features is used")
        except Exception as exc:  # noqa: BLE001
            logger.error("[ens] the patch-prompt table failed (%r): patch_features is used", exc)
    return _features_scalar(v4p, centers, frame), "scalar"


# ------------------------------------------------------------------ TensorRT members
class _Engine:
    """One member: the plan's bytes in RAM, the engine on the GPU between load() and unload()."""

    def __init__(self, name, path):
        import tensorrt as trt
        self.name, self.path = name, path
        with open(path, "rb") as f:
            self._bytes = f.read()
        self._trt = trt
        self._runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self._engine = self._ctx = None
        self.max_batch = None
        self.verified = False           # set by _verify once these bytes have reproduced the member's test output

    def load(self):
        if self._engine is not None:
            return
        import torch
        trt = self._trt
        eng = self._runtime.deserialize_cuda_engine(self._bytes)
        if eng is None:
            raise RuntimeError("cannot load TensorRT engine %s" % self.path)
        io = {}
        for i in range(eng.num_io_tensors):
            n = eng.get_tensor_name(i)
            io[n] = (eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT, eng.get_tensor_dtype(n), tuple(eng.get_tensor_shape(n)))
        want = {"input": (True, trt.float32, (-1, 2) + PATCH), "patch_vec": (True, trt.float32, (-1, N_PATCH)),
                "prob": (False, None, (-1, 2) + PATCH)}
        ok = set(io) == set(want) and all(io[k][0] == v[0] and io[k][2] == v[2] and (v[1] is None or io[k][1] == v[1])
                                           for k, v in want.items())
        dt = {trt.float32: torch.float32, trt.float16: torch.float16}.get(io["prob"][1]) if ok else None
        if dt is None:
            raise RuntimeError("%s is not an ensemble member engine: %s" % (self.path, io))
        self._out_dtype = dt
        self.max_batch = int(eng.get_tensor_profile_shape("input", 0)[2][0])
        self._engine, self._ctx = eng, eng.create_execution_context()

    def unload(self):
        self._ctx = None
        self._engine = None

    def __call__(self, x, pv):
        """x [B,2,16,32,32], pv [B,13]: float32 CUDA tensors -> probabilities [B,2,16,32,32] (float32)."""
        import torch
        outs = []
        for i in range(0, x.shape[0], self.max_batch):
            xi, pi = x[i:i + self.max_batch].contiguous(), pv[i:i + self.max_batch].contiguous()
            self._ctx.set_input_shape("input", tuple(xi.shape))
            self._ctx.set_input_shape("patch_vec", tuple(pi.shape))
            out = torch.empty(tuple(self._ctx.get_tensor_shape("prob")), dtype=self._out_dtype, device=x.device)
            self._ctx.set_tensor_address("input", xi.data_ptr())
            self._ctx.set_tensor_address("patch_vec", pi.data_ptr())
            self._ctx.set_tensor_address("prob", out.data_ptr())
            if not self._ctx.execute_async_v3(stream_handle=torch.cuda.current_stream(x.device).cuda_stream):
                raise RuntimeError("TensorRT execution failed (%s)" % self.name)
            outs.append(out.float())
        return outs[0] if len(outs) == 1 else torch.cat(outs, 0)


def _sig(path):
    st = os.stat(path)
    return (path, st.st_size, st.st_mtime_ns)


def _engines(names):
    """The members' engines: plan bytes in RAM, not yet on the GPU, not yet verified when newly read."""
    d = ens_dir()
    res = []
    with _LOCK:
        for n in names:
            p = os.path.join(d, "m_%s.plan" % n)
            sig = _sig(p)
            if n not in _ENGINES or _ENGINES[n][0] != sig:
                t = time.time()
                _ENGINES[n] = (sig, _Engine(n, p))
                logger.info("[ens] member %s: plan %.0f MB read in %.1f s", n, sig[1] / 2 ** 20, time.time() - t)
            res.append(_ENGINES[n][1])
    return res


def _verify(engines, device):
    """Every engine not verified yet (newly read: once per process, and again when its file changes) must give its
    own member's probabilities on the test patches. Raises otherwise; the engines are on the GPU when this runs."""
    todo = [e for e in engines if not e.verified]
    if not todo:
        return
    import hashlib
    import torch
    p = os.path.join(ens_dir(), "testvec.npz")
    with open(p, "rb") as f:
        raw = f.read()
    if hashlib.md5(raw).hexdigest() != TESTVEC_MD5:
        raise RuntimeError("%s is not the members' test vectors (md5 %s, expected %s)" % (p, hashlib.md5(raw).hexdigest(), TESTVEC_MD5))
    import io
    vec = np.load(io.BytesIO(raw))
    x = torch.from_numpy(vec["x"].astype(np.float32)).to(device)
    pv = torch.from_numpy(vec["pv"].astype(np.float32)).to(device)
    for e in todo:
        ref = torch.from_numpy(vec["prob32_" + e.name][:, 1].astype(np.float32)).to(device)
        out = torch.cat([e(x[i:i + 112], pv[i:i + 112])[:, 1] for i in range(0, x.shape[0], 112)])
        d_patch = float((out.amax(dim=(1, 2, 3)) - ref.amax(dim=(1, 2, 3))).abs().max())
        d_mean = float((out - ref).abs().mean())
        if not (d_patch < VERIFY_PATCH_MAX and d_mean < VERIFY_MEAN):       # a NaN fails both
            raise RuntimeError("member %s: %s does not reproduce the member's probabilities on the test patches "
                               "(highest probability per patch off by up to %.4f, mean difference %.2g)" % (e.name, e.path, d_patch, d_mean))
        e.verified = True
        logger.info("[ens] member %s verified on %d test patches (patch max within %.4f, mean difference %.1e)",
                    e.name, x.shape[0], d_patch, d_mean)


def _per_channel_resample(label_channels):
    """mutp mask_preprocessor._per_channel_resample_factory: the label channels are resampled as segmentations
    (one-hot, linear, argmax: the labels stay labels), one at a time; the others cubic, as the plans say."""
    from code_ai.inference import nnunet_predict  # noqa: F401  (puts the nnunetv2 fork on sys.path)
    from nnunetv2.preprocessing.resampling.default_resampling import resample_data_or_seg_to_shape
    lab = set(int(c) for c in label_channels)

    def _fn(data, new_shape, current_spacing, new_spacing):
        n = data.shape[0]
        img_idx = [i for i in range(n) if i not in lab]
        lab_idx = [i for i in range(n) if i in lab]
        out = [None] * n
        if img_idx:
            r = resample_data_or_seg_to_shape(data[img_idx], new_shape, current_spacing, new_spacing,
                                              is_seg=False, order=3, order_z=0, force_separate_z=None)
            for j, i in enumerate(img_idx):
                out[i] = r[j]
        for i in lab_idx:
            r = resample_data_or_seg_to_shape(data[i:i + 1], new_shape, current_spacing, new_spacing,
                                              is_seg=True, order=1, order_z=0, force_separate_z=None)
            out[i] = r[0]
        return np.stack(out, axis=0)
    return _fn


SPACING = (0.6999997496604919, 0.44920000433921814, 0.44920000433921814)   # z, y, x of the members' plans
_RESAMPLING = {"data": dict(is_seg=False, order=3, order_z=0, force_separate_z=None),
               "seg": dict(is_seg=True, order=1, order_z=0, force_separate_z=None),
               "probabilities": dict(is_seg=False, order=1, order_z=0, force_separate_z=None)}


def _contract_breaches(plans, ds):
    """Everything in plans.json / dataset.json this module's preprocessing, window and export rest on, checked
    against the four members' (they share it; only the network class name differs between them). A file from another
    model would otherwise run and give numbers that look like probabilities. -> list of what differs ([] = fine)."""
    bad = []

    def need(what, got, want):
        if got != want:
            bad.append("%s is %r, not %r" % (what, got, want))
    try:
        need("transpose_forward", list(plans["transpose_forward"]), [0, 1, 2])
        need("transpose_backward", list(plans["transpose_backward"]), [0, 1, 2])
        need("image_reader_writer", plans["image_reader_writer"], "SimpleITKIO")
        c = plans["configurations"]["3d_fullres"]
        need("patch_size", tuple(c["patch_size"]), PATCH)
        if len(c["spacing"]) != 3 or any(abs(float(a) - b) > 1e-9 for a, b in zip(c["spacing"], SPACING)):
            bad.append("spacing is %r, not %r" % (c["spacing"], list(SPACING)))
        need("preprocessor_name", c["preprocessor_name"], "DefaultPreprocessor")
        need("normalization_schemes", list(c["normalization_schemes"]), ["NoNormalization", "NoNormalization"])
        need("use_mask_for_norm", list(c["use_mask_for_norm"]), [False, False])
        for k, want in _RESAMPLING.items():
            need("resampling_fn_" + k, c["resampling_fn_" + k], "resample_data_or_seg_to_shape")
            need("resampling_fn_%s_kwargs" % k, dict(c["resampling_fn_%s_kwargs" % k]), want)
        need("channel_names", sorted(ds["channel_names"]), ["0", "1"])
        need("labels", dict(ds["labels"]), {"background": 0, "aneurysm": 1})
        need("file_ending", ds["file_ending"], ".nii.gz")
    except (KeyError, TypeError, ValueError) as exc:
        bad.append("unreadable: %r" % (exc,))
    return bad


def _plans():
    """(plans manager, configuration manager with the per-channel resampling, dataset json) of the members."""
    from code_ai.inference import nnunet_predict  # noqa: F401  (puts the nnunetv2 fork on sys.path)
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    d = ens_dir()
    sig = (_sig(os.path.join(d, "plans.json")), _sig(os.path.join(d, "dataset.json")))
    with _LOCK:
        if d not in _PLANS or _PLANS[d][0] != sig:
            with open(os.path.join(d, "plans.json"), encoding="utf-8") as f:
                plans = json.load(f)
            with open(os.path.join(d, "dataset.json"), encoding="utf-8") as f:
                ds = json.load(f)
            wrong = _contract_breaches(plans, ds)
            if wrong:
                raise RuntimeError("%s: not the members' plans.json / dataset.json: %s" % (d, "; ".join(wrong)))
            pm = PlansManager(plans)
            cm = pm.get_configuration("3d_fullres")
            fn = _per_channel_resample(LABEL_CHANNELS)
            base = type(cm)
            cm.__class__ = type("LabelChannelAware" + base.__name__, (base,), {"resampling_fn_data": property(lambda _s: fn)})
            _PLANS[d] = (sig, pm, cm, ds)
        return _PLANS[d][1:]


def _save_f32(arr, ref_img, path):
    img = nib.Nifti1Image(np.asarray(arr).astype(np.float32), ref_img.affine, ref_img.header)
    img.set_data_dtype(np.float32)
    nib.save(img, path)


def _sitk_spacing_zyx(path):
    """The spacing nnU-Net's reader (SimpleITK) gives for this file, in (z, y, x). Header only."""
    import SimpleITK as sitk
    r = sitk.ImageFileReader()
    r.SetFileName(path)
    r.ReadImageInformation()
    return [float(v) for v in np.abs(list(r.GetSpacing())[::-1])]


# ------------------------------------------------------------------ nnU-Net preprocessing
def _preprocess_reference(f0, f1, mask_file):
    """The members' preprocessing as nnU-Net runs it (DefaultPreprocessor.run_case on the three files, ch1 resampled
    as a label): the definition. -> data [2, z, y, x] float32, mask [z, y, x] bool, properties."""
    pm, cm, ds = _plans()
    data, seg, props = cm.preprocessor_class(verbose=False).run_case([f0, f1], mask_file, pm, cm, ds)
    if data.shape[0] != 2 or seg.shape[1:] != data.shape[1:]:
        raise RuntimeError("preprocessed data %s, mask %s" % (data.shape, seg.shape))
    return data, seg[0] > 0, props


# ------------------------------------------------------------------ skimage's resize, computed in pieces
_PIECES = {"ok": None}            # None: not tried yet in this process


def _threads():
    return max(1, int(os.environ.get("ANEURYSM_ENS_THREADS", str(min(12, os.cpu_count() or 1)))))


def _resize_pieces(a, new_shape, order, pool, n):
    """skimage.transform.resize(a, new_shape, order, mode='edge', clip=True, anti_aliasing=False) of a float64 3-D
    array, bit for bit, with the work cut into n pieces for the threads of `pool`.
    resize = clip(scipy.ndimage.zoom(a, mode='nearest', grid_mode=True)) to the input's range, and zoom = pad 12 with
    the edge value + spline_filter1d along each axis (order 3; every line on its own, so the lines are split between
    threads) + zoom_shift, whose per-axis sampling positions depend on the output index only: a piece of the output
    is the same call on a smaller output array with that piece's first index as the shift along axis 0 (an integer
    added to an integer index before anything else: the same positions, the same weights, the same sums)."""
    from scipy import ndimage as ndi
    from scipy.ndimage import _nd_image, _ni_support
    a = np.ascontiguousarray(a, dtype=np.float64)
    new_shape = tuple(int(v) for v in new_shape)

    def cuts(size):
        k = max(1, min(n, size))
        b = [size * i // k for i in range(k + 1)]
        return [(b[i], b[i + 1]) for i in range(k)]

    if order > 1:
        f, npad = np.pad(a, 12, mode="edge"), 12
        for axis in range(3):
            other = 1 if axis == 0 else 0
            out = np.empty(f.shape, np.float64)

            def filt(b, f=f, out=out, axis=axis, other=other):
                sl = [slice(None)] * 3
                sl[other] = slice(*b)
                ndi.spline_filter1d(f[tuple(sl)], order, axis=axis, output=out[tuple(sl)], mode="nearest")
            list(pool.map(filt, cuts(f.shape[other])))
            f = out
    else:
        f, npad = a, 0
    zoom = np.ascontiguousarray(np.array(a.shape, np.float64) / np.array(new_shape, np.float64))
    mode = _ni_support._extend_mode_to_code("nearest")
    res = np.empty(new_shape, np.float64)

    def piece(b):
        _nd_image.zoom_shift(f, zoom, np.array([b[0], 0, 0], np.float64), res[b[0]:b[1]], order, mode, 0.0, npad, True)
    list(pool.map(piece, cuts(new_shape[0])))
    np.clip(res, a.min(), a.max(), out=res)
    return res


def _pieces_ok():
    """Whether _resize_pieces gives skimage's resize bit for bit with this scipy / skimage (it calls scipy's private
    zoom_shift): tried once per process on small volumes; False sends every resize back to skimage itself."""
    if _PIECES["ok"] is None:
        with _LOCK:
            if _PIECES["ok"] is None:
                try:
                    from concurrent.futures import ThreadPoolExecutor
                    from skimage.transform import resize
                    rng = np.random.RandomState(7)
                    ok = True
                    with ThreadPoolExecutor(3) as pool:
                        for shp, new in (((21, 40, 33), (25, 37, 33)), ((30, 24, 28), (26, 24, 31)), ((17, 19, 23), (17, 23, 20))):
                            for order in (3, 1):
                                a = rng.rand(*shp) if order == 3 else (rng.rand(*shp) > 0.6).astype(float)
                                ref = resize(a, new, order, mode="edge", clip=True, anti_aliasing=False)
                                ok = ok and np.array_equal(ref, _resize_pieces(a, new, order, pool, 3))
                    _PIECES["ok"] = bool(ok)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[ens] resize in pieces unavailable (%r): skimage's resize is used", exc)
                    _PIECES["ok"] = False
                if not _PIECES["ok"]:
                    logger.warning("[ens] resize in pieces does not reproduce skimage's resize here: skimage's is used")
    return _PIECES["ok"]


def _resize(a, new_shape, order, pool, n):
    """skimage's resize as nnU-Net calls it, in pieces where that is proven equal."""
    if n > 1 and _pieces_ok():
        return _resize_pieces(a, new_shape, order, pool, n)
    from skimage.transform import resize
    return resize(np.asarray(a, dtype=np.float64), new_shape, order, mode="edge", clip=True, anti_aliasing=False)


def _fast_ok(mask, spacing_zyx, target):
    """Whether _preprocess_fast covers this case: a 0/1 mask and no anisotropic (separate z) resampling."""
    from code_ai.inference import nnunet_predict  # noqa: F401  (puts the nnunetv2 fork on sys.path)
    from nnunetv2.preprocessing.resampling.default_resampling import get_do_separate_z
    if get_do_separate_z(spacing_zyx) or get_do_separate_z(target):
        return False
    mx = mask.max()
    return bool(mask.min() == 0 and (mx == 0 or mx == 1) and (mx == 0 or np.array_equal(mask == 1, mask != 0)))


def _preprocess_fast(ch0, ch1, mask, spacing_zyx):
    """The same arrays as _preprocess_reference, from the three volumes in memory (file voxel order x, y, z) without
    writing and reading them back, with the resizes run side by side and each in pieces (_resize; they release the
    GIL):
      - SimpleITK's array is the file's array with the axes reversed, its spacing the reversed header spacing
      - crop to nonzero: only the bounding box of 'any channel != 0' matters here (filling holes leaves a bounding
        box as it is; the -1 the crop writes into the mask is never > 0)
      - ch0: skimage resize, order 3, mode edge, on float64 (resample_data_or_seg, is_seg False)
      - ch1: batchgenerators resize_segmentation, order 1: per label, resize(label == c) >= 0.5 written in ascending
        label order (label 0 first writes zeros into zeros: skipped)
      - mask: a 0/1 mask ends up > 0 exactly where resize(mask == 1) >= 0.5 (label 1 is written last)
    Array-equal to the reference on the test cases (tests/pre_equal.py). Only for what _fast_ok accepts."""
    from concurrent.futures import ThreadPoolExecutor
    _, cm, _ = _plans()                 # first: it puts the nnunetv2 fork on sys.path
    from nnunetv2.preprocessing.resampling.default_resampling import compute_new_shape
    d0 = np.asarray(ch0, dtype=np.float32).transpose(2, 1, 0)
    d1 = np.asarray(ch1, dtype=np.float32).transpose(2, 1, 0)
    m = np.asarray(mask).transpose(2, 1, 0)
    if not (d0.shape == d1.shape == m.shape):
        raise RuntimeError("input shapes %s %s %s" % (d0.shape, d1.shape, m.shape))
    nz = (d0 != 0) | (d1 != 0)
    if not nz.any():
        raise RuntimeError("the input channels are all zero")
    bbox = []
    for ax in range(3):
        idx = np.where(nz.any(axis=tuple(a for a in range(3) if a != ax)))[0]
        bbox.append([int(idx.min()), int(idx.max()) + 1])
    props = dict(spacing=list(spacing_zyx), shape_before_cropping=d0.shape, bbox_used_for_cropping=bbox)
    sl = tuple(slice(a, b) for a, b in bbox)
    d0, d1, m = d0[sl], d1[sl], m[sl]
    props["shape_after_cropping_and_before_resampling"] = d0.shape
    new_shape = compute_new_shape(d0.shape, spacing_zyx, cm.spacing)
    if not np.any(np.array(d0.shape) != new_shape):
        return np.stack([d0, d1]), m == 1, props
    labels = [float(v) for v in np.unique(d1)]
    if labels and labels[0] == 0:
        labels = labels[1:]

    nt = _threads()

    # two pools: the jobs wait on their pieces, so the pieces must never queue behind the jobs
    with ThreadPoolExecutor(2 + len(labels)) as jobs, ThreadPoolExecutor(nt) as pool:
        def cubic():
            return _resize(d0.astype(float), new_shape, 3, pool, nt).astype(np.float32)

        def onehot(a, lab):
            return _resize((a == lab).astype(float), new_shape, 1, pool, max(1, nt // 3)) >= 0.5

        f_c = jobs.submit(cubic)
        f_m = jobs.submit(onehot, m, 1)
        f_l = [jobs.submit(onehot, d1, lab) for lab in labels]
        r0, rm, rl = f_c.result(), f_m.result(), [f.result() for f in f_l]
    r1 = np.zeros(tuple(new_shape), dtype=np.float32)
    for lab, hit in zip(labels, rl):
        r1[hit] = lab
    return np.stack([r0, r1]), rm, props


# ------------------------------------------------------------------ entry points
def predict(process_dir, brain, mask_file, out_file, header_from):
    """Write out_file = the ensemble's aneurysm probability on the MRA grid, stored as float32 (affine and the rest
    of the header from `header_from`, the file the single model takes its header from). Returns the timings.
    brain: Stage A brain mask on the MRA grid (bool). mask_file: the study's vessel (sliding-window mask)."""
    import gate_r3b as G
    t = time.time()
    mra = os.path.join(process_dir, "MRA_BRAIN.nii.gz")
    raw_img = nib.load(mra)
    raw = np.asanyarray(raw_img.dataobj).astype(np.float32)
    if raw.shape != brain.shape:
        raise RuntimeError("MRA %s vs brain mask %s" % (raw.shape, brain.shape))
    ch0 = custom_normalize_1(raw, mask=(np.asarray(brain) > 0).astype(np.uint8), new_min=0., new_max=0.5,
                             min_percentile=0.5, max_percentile=99.375, use_positive_only=True).astype(np.float32)
    del raw
    v16 = nib.load(os.path.join(process_dir, "Vessel_16.nii.gz"))
    if v16.shape[:3] == raw_img.shape[:3] and np.allclose(v16.affine, raw_img.affine, atol=1e-3):
        # = G.vessel4_on on the same grid, by a lookup table instead of sixteen passes over the volume
        lut = np.zeros(17, np.float32)
        for a, b in G.V16_TO_4.items():
            lut[a] = b
        v = np.rint(np.asanyarray(v16.dataobj)).astype(np.int16)
        ch1 = lut[np.where((v >= 0) & (v <= 16), v, 0)]
        del v
    else:
        ch1 = G.vessel4_on(v16, raw_img).astype(np.float32)
    mk = nib.load(mask_file)
    if mk.shape[:3] != raw_img.shape[:3] or not np.allclose(mk.affine, raw_img.affine, atol=1e-3):
        raise RuntimeError("vessel mask grid %s differs from the MRA %s" % (mk.shape, raw_img.shape))
    mask = np.asanyarray(mk.dataobj)
    T = {"inputs": round(time.time() - t, 2)}
    files = None
    if os.environ.get("ANEURYSM_ENS_KEEP_INPUTS", "0") == "1" or _mode() == "reference":
        d_in = os.path.join(process_dir, "Ens_Image")
        os.makedirs(d_in, exist_ok=True)
        files = (os.path.join(d_in, "DeepAneurysm_00001_0000.nii.gz"), os.path.join(d_in, "DeepAneurysm_00001_0001.nii.gz"),
                 mask_file)
        _save_f32(ch0, raw_img, files[0])
        _save_f32(ch1, raw_img, files[1])
    T.update(_run(ch0, ch1, mask, _sitk_spacing_zyx(mra), files, out_file, header_from,
                  scratch=os.path.join(process_dir, "Ens_Image")))
    logger.info("[ens] %s", T)
    return T


def predict_files(f0, f1, mask_file, out_file, header_from):
    """The ensemble on prepared inputs: f0 = brain-normalised MRA, f1 = 4-territory vessel label, mask_file = vessel
    mask (three NIfTI files on one grid) -> out_file. Returns the timings."""
    t = time.time()
    ch0, ch1, mask = (np.asanyarray(nib.load(f).dataobj) for f in (f0, f1, mask_file))
    T = {"inputs": round(time.time() - t, 2)}
    T.update(_run(ch0, ch1, mask, _sitk_spacing_zyx(f0), (f0, f1, mask_file), out_file, header_from))
    return T


def _mode():
    """ANEURYSM_ENS_PREPROCESS: fast (default; the reference where fast does not apply) | reference."""
    return "reference" if os.environ.get("ANEURYSM_ENS_PREPROCESS", "fast").strip().lower() == "reference" else "fast"


def _window(data, vessel_np):
    """Padded image and mask (torch, CPU), the slicer that undoes the padding, the window's patches that touch the
    mask, and each one's centre in the unpadded preprocessed volume (the patch prompt's coordinates)."""
    import torch
    from acvl_utils.cropping_and_padding.padding import pad_nd_image
    from code_ai.inference import nnunet_predict  # noqa: F401
    from code_ai.inference import nnunet_predict_3d as P3
    data_p, revert = pad_nd_image(torch.from_numpy(np.ascontiguousarray(data)), PATCH, "constant", {"value": 0}, True, None)
    mask_p, _ = pad_nd_image(torch.from_numpy(np.ascontiguousarray(vessel_np)), PATCH, "constant", {"value": 0}, True, None)
    if tuple(mask_p.shape) != tuple(data_p.shape[1:]):
        raise RuntimeError("padded mask %s vs image %s" % (tuple(mask_p.shape), tuple(data_p.shape)))
    pad_off = [int(s.start or 0) for s in revert[1:]]
    vessel = mask_p.numpy()
    keep = [sl for sl in P3.get_sliding_window_generator(tuple(data_p.shape[1:]), PATCH, STEP, verbose=False)
            if vessel[sl[1:]].any()]
    centers = [[(x.start + x.stop) // 2 - o for x, o in zip(sl[1:], pad_off)] for sl in keep]
    return data_p, mask_p, revert, keep, centers


def _run(ch0, ch1, mask, spacing_zyx, files, out_file, header_from, scratch=None):
    import torch
    from code_ai.inference import nnunet_predict  # noqa: F401  (puts the nnunetv2 fork on sys.path, as inference.py does)
    from code_ai.inference import nnunet_predict_3d as P3

    T = {}
    names = members()
    batch = int(os.environ.get("ANEURYSM_ENS_BATCH", "112"))
    device = torch.device("cuda", 0)
    pm, cm, _ = _plans()

    # ── nnU-Net preprocessing by the members' plans ───────────────────
    t = time.time()
    has_vessel = bool((np.asarray(mask) > 0).any())
    if _mode() == "fast" and _fast_ok(mask, spacing_zyx, cm.spacing):
        data, vessel_np, props = _preprocess_fast(ch0, ch1, mask, spacing_zyx)
        T["preprocess_by"] = "fast"
    else:
        if files is None:               # the reference reads files
            os.makedirs(scratch, exist_ok=True)
            ref = nib.load(header_from)
            files = (os.path.join(scratch, "DeepAneurysm_00001_0000.nii.gz"), os.path.join(scratch, "DeepAneurysm_00001_0001.nii.gz"),
                     os.path.join(scratch, "DeepAneurysm_00001_mask.nii.gz"))
            for a, f in zip((ch0, ch1, mask), files):
                _save_f32(a, ref, f)
        data, vessel_np, props = _preprocess_reference(*files)
        T["preprocess_by"] = "reference"
    del ch0, ch1, mask
    T["preprocess"] = round(time.time() - t, 2)

    # ── the window: the patches that touch the mask ───────────────────
    t = time.time()
    data_p, mask_p, revert, keep, centers = _window(data, vessel_np)
    T["window"] = round(time.time() - t, 2)
    T["patches"] = len(keep)

    # ── the patch prompt of every patch ───────────────────────────────
    t = time.time()
    v4p = np.rint(data[1]).astype(np.int16)             # ch1 after preprocessing, not padded: the prompt's frame
    feats, T["features_by"] = _features(v4p, centers, vessel_crop_frame(v4p), device)
    T["features"] = round(time.time() - t, 2)

    # ── every member on every batch; each member accumulated, divided and masked on its own, as the research ran
    #    them (one member per run): only the window and the patches are shared ─────────────────────────────
    shape = tuple(data_p.shape[1:])
    preds = np.zeros((len(names),) + tuple(data.shape[1:]), np.float32)
    if not keep:
        if has_vessel:
            # the study has a vessel and the resampling lost all of it: not a result to publish
            raise RuntimeError("the vessel mask has voxels, but none after the preprocessing")
        # No vessel at all, no patch: the probability is 0 everywhere. This is what the single model's sliding window
        # does with an empty vessel mask (nnunet_predict_3d: no patch is predicted), and the postprocess then fails a
        # study without a vessel. The research code would instead predict the whole volume without any mask (mutp
        # custom_predict replaces an empty mask by ones), which on the one such test case (TMMH 73564563, 2026-11-30)
        # produced 3064 candidates: not wanted here.
        logger.warning("[ens] the vessel mask is empty: no patch to predict, probability 0 everywhere")
    if keep:
        engines = _engines(names)
        t = time.time()
        try:
            with torch.inference_mode():
                for e in engines:
                    e.load()
                _verify(engines, device)
                T["engines_load"] = round(time.time() - t, 2)
                t = time.time()
                g = torch.from_numpy(P3.compute_gaussian(PATCH, sigma_scale=1. / 8)).half().to(device)
                acc = torch.zeros((len(engines),) + shape, dtype=torch.half, device=device)
                n_pred = torch.zeros(shape, dtype=torch.half, device=device)
                for i in range(0, len(keep), batch):
                    sls = keep[i:i + batch]
                    x = torch.cat([data_p[sl][None] for sl in sls], 0).to(device, non_blocking=False).contiguous()
                    pv = torch.from_numpy(feats[i:i + len(sls)]).to(device).contiguous()
                    p = torch.stack([e(x, pv)[:, 1] for e in engines])          # [member, patch, 16, 32, 32]
                    for j, sl in enumerate(sls):
                        acc[(slice(None),) + sl[1:]] += p[:, j] * g
                        n_pred[sl[1:]] += g
                acc = torch.where((n_pred > 0).unsqueeze(0), acc / n_pred.unsqueeze(0), acc)
                acc = acc * mask_p.to(device).to(acc.dtype)
                preds = acc[(slice(None),) + tuple(revert[1:])].float().cpu().numpy()
                del acc, n_pred, g, p
        finally:
            for e in engines:
                e.unload()
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        T["forward_accumulate"] = round(time.time() - t, 2)

    # ── each member back to the cropped MRA grid (nnunet_predict_3d.export_prediction_probabilities, the aneurysm
    #    class only), then their mean in float32, member after member (ws2040 ens_post.one_mean) ─────────────
    t = time.time()
    shp = tuple(int(v) for v in props["shape_after_cropping_and_before_resampling"])
    if T["preprocess_by"] == "fast":
        # = resampling_fn_probabilities (resize, order 1, on float64) where _fast_ok holds: no separate z
        back = [m.astype(np.float32) for m in preds]
        if tuple(preds.shape[1:]) != shp and keep:
            from concurrent.futures import ThreadPoolExecutor
            nt = _threads()
            with ThreadPoolExecutor(len(back)) as jobs, ThreadPoolExecutor(nt) as pool:
                back = list(jobs.map(lambda m: _resize(m.astype(float), shp, 1, pool, max(1, nt // 2)).astype(np.float32), back))
        elif tuple(preds.shape[1:]) != shp:
            back = [np.zeros(shp, np.float32) for _ in back]
    else:
        back = [cm.resampling_fn_probabilities(m[None].astype(np.float32), shp, cm.spacing, props["spacing"])[0] for m in preds]
    del preds
    pred = None
    for m in back:
        pred = m if pred is None else pred + m
    pred = (pred / len(back))[None]
    del back
    full = np.zeros((1,) + tuple(props["shape_before_cropping"]), dtype=np.float32)
    full[(slice(None),) + tuple(slice(a, b) for a, b in props["bbox_used_for_cropping"])] = pred
    full = full.transpose([0] + [i + 1 for i in pm.transpose_backward])[0]
    href = nib.load(header_from)
    arr = full.transpose((2, 1, 0)).astype(np.float32)
    if arr.shape != tuple(href.shape[:3]):
        raise RuntimeError("probability %s vs the MRA grid %s" % (arr.shape, href.shape))
    # Nothing is published that is not a probability map: a NaN or an infinity (from the image, from an FP16 engine)
    # raises here, and the caller's policy for a failed ensemble applies. min / max carry a NaN through. The float16
    # accumulation can leave a hair above 1.
    lo, hi = float(arr.min()), float(arr.max())
    if not (np.isfinite(lo) and np.isfinite(hi) and lo >= -1e-3 and hi <= 1.01):
        raise RuntimeError("the ensemble's output is not a probability map (min %r, max %r)" % (lo, hi))
    # Stored as float32 whatever the MRA's own type is: with the MRA's header as it comes (int16, or uint8), nibabel
    # would scale the probabilities into integers, and the thresholds are strict.
    hdr = href.header.copy()
    hdr.set_data_dtype(np.float32)
    hdr.set_slope_inter(1, 0)
    tmp = out_file[:-len(".nii.gz")] + ".ens_partial.nii.gz"
    nib.save(nib.nifti1.Nifti1Image(arr, href.affine, header=hdr), tmp)
    os.replace(tmp, out_file)
    T["export"] = round(time.time() - t, 2)
    T["members"] = "+".join(names)
    T["max_prob"] = round(float(arr.max()), 4)
    return T
