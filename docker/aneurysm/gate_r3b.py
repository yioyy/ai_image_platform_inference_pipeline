"""R3b aneurysm gate (2026-11-19 decision, deployed as ANEURYSM_PIPELINE=r3b):

  brain range   Stage A brain mask dilated 3 mm in-plane, then grown 10 mm downward (never upward), clipped at
                min(SynthSeg bottom, brain-mask bottom) + 0
  gate vessel   third vessel model, brain-normalised input (Dataset141, fold 0, checkpoint_final), whole volume,
                probability x brain range -> > 0.1 -> seeds from the original brain mask -> no brain-bottom cut
  lower line    SynthSeg bottom + 0 when SynthSeg is complete (the C.5 'trusted' test, or its bottom within the scan's
                lowest 3 slices), else the brain-mask bottom + 0; aneurysm probability below the line is set to 0
                (no whole-lesion drop: C.5 v4 is not applied)
  LoRA          g5+g9 judge on the reported top-4 lesions (aneurysm_lora service): 4 fold models, >= 3 votes removes
  thresholds    one threshold per vessel territory of the lesion (ICA / MCA / ACA / posterior, strict >), territory =
                the 4-label vessel (from Vessel16 of the displayed vessel) covering most of the lesion, dilating until
                one is reached

Everything is the evaluation code (ws2040 aiaa_fpfn: nr_pipeline.new_range, syncomp.case_info/shape_a, v3eval.normalize,
evo_prep line, perloc_20261126/loc_assign.one, evo_eval 'top4' order) moved into the pipeline. Arrays are native
orientation unless named *_cnn.
"""
import numpy as np
import nibabel as nib
from scipy import ndimage

TERRITORIES = ("ICA", "MCA", "ACA", "posterior")
V16_TO_4 = {1: 1, 3: 1, 8: 1, 9: 1, 2: 2, 4: 2, 5: 3, 6: 3, 7: 3, 10: 4, 11: 4, 12: 4, 13: 4, 14: 4, 15: 4, 16: 4}
K3 = np.ones((3, 3, 3), dtype=bool)


def parse_thresholds(text):
    """'ICA:0.87,MCA:0.85,ACA:0.66,posterior:0.81' -> dict; all four required."""
    th = {}
    for part in text.split(","):
        k, v = part.split(":")
        th[k.strip()] = float(v)
    missing = [t for t in TERRITORIES if t not in th]
    if missing:
        raise ValueError("thresholds missing for %s" % missing)
    return th


# ------------------------------------------------------------------ S/I lines
def orient(a, ax, sign):
    """native -> oriented (S/I axis last, index 0 = inferior)."""
    b = np.moveaxis(a, ax, -1)
    return b if sign > 0 else b[..., ::-1]


def unorient(b, ax, sign):
    if sign < 0:
        b = b[..., ::-1]
    return np.moveaxis(b, -1, ax)


def lines(brain, syn, affine, zooms, resolve_si_axis, synthseg_bottom_trusted):
    """Bottom lines in oriented slice index (0 = scan's lowest slice).
    syn may be None (SynthSeg failed): both lines fall back to the brain-mask bottom."""
    ax, sign = resolve_si_axis(affine)
    n = brain.shape[ax]
    other = tuple(a for a in range(3) if a != ax)
    o = (lambda i: int(i)) if sign > 0 else (lambda i: int(n - 1 - i))
    bi = np.where((brain > 0).sum(axis=other) > 0)[0]
    if len(bi) == 0:
        raise RuntimeError("empty brain mask")
    ai_o = o(bi.min() if sign > 0 else bi.max())
    info = dict(si_axis=int(ax), si_sign=int(sign), n_slices=int(n), ai_bottom=ai_o, syn_bottom=None, trusted=None)
    si = np.where((syn > 0).sum(axis=other) > 0)[0] if syn is not None else []
    if syn is None or len(si) == 0:
        info.update(base=ai_o, line=ai_o, line_by="brain_mask", reason="no synthseg")
        return info
    syn_edge = int(si.min()) if sign > 0 else int(si.max())
    trusted = bool(synthseg_bottom_trusted(syn, ax, sign, syn_edge, zooms)[0])
    syn_o = o(syn_edge)
    complete = trusted or syn_o <= 3
    info.update(syn_bottom=syn_o, trusted=trusted, complete=bool(complete), base=min(syn_o, ai_o),
                line=syn_o if complete else ai_o, line_by="synthseg" if complete else "brain_mask")
    return info


def new_range(brain, zooms, ax, sign, base):
    """= nr_pipeline.new_range: 3 mm in-plane dilation, then down 10 mm, oriented slices >= base kept."""
    zooms = np.asarray(zooms, float)
    sp = np.array(list(np.delete(zooms, ax)) + [zooms[ax]])
    bo = orient(brain > 0, ax, sign)
    side = ndimage.distance_transform_edt(~bo, sampling=[sp[0], sp[1], 1e6]) <= 3 + 1e-6
    zr = np.arange(bo.shape[-1])[None, None, :]
    big = 10 ** 7
    w = np.where(side, zr, big)
    nb = np.minimum.accumulate(w[..., ::-1], axis=-1)[..., ::-1]
    reg = (nb < big) & ((nb - zr) * sp[2] <= 10 + 1e-6) & (zr >= base)
    return unorient(reg, ax, sign)


def cut_below(a, ax, sign, line):
    """Copy of a with every oriented slice below `line` set to 0."""
    b = orient(np.array(a), ax, sign).copy()
    b[..., :line] = 0
    return np.ascontiguousarray(unorient(b, ax, sign))


# ------------------------------------------------------------------ brain-normalised input (v3eval.normalize)
def brain_normalise(raw, brain):
    a = np.asarray(raw).astype(np.float32)
    b = np.asarray(brain) > 0
    pos = a[b]
    pos = pos[pos > 0]
    lo, hi = np.percentile(pos, 0.5), np.percentile(pos, 99.5)
    x = (0. + (a - lo) / (hi - lo) * (0.5 - 0.)).astype(np.float32)
    x[a == 0] = 0
    x[(a != 0) & (x == 0)] = np.float32(1e-6)
    return x


# ------------------------------------------------------------------ territory (loc_assign.one)
def vessel4_on(v16_img, ref_img):
    """Vessel16 -> 4 territories, on ref's voxel grid: the array as is when the grids are the same (shape and affine),
    otherwise nearest-neighbour onto ref by the two affines (a pure flip / axis swap comes out exact, as
    loc_assign.load_v4's reorientation)."""
    v = np.rint(np.asanyarray(v16_img.dataobj)).astype(np.int16)
    if v.shape != ref_img.shape[:3] or not np.allclose(v16_img.affine, ref_img.affine, atol=1e-3):
        M = np.linalg.inv(v16_img.affine) @ ref_img.affine
        ijk = np.indices(ref_img.shape[:3]).reshape(3, -1).astype(np.float64)
        s = M[:3, :3] @ ijk + M[:3, 3:]
        v = ndimage.map_coordinates(v, s, order=0, cval=0).reshape(ref_img.shape[:3]).astype(np.int16)
    v4 = np.zeros(v.shape, np.int16)
    for a, b in V16_TO_4.items():
        v4[v == a] = b
    return v4


def territory(lab, k, v4):
    """1 ICA / 2 MCA / 3 ACA / 4 posterior of lesion k: most covered 4-label value, dilating until one is reached."""
    objs = ndimage.find_objects((lab == k).astype(np.int8))       # int: newer scipy refuses a bool array
    if not objs or objs[0] is None:
        raise RuntimeError("lesion %d empty" % k)
    sl = objs[0]
    m = lab[sl] == k
    vals = v4[sl][m]
    vals = vals[(vals >= 1) & (vals <= 4)]
    it = 0
    if vals.size == 0:
        pad = 12
        while vals.size == 0 and pad <= 400:
            bb = tuple(slice(max(s.start - pad, 0), min(s.stop + pad, d)) for s, d in zip(sl, lab.shape))
            mm = lab[bb] == k
            vv = v4[bb]
            vv = np.where((vv >= 1) & (vv <= 4), vv, 0)
            it = 0
            d = mm.copy()
            while it < pad - 1:
                d = ndimage.binary_dilation(d, structure=K3)
                it += 1
                hit = vv[d]
                hit = hit[hit > 0]
                if hit.size:
                    vals = hit
                    break
            pad *= 2
    if vals.size == 0:
        return None, it
    c = np.bincount(vals, minlength=5)[1:5]
    return int(np.argmax(c)) + 1, it
