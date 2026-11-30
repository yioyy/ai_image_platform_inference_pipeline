"""Judge panels for the g5+g9 LoRA (11-19 round O5g9_ax9_exp2w), drawn exactly as the panels it was trained and evaluated on.

Ported from the research code without changing any computation (only file paths and the CSV round trip were removed):
  title numbers  ws2040 aiaa_fpfn/evo_tools/t519/t519_mutp_cands.py one_case  (+ g5fp/tools/post_fp.py near_vessel)
  layout         g5lora_ws/aug/g5lora/tools/aug_render2.py render_ax9            (ax9: 9 axial slices + full views)
  window / box   aug_render.window, render_ax9_519.one_case half_mm, save = 1200x900 LANCZOS
The research pipeline wrote the title numbers to a CSV and read them back as text; here every number goes through str()
the same way (csv.DictWriter writes str(value)), so the title text is identical.

All volumes are put on the canonical (RAS) grid of the MRA image, as the research code does.
"""
import os

import nibabel as nib
import numpy as np
from scipy import ndimage

K26 = np.ones((3, 3, 3), bool)
V16_NAME = {1: "ICA", 3: "ICA", 8: "ICA(Pcom)", 9: "ICA(Pcom)", 2: "MCA", 4: "MCA", 5: "ACA", 6: "ACA", 7: "ACA",
            10: "PCA", 11: "PCA", 12: "BA(SCA)", 13: "BA(SCA)", 14: "BA", 15: "VA", 16: "VA"}
HALF = 4


def canon(p):
    return nib.as_closest_canonical(nib.load(str(p)) if not isinstance(p, nib.Nifti1Image) else p)


def onto(src, ref):
    """src (nibabel) onto the grid of ref, nearest neighbour (post_fp.onto)."""
    a = np.asanyarray(src.dataobj)
    if src.shape[:3] == ref.shape[:3] and np.allclose(src.affine, ref.affine, atol=1e-3):
        return a
    M = np.linalg.inv(src.affine) @ ref.affine
    ijk = np.indices(ref.shape[:3]).reshape(3, -1).astype(np.float32)
    s = M[:3, :3].astype(np.float32) @ ijk + M[:3, 3:].astype(np.float32)
    return ndimage.map_coordinates(a, s, order=0, cval=0).reshape(ref.shape[:3])


def near_vessel(m, v16, sp, max_mm=10.0):
    """Most frequent Vessel16 class within 2 voxels of the candidate, else the nearest within 10 mm, else ''."""
    vals = v16[ndimage.binary_dilation(m, K26, iterations=2)]
    vals = vals[vals > 0]
    if vals.size:
        return V16_NAME.get(int(np.bincount(vals).argmax()), "?")
    idx = np.argwhere(m)
    pad = np.ceil(max_mm / sp).astype(int)
    lo, hi = np.maximum(idx.min(0) - pad, 0), np.minimum(idx.max(0) + pad + 1, m.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    vc = v16[sl]
    if not (vc > 0).any():
        return ""
    d, ind = ndimage.distance_transform_edt(vc == 0, sampling=sp, return_indices=True)
    mc = m[sl]
    j = np.argmin(np.where(mc, d, np.inf))
    if d.flat[j] > max_mm:
        return ""
    p = tuple(ind[(slice(None),) + np.unravel_index(j, mc.shape)])
    return V16_NAME.get(int(vc[p]), "?") + "（%.0f mm）" % d.flat[j]


def window(img, ves):
    """Display window: upper = p95 inside the vessel mask (no vessel: p99.8 of the image), lower = p1 of positive voxels."""
    pos = img[img > 0]
    vmax = float(np.percentile(img[ves], 95)) if ves.any() else float(np.percentile(img, 99.8))
    vmin = float(np.percentile(pos, 1)) if pos.size else 0.0
    return vmin, vmax


def dilate2(m):
    """= ndimage.binary_dilation(m, K26, iterations=2) on the whole volume, computed on the mask's bounding box + 3:
    two 26-neighbour steps cannot leave it, and at the volume edge the box stops where the volume does (border 0 in
    both), so the result is the same voxel for voxel."""
    out = np.zeros(m.shape, bool)
    if not m.any():
        return out
    sl = []
    for a in range(m.ndim):
        nz = np.where(m.any(axis=tuple(b for b in range(m.ndim) if b != a)))[0]
        sl.append(slice(max(int(nz[0]) - 3, 0), min(int(nz[-1]) + 4, m.shape[a])))
    sl = tuple(sl)
    out[sl] = ndimage.binary_dilation(m[sl], K26, iterations=2)
    return out


class Case:
    """One study on the canonical image grid: image, candidate label map, vessel mask (the mask the probability was
    multiplied by), Vessel16 (title: nearby vessel)."""

    def __init__(self, image, cand, vessel, vessel16=None):
        self.imn = canon(image)
        self.img = np.asanyarray(self.imn.dataobj).astype(np.float32)
        self.cand = onto(canon(cand), self.imn).astype(np.int16)
        self.ves = onto(canon(vessel), self.imn) > 0
        if vessel16 is not None and os.path.exists(str(vessel16)):
            self.v16 = onto(canon(vessel16), self.imn).astype(np.int16)
        else:
            self.v16 = np.zeros(self.img.shape, np.int16)
        self.sp = np.array(self.imn.header.get_zooms()[:3], float)
        img, ves = self.img, self.ves
        pos = img[img > 0]
        self.ves_med = float(np.median(img[ves])) if ves.any() else float("nan")
        self.par_med = float(np.median(img[(img > np.percentile(pos, 30)) & ~dilate2(ves)]))
        self.vmin, self.vmax = window(img, ves)

    def title(self, k, prob_max, prob_mean, diameter):
        """Title numbers of candidate k as the text the research panels printed (t519_mutp_cands.one_case)."""
        img, ves, sp = self.img, self.ves, self.sp
        m = self.cand == k
        if not m.any():
            raise RuntimeError("candidate %d is empty on the label map" % k)
        idx = np.argwhere(m)
        lo, hi = np.maximum(idx.min(0) - 40, 0), np.minimum(idx.max(0) + 41, m.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        dv = 0.0 if (m & ves).any() else (float(ndimage.distance_transform_edt(~ves[sl], sampling=sp)[m[sl]].min())
                                         if ves[sl].any() else float("nan"))
        lv = img[m]
        rec = dict(prob_max=round(float(prob_max), 4), prob_mean=round(float(prob_mean), 4), diameter=round(float(diameter), 1),
                   n_vox=int(m.sum()), in_vessel=round(float((m & ves).sum() / m.sum()), 2), dist_vessel_mm=round(dv, 1),
                   near_vessel=near_vessel(m, self.v16, sp),
                   rel_bright=round(float((lv.mean() - self.par_med) / (self.ves_med - self.par_med)), 2),
                   z=int(round(idx[:, 2].mean())) + 1, nz=img.shape[2])
        return {key: str(v) for key, v in rec.items()}          # = csv.DictWriter -> csv.DictReader round trip

    def draw(self, k, title, png, font):
        """ax9 panel of candidate k -> png (1200x900 RGB), as render_ax9_519.one_case + aug_render2.render_ax9 + save."""
        draw_panel(self.img, self.cand, self.sp, k, title, png, font, self.vmin, self.vmax)


def draw_panel(img, cand, sp, k, title, png, font, vmin, vmax):
    """The drawing of Case.draw, for the main process and for the shared-memory workers alike."""
    m = cand == k
    idx = np.argwhere(m)
    c0 = idx.mean(0)
    cc = idx * sp
    ev = np.sort(np.linalg.eigvalsh(np.cov((cc - cc.mean(0)).T)))[::-1] if len(idx) >= 3 else [0]
    half_mm = float(np.clip(0.8 * max(4 * np.sqrt(max(ev[0], 0)), 5.0) + 10, 15, 35))
    hv = np.ceil(half_mm / sp).astype(int)
    tmp = str(png) + ".fig.png"
    render_ax9(img, cand, None, sp, title, k, tmp, dict(c=c0, cs=c0, hv=hv, vmin=vmin, vmax=vmax), font)
    from PIL import Image
    part = str(png) + ".part.png"
    Image.open(tmp).convert("RGB").resize((1200, 900), Image.LANCZOS).save(part)
    os.replace(part, str(png))
    os.unlink(tmp)


def draw_shared(job):
    """Worker: the image comes from shared memory (read once by the main process), the candidate as voxel indices;
    title, window and spacing were computed in the main process. Returns the label."""
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=job["shm"])
    try:
        img = np.ndarray(tuple(job["shape"]), dtype=np.dtype(job["dtype"]), buffer=shm.buf)
        cand = np.zeros(img.shape, np.int16)
        cand[tuple(job["idx"].T)] = job["label"]
        draw_panel(img, cand, np.asarray(job["sp"], float), job["label"], job["title"], job["png"], job["font"],
                   job["vmin"], job["vmax"])
        del img
    finally:
        shm.close()
    return job["label"]


def render_ax9(img, cand, ves, sp, r, k, code_out, P, font):
    """aug_render2.render_ax9, unchanged except the font path argument."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Rectangle
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    vmin, vmax = P["vmin"], P["vmax"]
    c, cs, hv = P["c"], P["cs"], P["hv"]
    m = cand == k
    idx = np.argwhere(m)
    zmed = int(np.median(idx[:, 2]))
    nz = img.shape[2]
    names = {"ax": "軸狀", "cor": "冠狀", "sag": "矢狀"}
    axes_of = {"ax": (0, 1), "cor": (0, 2), "sag": (1, 2)}

    def crop_ax(vol, z):
        sx = [slice(max(0, int(c[a] - hv[a])), min(vol.shape[a], int(c[a] + hv[a]) + 1)) for a in range(2)]
        return np.flipud(vol[sx[0], sx[1], z].T)[:, ::-1]

    def full(vol, v):
        i, j = int(round(cs[0])), int(round(cs[1]))
        s = vol[:, :, zmed] if v == "ax" else (vol[:, j, :] if v == "cor" else vol[i, :, :])
        return np.flipud(s.T)[:, ::-1]

    def show(a, im2, v, conts, title, vmx):
        a0, a1 = axes_of[v]
        h, w = im2.shape
        e = [0, w * sp[a0], 0, h * sp[a1]]
        a.imshow(im2, cmap="gray", vmin=vmin, vmax=vmx, extent=e, interpolation="nearest")
        for mk, color, lw in conts:
            if mk.any() and not mk.all():
                a.contour(np.flipud(mk), levels=[0.5], colors=color, linewidths=lw, extent=e)
        a.set_xlim(e[0], e[1]); a.set_ylim(e[2], e[3])
        a.set_title(title, fontsize=13)
        a.set_xticks([]); a.set_yticks([])

    M = m.astype(np.uint8)
    fig, ax = plt.subplots(3, 4, figsize=(20, 15))
    offs = [[4, 3, 2], [1, 0, -1], [-2, -3, -4]]
    for rr in range(3):
        for col in range(3):
            dz = offs[rr][col]
            z = zmed + dz
            a = ax[rr, col]
            where = "中位數" if dz == 0 else "%+d" % dz
            if not 0 <= z < nz:
                a.set_facecolor("white"); a.set_xticks([]); a.set_yticks([])
                a.set_title("軸狀（%s）超出掃描範圍" % where, fontsize=13)
                continue
            show(a, crop_ax(img, z), "ax", [(crop_ax(M, z), "red", 1.2)], "軸狀 第 %d 張（%s，%+.1f mm）" % (z + 1, where, dz * sp[2]), vmax)
    hbox = hv.copy()
    hbox[2] = HALF
    cc = np.array([c[0], c[1], zmed], float)
    for rr, v in enumerate(("ax", "cor", "sag")):
        a0, a1 = axes_of[v]
        fa = ax[rr, 3]
        show(fa, full(img, v), v, [], "全視野%s（紅框＝放大範圍）" % names[v], vmax)
        fa.add_patch(Rectangle(((img.shape[a0] - 1 - (cc[a0] + hbox[a0])) * sp[a0], (cc[a1] - hbox[a1]) * sp[a1]),
                               2 * hbox[a0] * sp[a0], 2 * hbox[a1] * sp[a1], fill=False, ec="red", lw=1.4))
    fig.suptitle("附近血管 %s、直徑 %s mm、機率 %s｜在血管 mask 內 %.0f%%、離血管 %s mm｜亮度（腦=0、血管=1）%s｜z 第 %s/%s 張（下→上）"
                 % (r["near_vessel"] or "（10 mm 內沒有）", r["diameter"], r["prob_max"], 100 * float(r["in_vessel"]),
                    r["dist_vessel_mm"], r["rel_bright"], r["z"], r["nz"]), fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(code_out, dpi=80)
    plt.close(fig)
