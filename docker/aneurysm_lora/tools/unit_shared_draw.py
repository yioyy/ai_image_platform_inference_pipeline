#!/usr/bin/env python3
"""The shared-memory drawing path (server, LORA_PANEL_WORKERS > 1) must give the same PNG as Case.draw and as the
evaluation: 3 valref cases, every panel the evaluation drew for them.  python unit_shared_draw.py VALREF OUT"""
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import shared_memory

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "/app/aneurysm_lora")
import panel as PN  # noqa: E402

def main():
    VAL, OUT = sys.argv[1:3]
    os.makedirs(OUT, exist_ok=True)
    FONT = os.environ["LORA_FONT"]
    M = pd.read_csv(os.path.join(VAL, "clusters_with_votes.csv"), dtype={"gt_hit": str, "code": str})
    M = M[M.code.notna()]
    n = same_a = same_e = 0
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as ex:
        for case in sorted(M.case.unique())[:3]:
            d = os.path.join(VAL, "cases", case)
            c = PN.Case(os.path.join(d, "image.nii.gz"), os.path.join(d, "cand.nii.gz"), os.path.join(d, "vessel_nr.nii.gz"),
                        os.path.join(d, "v16.nii.gz"))
            shm = shared_memory.SharedMemory(create=True, size=c.img.nbytes)
            np.ndarray(c.img.shape, dtype=c.img.dtype, buffer=shm.buf)[...] = c.img
            futs = []
            for r in M[M.case == case].itertuples():
                t = c.title(int(r.k), r.val, r.Pred_mean, r.Pred_diameter)
                c.draw(int(r.k), t, os.path.join(OUT, r.code + "_a.png"), FONT)
                job = dict(shm=shm.name, shape=list(c.img.shape), dtype=str(c.img.dtype),
                           idx=np.argwhere(c.cand == int(r.k)).astype(np.int32), label=int(r.k), title=t,
                           sp=[float(v) for v in c.sp], vmin=c.vmin, vmax=c.vmax, png=os.path.join(OUT, r.code + "_b.png"), font=FONT)
                futs.append((r.code, ex.submit(PN.draw_shared, job)))
            for code, f in futs:
                f.result()
                a = np.asarray(Image.open(os.path.join(OUT, code + "_a.png")).convert("RGB"))
                b = np.asarray(Image.open(os.path.join(OUT, code + "_b.png")).convert("RGB"))
                e = np.asarray(Image.open(os.path.join(VAL, "panels", code + ".png")).convert("RGB"))
                n += 1
                same_a += bool((a == b).all())
                same_e += bool((b == e).all())
            shm.close()
            shm.unlink()
    print("SHARED_DRAW panels %d: shared == Case.draw %d, shared == evaluation %d" % (n, same_a, same_e))


if __name__ == "__main__":
    main()
