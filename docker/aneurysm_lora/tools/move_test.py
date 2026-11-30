#!/usr/bin/env python3
"""Park the judge on the CPU between cases: time GPU->CPU and CPU->GPU moves of the loaded model (NF4 base + 4
adapters) and check the scores after each round trip are the same as before the first move.
    python move_test.py PANEL_DIR N_PANELS ROUNDS"""
import os
import sys
import time

import torch

sys.path.insert(0, "/app/aneurysm_lora")
import judge as J  # noqa: E402

pdir, n, rounds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
pngs = sorted(os.path.join(pdir, f) for f in os.listdir(pdir) if f.endswith(".png") and not f.endswith(".part.png"))[:n]
jd = J.Judge(os.environ["LORA_MODEL_DIR"], dict(x.split("=", 1) for x in os.environ["LORA_ADAPTERS"].split(",")),
             share_vision=True)
t = time.time()
jd.load()
print("LOAD %.1f s %s" % (time.time() - t, jd.load_sec), flush=True)
ref = [jd.score_png(p) for p in pngs]
gb = lambda: torch.cuda.memory_allocated() / 1e9  # noqa: E731
for r in range(rounds):
    torch.cuda.synchronize()
    t = time.time()
    jd.model.to("cpu")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    t_cpu = time.time() - t
    v_cpu = gb()
    t = time.time()
    jd.model.to("cuda:0")
    torch.cuda.synchronize()
    t_gpu = time.time() - t
    sc = [jd.score_png(p) for p in pngs]
    same = sc == ref
    print("ROUND %d: to CPU %.2f s (VRAM left %.2f GB) | to GPU %.2f s (VRAM %.2f GB) | scores same: %s" % (
        r + 1, t_cpu, v_cpu, t_gpu, gb(), same), flush=True)
    if not same:
        print("  ref", ref, "\n  now", sc, flush=True)
print("MOVE_DONE", flush=True)
