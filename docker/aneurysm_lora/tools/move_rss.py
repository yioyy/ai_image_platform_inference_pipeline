#!/usr/bin/env python3
"""Park leak check: RSS of the process after each GPU->CPU->GPU round, without and with malloc_trim(0) after each move.
    python move_rss.py ROUNDS"""
import ctypes
import os
import sys
import time

import psutil
import torch

sys.path.insert(0, "/app/aneurysm_lora")
import judge as J  # noqa: E402

rounds = int(sys.argv[1])
libc = ctypes.CDLL("libc.so.6")
proc = psutil.Process()
rss = lambda: proc.memory_info().rss / 1e9  # noqa: E731
jd = J.Judge(os.environ["LORA_MODEL_DIR"], dict(x.split("=", 1) for x in os.environ["LORA_ADAPTERS"].split(",")))
jd.load()
print("after load: RSS %.1f GB" % rss(), flush=True)
for trim in (False, True):
    for r in range(rounds):
        t = time.time()
        jd.park()
        if trim:
            libc.malloc_trim(0)
        a = rss()
        jd.to_gpu()
        if trim:
            libc.malloc_trim(0)
        print("trim=%s round %d: parked RSS %.1f GB, back on GPU RSS %.1f GB (%.1f s)" % (trim, r + 1, a, rss(), time.time() - t), flush=True)
print("MOVE_RSS_DONE", flush=True)
