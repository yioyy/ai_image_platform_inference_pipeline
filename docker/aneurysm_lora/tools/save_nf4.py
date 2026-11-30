#!/usr/bin/env python3
"""Load Qwen3.5-9B exactly as the judge does (bitsandbytes NF4, double quant, bf16 compute) and save the quantized
weights (bitsandbytes 4-bit serialization), so the service can load ~6 GB instead of quantizing 19 GB at every start.
    python save_nf4.py SRC_MODEL_DIR DST_DIR
The saved copy must give the same scores (check_panels_scores.py with LORA_MODEL_DIR=DST_DIR)."""
import os
import shutil
import sys
import time

sys.path.insert(0, "/app/aneurysm_lora")
import judge as J  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
if os.path.exists(dst):
    raise SystemExit("!! %s exists" % dst)
t = time.time()
model, proc, arch = J.load_base(src)
print("loaded %.1f s" % (time.time() - t), flush=True)
tmp = dst + ".part"
model.save_pretrained(tmp, safe_serialization=True)
proc.save_pretrained(tmp)
for f in ("chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json", "tokenizer_config.json",
          "tokenizer.json", "vocab.json", "merges.txt"):
    if os.path.exists(os.path.join(src, f)) and not os.path.exists(os.path.join(tmp, f)):
        shutil.copy(os.path.join(src, f), tmp)
os.replace(tmp, dst)
sz = sum(os.path.getsize(os.path.join(dst, f)) for f in os.listdir(dst)) / 1e9
print("SAVED %s %.2f GB in %.1f s" % (dst, sz, time.time() - t), flush=True)
