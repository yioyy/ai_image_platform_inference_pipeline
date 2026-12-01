"""g5+g9 LoRA judge: Qwen3.5-9B (bitsandbytes NF4) + the four fold adapters of the 11-19 round (O5g9_ax9_exp2w f0-f3,
epoch 3). A candidate is removed when at least VOTE of the four fold models score it above THR.

Loading and scoring are the research code's (vlm_zs/zs_run.load '4bit', lora_train.Scorer, score_lora_run.py):
  score = logit('是') - logit('否') from the last hidden state in float32, rounded to 4 decimals.
The four adapters are loaded into one PeftModel and switched with set_adapter: only the active adapter takes part in a
forward pass, so each fold scores exactly as when it was loaded alone.

share_vision=True runs the vision tower once per panel and reuses its output for the four adapters (the adapters only
touch language-model layers, so the result is the same); it is checked against the plain path before use.
"""
import copy
import json
import os
import threading
import time

import torch
from PIL import Image

PROMPT = ("這是 TOF-MRA 腦動脈瘤 AI 模型報出來的一個候選病灶。三列＝軸狀／冠狀／矢狀；"
          "四欄＝原始切面｜疊圖（紅＝這顆 AI 病灶、綠＝血管 mask）｜±6 mm slab MIP｜全視野（紅框＝放大範圍）。"
          "它是不是「明顯不是動脈瘤」的偽陽性，例如出血等腦實質 T1 高訊號、靜脈竇、海綿竇、鞍區腫塊、骨髓、掃描邊緣？"
          "只回答一個字：是 或 否。")
ANSWER_PREFIX = {"Gemma3ForConditionalGeneration": "<unused94>thought\n<unused95>"}
THR = 2.0265          # lora519/report/oof5g9/oof_thresholds.csv: epoch 3, rule q0.5 (pooled 4-fold OOF); score > THR = kill vote
VOTE = 3
FOLDS = ("f0", "f1", "f2", "f3")


def release_cpu_memory():
    """Give freed heap back to the OS. Each park copies 8.5 GB to the CPU, from whichever thread runs it (a new one
    per request); glibc keeps what is freed in that thread's arena, and the service grew 4.25 GB per case until the
    OOM killer stopped it (david, 2026-11-30). malloc_trim(0) returns the free memory of every arena; the image also
    sets MALLOC_ARENA_MAX=2."""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001  (not glibc: nothing to do)
        pass


def load_base(model_dir):
    """= zs_run.load(model_dir, '4bit'): every linear layer NF4 (vision too), bf16 compute, double quant."""
    import transformers
    from transformers import AutoConfig, AutoProcessor, BitsAndBytesConfig
    cfg = AutoConfig.from_pretrained(model_dir)
    arch = (cfg.architectures or [""])[0]
    cls = getattr(transformers, arch, None) or transformers.AutoModelForImageTextToText
    kw = dict(dtype=torch.bfloat16, device_map="cuda:0")
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
                                                   llm_int8_skip_modules=None)
    model = cls.from_pretrained(model_dir, **kw).eval()
    return model, AutoProcessor.from_pretrained(model_dir), arch


class Judge:
    def __init__(self, model_dir, adapter_dirs, share_vision=False):
        self.model_dir, self.adapter_dirs, self.share_vision = model_dir, dict(adapter_dirs), share_vision
        self.model = None
        self.on_gpu = False
        self.lock = threading.Lock()
        self.load_sec = None

    # ------------------------------------------------------------------ load / unload
    def load(self):
        if self.model is not None:
            return 0.0
        from peft import PeftModel
        t0 = time.time()
        base, proc, arch = load_base(self.model_dir)
        t_base = time.time() - t0
        names = list(self.adapter_dirs)
        model = PeftModel.from_pretrained(base, self.adapter_dirs[names[0]], adapter_name=names[0])
        for n in names[1:]:
            model.load_adapter(self.adapter_dirs[n], adapter_name=n)
        model.eval()
        self.model, self.proc, self.arch = model, proc, arch
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        self.text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                             enable_thinking=False) + ANSWER_PREFIX.get(arch, "")
        tok = proc.tokenizer
        ids = [tok.encode(w, add_special_tokens=False) for w in ("是", "否")]
        assert all(len(i) == 1 for i in ids), "是／否 are not single tokens: %s" % ids
        self.ids = [i[0] for i in ids]
        self.cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
        self._wrap_vision()
        self.on_gpu = True
        torch.cuda.synchronize()
        self.load_sec = dict(base=round(t_base, 1), total=round(time.time() - t0, 1),
                             vram_gb=round(torch.cuda.memory_allocated() / 1e9, 2))
        return self.load_sec["total"]

    def unload(self):
        if self.model is None:
            return
        self.model = None
        self.on_gpu = False
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------ park on the CPU between cases
    # Measured on david (3090, PCIe 4.0 x16, 2026-11-30): GPU->CPU 2.2-3.1 s, CPU->GPU 1.4 s for the NF4 base + 4
    # adapters, 0.01 GB left on the GPU while parked, scores after every round trip identical to before the first.
    # A move that fails part way leaves the model split over the two devices: it is dropped (unload) and the next
    # request loads it again from the files; the error goes on to the caller.
    def _move(self, device):
        t = time.time()
        try:
            self.model.to(device)
            torch.cuda.synchronize()
        except BaseException:
            self.unload()
            raise
        release_cpu_memory()
        return time.time() - t

    def to_gpu(self):
        if self.model is None or self.on_gpu:
            return 0.0
        sec = self._move("cuda:0")
        self.on_gpu = True
        return sec

    def park(self):
        if self.model is None or not self.on_gpu:
            return 0.0
        sec = self._move("cpu")
        torch.cuda.empty_cache()
        self.on_gpu = False
        return sec

    def _wrap_vision(self):
        """Optional reuse of the vision tower output across the four adapters (same pixel_values object)."""
        base = self.model.get_base_model()
        vis = getattr(base.model, "visual", None)
        self._vis_cache = None          # dict while one panel is being scored, None otherwise
        self.vision_calls = 0
        if vis is None:
            return
        orig = vis.forward
        judge = self

        def fwd(*a, **kw):
            st = judge._vis_cache
            if not judge.share_vision or st is None:
                judge.vision_calls += 1
                return orig(*a, **kw)
            if "v" not in st:           # first adapter of this panel: run the tower, keep the output for the others
                judge.vision_calls += 1
                st["v"] = orig(*a, **kw)
            # a fresh shell every time: the caller rewrites fields of the returned output in place (pooler_output is
            # replaced by its per-image split), which must not reach the kept copy; the tensors themselves are shared
            return copy.copy(st["v"])
        vis.forward = fwd

    # ------------------------------------------------------------------ scoring
    def _inputs(self, png):
        return self.proc(text=[self.text], images=[Image.open(png).convert("RGB")], return_tensors="pt").to(self.model.device)

    def _score(self, inp):
        base = self.model.get_base_model()
        h = base.model(**inp).last_hidden_state[0, -1].float()
        w = base.lm_head.weight[self.ids].float()
        lg = w @ h
        if self.cap:
            lg = self.cap * torch.tanh(lg / self.cap)
        return round(float(lg[0] - lg[1]), 4)

    def score_png(self, png):
        """Scores of the four folds for one panel, in FOLDS order."""
        out = []
        with torch.inference_mode():
            inp = self._inputs(png)
            self._vis_cache = {}
            try:
                for n in FOLDS:
                    self.model.set_adapter(n)
                    out.append(self._score(inp))
            finally:
                self._vis_cache = None
        return out

    @staticmethod
    def votes(scores):
        v = sum(s > THR for s in scores)
        return v, v >= VOTE
