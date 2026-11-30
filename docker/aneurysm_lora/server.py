#!/usr/bin/env python3
"""HTTP service of the aneurysm LoRA judge (called by inference_aneurysm after Stage C).

  GET  /health                 -> {"ok": true, "loaded": bool, "load_sec": {...}}
  POST /load, POST /unload     -> load the base model + 4 adapters / free the GPU
  POST /judge  {"image", "label", "vessel", "vessel16", "lesions": [{"label", "prob_max", "prob_mean", "diameter"}],
                "out_dir"}
               -> {"ok": true, "lesions": [{"label", "scores": [f0..f3], "votes", "kill", "png", "title"}],
                   "timing": {"load", "case", "panels", "score"}}
Paths are host paths visible inside this container (the process folders are mounted at the same place).
One request at a time (one GPU). Environment:
  LORA_MODEL_DIR  base model folder            LORA_ADAPTERS  f0=<dir>,f1=<dir>,f2=<dir>,f3=<dir>
  LORA_FONT       msjh.ttc                     LORA_PORT      5008
  LORA_PRELOAD    1 = load at start (default 1) LORA_IDLE_UNLOAD_S  unload after this many idle seconds (0 = never)
  LORA_SHARE_VISION 1 = run the vision tower once per panel (default 0)
  LORA_PANEL_WORKERS panels drawn in parallel worker processes (default 1)
  LORA_PARK       cpu = keep the loaded model in CPU RAM between cases: moved to the GPU when a case comes (1.4 s),
                  back after the answer is sent (2-3 s, while inference_aneurysm goes on to Stage D); '' = stay on GPU
"""
import json
import logging
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import judge as J
import panel as PN

log = logging.getLogger("aneurysm_lora")
ADAPTERS = dict(x.split("=", 1) for x in os.environ["LORA_ADAPTERS"].split(","))
JUDGE = J.Judge(os.environ["LORA_MODEL_DIR"], ADAPTERS, share_vision=os.environ.get("LORA_SHARE_VISION", "0") == "1")
FONT = os.environ["LORA_FONT"]
IDLE = float(os.environ.get("LORA_IDLE_UNLOAD_S", "0"))
PARK = os.environ.get("LORA_PARK", "") == "cpu"
_last = [time.time()]


def park_later():
    """After the answer is out: back to CPU RAM (under the judge lock, so the next case waits for it)."""
    def run():
        try:
            with JUDGE.lock:
                sec = JUDGE.park()
            if sec:
                log.info("parked on CPU in %.1f s", sec)
        except BaseException as exc:  # noqa: BLE001  (the model was unloaded; the next case loads it again)
            log.error("parking on CPU failed, model unloaded: %r", exc)
    if PARK:
        threading.Thread(target=run, daemon=True).start()


WORKERS = int(os.environ.get("LORA_PANEL_WORKERS", "1"))
_pool = [None]


def pool():
    """Panel workers (spawn: this process holds CUDA). Each draws one lesion from the case files."""
    if _pool[0] is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        _pool[0] = ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn"))
    return _pool[0]


def judge_case(req):
    t0 = time.time()
    with JUDGE.lock:
        load = JUDGE.load()
        unpark = JUDGE.to_gpu()
        t1 = time.time()
        os.makedirs(req["out_dir"], exist_ok=True)
        out, t_draw, t_score = [], 0.0, 0.0
        les = list(req["lesions"])
        if WORKERS > 1 and len(les) > 1:
            # panels in parallel; each is scored as soon as it is drawn (scoring needs the GPU, drawing the CPU)
            from concurrent.futures import as_completed
            futs = {}
            try:
                for x in les:                   # building and submitting the jobs is inside the guarded block too
                    k = int(x["label"])
                    job = dict(image=req["image"], label_map=req["label"], vessel=req["vessel"], vessel16=req.get("vessel16"),
                               label=k, prob_max=x["prob_max"], prob_mean=x["prob_mean"], diameter=x["diameter"],
                               png=os.path.join(req["out_dir"], "lesion_%d.png" % k), font=FONT)
                    futs[pool().submit(PN.draw_job, job)] = job
                for f in as_completed(futs):
                    job = futs[f]
                    k, title = f.result()
                    s = time.time()
                    scores = JUDGE.score_png(job["png"])
                    t_score += time.time() - s
                    v, kill = J.Judge.votes(scores)
                    out.append(dict(label=k, scores=scores, votes=int(v), kill=bool(kill), png=job["png"], title=title))
            except BaseException as exc:
                # no worker of this request may still be writing into out_dir once the lock is released
                from concurrent.futures import wait
                from concurrent.futures.process import BrokenProcessPool
                for f in futs:
                    f.cancel()
                wait(list(futs))
                # a dead worker breaks the pool (BrokenProcessPool, also raised by submit); a shut-down pool refuses
                # submit with RuntimeError: either way the next request gets a new pool
                if isinstance(exc, (BrokenProcessPool, RuntimeError)) and _pool[0] is not None:
                    try:
                        _pool[0].shutdown(wait=True, cancel_futures=True)
                    except Exception:  # noqa: BLE001
                        pass
                    _pool[0] = None
                raise
            out.sort(key=lambda d: d["label"])
            t2 = t1
            t_draw = time.time() - t1 - t_score
        else:
            case = PN.Case(req["image"], req["label"], req["vessel"], req.get("vessel16"))
            t2 = time.time()
            for x in les:
                k = int(x["label"])
                s = time.time()
                title = case.title(k, x["prob_max"], x["prob_mean"], x["diameter"])
                png = os.path.join(req["out_dir"], "lesion_%d.png" % k)
                case.draw(k, title, png, FONT)
                t_draw += time.time() - s
                s = time.time()
                scores = JUDGE.score_png(png)
                t_score += time.time() - s
                v, kill = J.Judge.votes(scores)
                out.append(dict(label=k, scores=scores, votes=int(v), kill=bool(kill), png=png, title=title))
        _last[0] = time.time()
    res = dict(ok=True, lesions=out, thr=J.THR, vote=J.VOTE,
               timing=dict(load=round(load, 2), unpark=round(unpark, 2), case=round(t2 - t1, 2), panels=round(t_draw, 2),
                           score=round(t_score, 2), total=round(time.time() - t0, 2)))
    with open(os.path.join(req["out_dir"], "lora_judge.json"), "w", encoding="utf-8") as fo:
        json.dump(dict(request=req, result=res), fo, ensure_ascii=False, indent=1)
    return res


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, fmt, *a):
        log.info("%s %s", self.address_string(), fmt % a)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, dict(ok=True, loaded=JUDGE.model is not None, on_gpu=JUDGE.on_gpu, park=PARK,
                                        load_sec=JUDGE.load_sec, share_vision=JUDGE.share_vision))
        self._send(404, dict(ok=False, error="not found"))

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/judge":
                try:
                    return self._send(200, judge_case(req))
                finally:
                    park_later()
            if self.path == "/load":
                with JUDGE.lock:
                    sec = JUDGE.load()
                return self._send(200, dict(ok=True, load=sec, load_sec=JUDGE.load_sec))
            if self.path == "/unload":
                with JUDGE.lock:
                    JUDGE.unload()
                return self._send(200, dict(ok=True))
            self._send(404, dict(ok=False, error="not found"))
        except Exception as e:  # noqa: BLE001
            log.error("request failed: %s\n%s", e, traceback.format_exc())
            self._send(500, dict(ok=False, error=repr(e)))


def idle_unloader():
    while True:
        time.sleep(30)
        if IDLE > 0 and JUDGE.model is not None and time.time() - _last[0] > IDLE:
            with JUDGE.lock:
                if time.time() - _last[0] > IDLE:
                    log.info("idle %.0f s: unloading", time.time() - _last[0])
                    JUDGE.unload()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s")
    if os.environ.get("LORA_PRELOAD", "1") == "1":
        sec = JUDGE.load()
        log.info("loaded in %.1f s (%s)", sec, JUDGE.load_sec)
        if PARK:
            log.info("parked on CPU in %.1f s", JUDGE.park())
    threading.Thread(target=idle_unloader, daemon=True).start()
    port = int(os.environ.get("LORA_PORT", "5008"))
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    main()
