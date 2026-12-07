"""TensorRT build + benchmark for the four ensemble members (runs inside a disposable inference_aneurysm container on david).

  python ens4_trt.py build <in.onnx> <out.plan> [opt_batch=112] [max_batch=128]
        FP16 engine, dynamic batch on both inputs (input [B,2,16,32,32], patch_vec [B,13]).
  python ens4_trt.py bench <engine dir> <testvec.npz> <names comma> <n_patches> <batch> [baseline.plan]
        1) accuracy: engine output vs PyTorch fp32 probabilities stored in testvec.npz (224 real patches)
        2) speed: n_patches patches (test patches repeated) in batches of <batch>; per member, all members one after
           another per batch (= shared sliding window), and optionally the current single-model engine (1 input).
Engines are read-only inputs for bench; build refuses to overwrite."""
import json
import os
import sys
import time

import numpy as np
import tensorrt as trt
import torch

LOG = trt.Logger(trt.Logger.WARNING)


def build(onnx_path, plan_path, opt_b=112, max_b=128):
    if os.path.exists(plan_path):
        raise SystemExit("!! exists " + plan_path)
    builder = trt.Builder(LOG)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, LOG)
    if not parser.parse(open(onnx_path, "rb").read()):
        for i in range(parser.num_errors):
            print("[trt] parse error:", parser.get_error(i))
        raise SystemExit("ONNX parse failed")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    cfg.set_flag(trt.BuilderFlag.FP16)
    prof = builder.create_optimization_profile()
    for i in range(net.num_inputs):
        t = net.get_input(i)
        rest = tuple(int(d) for d in t.shape[1:])
        prof.set_shape(t.name, min=(1, *rest), opt=(opt_b, *rest), max=(max_b, *rest))
        print("[trt] input", t.name, t.shape, "-> profile 1 /", opt_b, "/", max_b)
    cfg.add_optimization_profile(prof)
    t0 = time.time()
    ser = builder.build_serialized_network(net, cfg)
    if ser is None:
        raise SystemExit("engine build failed")
    with open(plan_path, "wb") as f:
        f.write(ser)
    print("[trt] BUILT %s %.1f MB in %.1f min (TRT %s, layers %d)" % (os.path.basename(plan_path), os.path.getsize(plan_path) / 2**20, (time.time() - t0) / 60, trt.__version__, net.num_layers))


class Runner:
    def __init__(self, plan):
        self.rt = trt.Runtime(LOG)
        self.eng = self.rt.deserialize_cuda_engine(open(plan, "rb").read())
        self.ctx = self.eng.create_execution_context()
        self.ins, self.outs = [], []
        for i in range(self.eng.num_io_tensors):
            n = self.eng.get_tensor_name(i)
            (self.ins if self.eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT else self.outs).append(n)
        self.dt = {trt.float32: torch.float32, trt.float16: torch.float16}

    def __call__(self, *tensors):
        for n, t in zip(self.ins, tensors):
            self.ctx.set_input_shape(n, tuple(t.shape))
        o = self.outs[0]
        out = torch.empty(tuple(self.ctx.get_tensor_shape(o)), dtype=self.dt[self.eng.get_tensor_dtype(o)], device="cuda")
        keep = [t.contiguous() for t in tensors]
        for n, t in zip(self.ins, keep):
            self.ctx.set_tensor_address(n, t.data_ptr())
        self.ctx.set_tensor_address(o, out.data_ptr())
        if not self.ctx.execute_async_v3(stream_handle=torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("execute failed")
        return out


def smi():
    try:
        import subprocess
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).decode().split()[0])
    except Exception:  # noqa: BLE001
        return -1


def bench(edir, vec_path, names, n_patches, batch, baseline=None):
    V = np.load(vec_path)
    x = torch.from_numpy(V["x"]).cuda()
    pv = torch.from_numpy(V["pv"]).cuda()
    res = {"gpu_MiB_before": smi(), "n_patches": n_patches, "batch": batch, "trt": trt.__version__, "gpu": torch.cuda.get_device_name(0)}
    R = {}
    for nm in names:
        R[nm] = Runner(os.path.join(edir, "m_%s.plan" % nm))
        res["gpu_MiB_after_load_" + nm] = smi()
    # accuracy
    acc = {}
    for nm in names:
        out = torch.cat([R[nm](x[i:i + 56], pv[i:i + 56]).float() for i in range(0, x.shape[0], 56)]).cpu().numpy()
        ref = V["prob32_" + nm].astype(np.float32)
        d = np.abs(out - ref)
        pm_o, pm_r = out[:, 1].reshape(len(out), -1).max(1), ref[:, 1].reshape(len(ref), -1).max(1)
        acc[nm] = {"max_abs_diff": round(float(d.max()), 4), "mean_abs_diff": float(d.mean()), "voxel_flips_at_0.5": int(((out[:, 1] > 0.5) != (ref[:, 1] > 0.5)).sum()),
                   "voxels_gt_0.5_ref": int((ref[:, 1] > 0.5).sum()), "patch_maxprob_diff_max": round(float(np.abs(pm_o - pm_r).max()), 4)}
    res["accuracy_vs_torch_fp32"] = acc
    ens_o = np.mean([torch.cat([R[nm](x[i:i + 56], pv[i:i + 56]).float() for i in range(0, x.shape[0], 56)]).cpu().numpy() for nm in names], 0)
    ens_r = np.mean([V["prob32_" + nm].astype(np.float32) for nm in names], 0)
    res["ensemble_max_abs_diff"] = round(float(np.abs(ens_o - ens_r).max()), 4)
    res["ensemble_voxel_flips_at_0.5"] = int(((ens_o[:, 1] > 0.5) != (ens_r[:, 1] > 0.5)).sum())
    # speed
    reps = int(np.ceil(batch / x.shape[0])) + 1
    xb = torch.cat([x] * reps)[:batch].contiguous()
    pb = torch.cat([pv] * reps)[:batch].contiguous()
    nb = int(np.ceil(n_patches / batch))

    def run(fn, warm=3):
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(nb):
            fn()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    sp = {}
    for nm in names:
        sp[nm] = round(run(lambda nm=nm: R[nm](xb, pb)), 3)
    for k in range(1, len(names) + 1):
        sub = names[:k]

        def ens(sub=sub):
            s = None
            for nm in sub:
                o = R[nm](xb, pb).float()
                s = o if s is None else s + o
            return s / len(sub)
        sp["first_%d_members_per_batch(%s)" % (k, "+".join(sub))] = round(run(ens), 3)
    if baseline:
        B = Runner(baseline)
        x1 = xb[:, :1].contiguous()
        sp["current_single_model_engine"] = round(run(lambda: B(x1)), 3)
        res["gpu_MiB_after_load_baseline"] = smi()
    res["seconds_for_n_patches"] = sp
    res["gpu_MiB_peak_torch"] = int(torch.cuda.max_memory_allocated() / 2**20)
    res["gpu_MiB_end"] = smi()
    print("BENCH " + json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3], *(int(v) for v in sys.argv[4:6]))
    else:
        bench(sys.argv[2], sys.argv[3], sys.argv[4].split(","), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7] if len(sys.argv) > 7 else None)
