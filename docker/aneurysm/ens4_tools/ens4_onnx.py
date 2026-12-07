"""Export the four ensemble members to ONNX with one uniform interface, plus test vectors for checking TensorRT.
Nothing in mutp / the fork is modified.

  input      float32 [B, 2, 16, 32, 32]   channel 0 = brain-normalised TOF, channel 1 = vessel 4-territory label (0..4)
  patch_vec  float32 [B, 13]              patch prompt features (mutp.data.prompt_features.patch_features)
  prob       float32 [B, 2, 16, 32, 32]   softmax probability (background, aneurysm)
The two patch-prompt members only read channel 0 (sliced inside the graph); the two SPADE members read both.

usage (PYTHONPATH = fork:mutp_src, mutp env):
  python ens4_onnx.py <out dir> <recipes dir> <case image _0000.nii.gz> <case vessel4 _0001.nii.gz> [cpu|cuda]"""
import glob
import os
import pathlib
import sys
import time

MEM = {"pl2": ("aneurysm_v4_patch_lr1e5_seed2", "best"), "ps1": ("aneurysm_v4_patch_seed1", "best"),
       "sz1r": ("aneurysm_v4_r6_spadeZ_seed1_rerun", "best"), "szcF": ("aneurysm_v4_r6_spadeZ_seed1_cont100", "final")}


def main():
    import nibabel as nib
    import numpy as np
    import torch
    import yaml

    out, recipes, f_img, f_v4 = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
    dev = torch.device(sys.argv[5] if len(sys.argv) > 5 else "cpu")
    out.mkdir(parents=True, exist_ok=True)
    import mutp.engines.backends.custom_predict as CP
    from mutp.data.prompt_features import patch_features, vessel_crop_frame
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer as BT
    from nnunetv2.training.nnUNetTrainer.variants.prompt.nnUNetTrainerPrompt import nnUNetTrainerPrompt as PT

    class One(torch.nn.Module):
        def __init__(self, net, in_ch):
            super().__init__()
            self.net = net.net if "net" in net._modules else net     # unwrap PromptNetworkWrapper
            self.in_ch = in_ch

        def forward(self, x, pv):
            o = self.net(x if self.in_ch is None else x[:, :self.in_ch], None, pv)
            if isinstance(o, (tuple, list)):
                o = o[0]
            return torch.softmax(o, 1)

    nets = {}
    for nm, (exp, ck) in MEM.items():
        rec = yaml.safe_load(open(os.path.join(recipes, exp + ".yaml")))
        extra = dict((rec.get("model") or {}).get("extra") or {})
        BT.MODEL_EXTRA_KWARGS = dict(extra)
        PT.MODEL_EXTRA_KWARGS = dict(extra)
        md = glob.glob(os.path.join(rec["engine"]["experiment_dir"], "nnUNet_results", "Dataset085_*", "nnUNetTrainerPrompt__nnUNetPlans__3d_fullres"))
        assert len(md) == 1, md
        r = CP.load_what_we_need(md[0], (0,), "checkpoint_%s.pth" % ck)
        r[5].load_state_dict(r[0][0])
        nets[nm] = One(r[5], CP._PROMPT_NET_IN_CH).to(dev).eval()
        print("[onnx] member", nm, exp, ck, "in_ch", CP._PROMPT_NET_IN_CH, "params %.1f M" % (sum(p.numel() for p in nets[nm].parameters()) / 1e6), flush=True)

    # ---- test vectors: real patches around vessel voxels of one case (no resampling; only used to compare backends)
    img = np.asanyarray(nib.load(f_img).dataobj).astype(np.float32).transpose(2, 1, 0)
    v4 = np.rint(np.asanyarray(nib.load(f_v4).dataobj)).astype(np.int16).transpose(2, 1, 0)
    frame = vessel_crop_frame(v4)
    rng = np.random.default_rng(42)
    vox = np.argwhere(v4 > 0)
    pick = vox[rng.choice(len(vox), 224, replace=False)]
    xs, pvs = [], []
    for c in pick:
        lo = [int(np.clip(c[d] - s // 2, 0, img.shape[d] - s)) for d, s in enumerate((16, 32, 32))]
        sl = tuple(slice(lo[d], lo[d] + s) for d, s in enumerate((16, 32, 32)))
        ctr = [lo[d] + s // 2 for d, s in enumerate((16, 32, 32))]
        xs.append(np.stack([img[sl], v4[sl].astype(np.float32)]))
        pvs.append(patch_features(v4, ctr, vol_shape=v4.shape, half=16, frame=frame))
    x = torch.from_numpy(np.stack(xs)).to(dev)
    pv = torch.from_numpy(np.stack(pvs).astype(np.float32)).to(dev)
    vec = {"x": x.cpu().numpy(), "pv": pv.cpu().numpy()}
    with torch.no_grad():
        for nm, m in nets.items():
            p32 = torch.cat([m(x[i:i + 56], pv[i:i + 56]) for i in range(0, 224, 56)]).float().cpu().numpy()
            vec["prob32_" + nm] = p32.astype(np.float16)
            if dev.type == "cuda":
                with torch.autocast("cuda", enabled=True):
                    p16 = torch.cat([m(x[i:i + 56], pv[i:i + 56]) for i in range(0, 224, 56)]).float().cpu().numpy()
                vec["prob16_" + nm] = p16.astype(np.float16)
                print("[onnx] %s torch fp32 vs autocast: max diff %.5f | max prob %.4f | patches with prob>0.5: %d" % (
                    nm, float(np.abs(p32 - p16).max()), float(p32[:, 1].max()), int((p32[:, 1].reshape(224, -1).max(1) > 0.5).sum())), flush=True)
    np.savez_compressed(out / "testvec.npz", **vec)
    print("[onnx] test vectors saved", {k: v.shape for k, v in vec.items()}, flush=True)

    # ---- export
    for nm, m in nets.items():
        p = out / ("m_%s.onnx" % nm)
        if p.exists():
            print("[onnx] exists, skip", p)
            continue
        t0 = time.time()
        with torch.no_grad():
            torch.onnx.export(m, (x[:2], pv[:2]), str(p), export_params=True, opset_version=17, do_constant_folding=True,
                              input_names=["input", "patch_vec"], output_names=["prob"],
                              dynamic_axes={"input": {0: "batch"}, "patch_vec": {0: "batch"}, "prob": {0: "batch"}})
        print("[onnx] exported %s %.1f MB in %.0f s" % (p.name, p.stat().st_size / 2**20, time.time() - t0), flush=True)
    import onnx
    for nm in nets:
        g = onnx.load(str(out / ("m_%s.onnx" % nm)))
        onnx.checker.check_model(g)
        ops = sorted({n.op_type for n in g.graph.node})
        print("[onnx] %s checker OK | nodes %d | ops: %s" % (nm, len(g.graph.node), ",".join(ops)), flush=True)
    print("ONNX_EXPORT_DONE")


if __name__ == "__main__":
    main()
