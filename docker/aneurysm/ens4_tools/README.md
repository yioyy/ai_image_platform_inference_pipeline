# ens4: the four-model Stage C ensemble (ANEURYSM_MODEL=ens4)

`../ens_stage.py` runs it; `../r3b_stage.py` switches to it. This folder is how its engines are made and how it was
checked. Nothing here runs in production.

## Engines

The members are mutp experiments (ws2040 `/home/chuan/ai_training_stage/mutp/experiments/aneurysm_v4_*`):

| member | experiment | checkpoint |
|---|---|---|
| pl2 | aneurysm_v4_patch_lr1e5_seed2 | best |
| ps1 | aneurysm_v4_patch_seed1 | best |
| sz1r | aneurysm_v4_r6_spadeZ_seed1_rerun | best |
| szcF | aneurysm_v4_r6_spadeZ_seed1_cont100 | final |

1. ONNX, where mutp is installed (CPU is enough): `ens4_onnx_ws.sh` -> `ens4_onnx.py`. One interface for all four:
   `input` [B,2,16,32,32], `patch_vec` [B,13] -> `prob` [B,2,16,32,32] (softmax). It also writes `testvec.npz`
   (224 real patches with each member's PyTorch output).
2. TensorRT, on the GPU model that will run them, inside the `inference_aneurysm` image: `ens4_build.sh` ->
   `ens4_trt.py build` (FP16, batch 1 / 112 / 128). `ens4_bench.sh` compares the engines with `testvec.npz` and
   times them.
3. Put `m_<member>.plan`, `testvec.npz`, and `plans.json` + `dataset.json` of one member (they share them), in
   `<NNUNET_TRT_PLAN_DIR>/aneurysm_ens4/`.

Engines belong to a TensorRT version and a GPU model: rebuild them for another site. `testvec.npz` is the same file
everywhere (its md5 is in `ens_stage.py`): before `ens_stage.py` uses an engine, the engine must reproduce its own
member's PyTorch probabilities on those 224 patches, so an engine under the wrong name, from another checkpoint, or
damaged by the conversion is refused and the case runs the single model. A new export of the members means a new
`testvec.npz` and its md5 in the code.

## Checks (david, 2026-12-07)

All in disposable containers; the GPU ones hold the shared GPU lock (`../../aneurysm_lora/tools/with_gpu_lock.sh`).

| script | what it shows |
|---|---|
| `tests/pre_equal.py` (CPU) | the fast preprocessing and the resize in pieces give nnU-Net's arrays, element for element |
| `tests/ens_unit.py` | from the research inputs, the module gives the research ensemble's probabilities; the patch-prompt table equals `patch_features` |
| `tests/e2e.sh`, `tests/e2e_cmp.py` | `aneurysm_inference` on 12 SHH test cases, both models, the LoRA judge included |
| `tests/run_fp_all.sh`, `tests/fp_cmp.py` | preprocess -> inference -> postprocess on clinical cases, both models, with timings |

`tests/lora_test.sh` starts a copy of the LoRA judge on port 5018 for these runs; the live one is not used.
