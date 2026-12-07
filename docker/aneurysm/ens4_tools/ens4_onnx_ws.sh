#!/usr/bin/env bash
# ONNX export of the four ensemble members on ws2040, CPU only (no GPU is touched). New folder only.
set -u
P=/media/12TB2/chuan/aiaa_fpfn/paper17_bn_cmp_20261207
D=$P/ens4_onnx
M=/home/chuan/ai_training_stage/mutp
mkdir -p $D/recipes
for e in aneurysm_v4_patch_lr1e5_seed2 aneurysm_v4_patch_seed1 aneurysm_v4_r6_spadeZ_seed1_rerun aneurysm_v4_r6_spadeZ_seed1_cont100; do
  ln -sf $M/recipes/dataset_$e.yaml $D/recipes/$e.yaml
done
I=$M/data/aneurysm_uif_v4_SHH/imagesTs
C=00008514_20220226_MR_21101280067
cd $D || exit 1
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=8
nice -n 10 /home/chuan/anaconda3/envs/mutp/bin/python $P/ens4_onnx.py $D/out $D/recipes $I/${C}_0000.nii.gz $I/${C}_0001.nii.gz cpu > $D/export.log 2>&1
echo "EXPORT_RC=$?" >> $D/export.log
