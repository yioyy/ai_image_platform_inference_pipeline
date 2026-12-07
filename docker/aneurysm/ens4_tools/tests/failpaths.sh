#!/bin/bash
# david: what happens when the ensemble cannot run or is run the slow way, one validation case each, every run under
# the shared GPU lock (released between runs).   failpaths.sh <suffix> [case index, default 1]
#   F_nodir    ANEURYSM_ENS_DIR without the files      -> single model, single thresholds, note in the gate record
#   F_bad      one member's plan truncated             -> ens4 fails on the case -> single model
#   F_badfail  the same with ANEURYSM_ENS_FALLBACK=fail -> the case fails, no Pred.nii.gz
#   F_ref      ANEURYSM_ENS_PREPROCESS=reference       -> the same probability as the fast preprocessing
#   F_scalar   ANEURYSM_ENS_FEATURES=scalar            -> the same probability as the table
#   F_ens      ens4 as deployed (the run the others are compared with)
set -u
SFX=$1; IDX=${2:-1}
D=/data/tmp/ens4_dev
C=/data/tmp/lora_val/cases_val12.json
BAD=$D/ens4_bad
rm -rf $BAD; mkdir -p $BAD
cp $D/ens4/plans.json $D/ens4/dataset.json $D/ens4/testvec.npz $BAD/
for m in ps1 sz1r szcF; do ln $D/ens4/m_$m.plan $BAD/m_$m.plan; done
head -c 1000000 $D/ens4/m_pl2.plan > $BAD/m_pl2.plan
run() {  # tag, model, extra docker args...
  local tag=$1 model=$2; shift 2
  LOCK_TTL=900 bash /data/tmp/lora_dev/tests/with_gpu_lock.sh ens4_fail_$tag bash $D/tests/e2e_inner.sh ${tag}_$SFX $model $C $IDX 1 "$@"
  sleep 15
}
run F_ens ens4
run F_nodir ens4 -e ANEURYSM_ENS_DIR=$D/no_such_dir
run F_nodirfail ens4 -e ANEURYSM_ENS_DIR=$D/no_such_dir -e ANEURYSM_ENS_FALLBACK=fail
run F_bad ens4 -e ANEURYSM_ENS_DIR=$BAD
run F_badfail ens4 -e ANEURYSM_ENS_DIR=$BAD -e ANEURYSM_ENS_FALLBACK=fail
run F_ref ens4 -e ANEURYSM_ENS_PREPROCESS=reference
run F_single single
# the single model with the new code against the code as it runs live (app_live): must be the same files
ENS4_APP=$D/app_live run F_base single
echo "FAILPATHS_DONE $(date +%T)"
