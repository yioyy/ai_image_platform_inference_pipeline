#!/bin/bash
# david: (re)build the ens4 test tree from the live copy + the files pushed to incoming/. Touches /data/tmp/ens4_dev only.
set -u
D=/data/tmp/ens4_dev
mkdir -p $D/app $D/ens4 $D/tests
cp -a $D/app_live/. $D/app/
cp $D/incoming/app/*.py $D/app/
cp $D/incoming/tests/* $D/tests/
cp $D/incoming/ens4/plans.json $D/incoming/ens4/dataset.json $D/ens4/
for m in pl2 ps1 sz1r szcF; do
  [ -e $D/ens4/m_$m.plan ] || ln $D/engines/m_$m.plan $D/ens4/m_$m.plan
done
cp $D/out/testvec.npz $D/ens4/testvec.npz; rm -f $D/ens4/engines.json
find $D/app -name __pycache__ -type d -prune -exec rm -rf {} \; 2>/dev/null
ls -la $D/app $D/ens4 $D/tests
md5sum $D/app/ens_stage.py $D/app/r3b_stage.py
python3 -m py_compile $D/app/ens_stage.py $D/app/r3b_stage.py $D/tests/ens_unit.py && echo PYCOMPILE_OK
find $D/app $D/tests -name __pycache__ -type d -prune -exec rm -rf {} \; 2>/dev/null
