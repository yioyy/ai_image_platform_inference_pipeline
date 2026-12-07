#!/bin/bash
# david: stop MY e2e series (run_e2e_all.sh and its e2e.sh) between two chunks, i.e. while no GPU lock is held.
# Waits for the chunk that is running to finish, lists the processes, then kills exactly those PIDs.
#   stop_series.sh <marker to wait for, e.g. "E2E_DONE E1 0">
set -u
M=$1
L=/data/tmp/ens4_dev/logs/run_e2e_all.log
echo "before:"; pgrep -af "[r]un_e2e_all.sh"; pgrep -af "tests/[e]2e.sh"
until grep -q "$M" $L; do sleep 2; done
for p in $(pgrep -f "[r]un_e2e_all.sh") $(pgrep -f "tests/[e]2e.sh"); do
  echo "kill $p: $(tr '\0' ' ' < /proc/$p/cmdline)"
  kill $p
done
sleep 3
echo "after:"; pgrep -af "[r]un_e2e_all.sh"; pgrep -af "tests/[e]2e.sh"; pgrep -af "[w]ith_gpu_lock.sh ens4"
echo "lock: $(docker --context desktop-linux exec redis_server redis-cli -p 6379 -n 2 GET rad_gpu_0)"
tail -3 $L | cut -c1-200
date +%T
