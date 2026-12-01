#!/bin/bash
# Run a command while holding the shared RAD GPU lock (rad_gpu_0, same key / redis as bp_worker's gpu_lock), so clinical
# GPU jobs wait instead of sharing the 3090 with a test. TTL 20 min; released only if still ours.
#   with_gpu_lock.sh <tag> <command...>
set -u
TAG=$1; shift
VAL="lora_test:${TAG}:$$"
R() { docker --context desktop-linux exec redis_server redis-cli -p 6379 -n 2 "$@"; }
for i in $(seq 1 3600); do
  [ "$(R SET rad_gpu_0 "$VAL" NX EX ${LOCK_TTL:-1200})" = "OK" ] && break
  [ $((i % 60)) = 1 ] && echo "[lock] waiting (held by $(R GET rad_gpu_0))"
  sleep 1
done
[ "$(R GET rad_gpu_0)" = "$VAL" ] || { echo "[lock] not acquired"; exit 3; }
echo "[lock] acquired $VAL $(date +%T)"
"$@"; rc=$?
R EVAL "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) else return 0 end" 1 rad_gpu_0 "$VAL" >/dev/null
echo "[lock] released $(date +%T) rc=$rc"
exit $rc
