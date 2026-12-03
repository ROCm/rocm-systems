#!/bin/bash
# Docker test for .github/scripts/gpu-state-lock.sh. Each "step" is a separate
# `docker exec bash -c`, as in a workflow. Usage: gpu_state_lock_test.sh [image]
IMG=${1:-ubuntu:24.04}
SCRIPT=$(cd "$(dirname "$0")/.." && pwd)/gpu-state-lock.sh
LOCKHOST=$(mktemp -d); P="gl$$"; pass=0; fail=0
ok()  { echo "  PASS $1"; pass=$((pass+1)); }
bad() { echo "  FAIL $1 :: $2"; fail=$((fail+1)); }
start() { docker run -d --name "$P-$1" -v "$LOCKHOST:/run/lstt-ci-locks$3" -v "$SCRIPT:/g.sh:ro" "$IMG" sleep 600 >/dev/null; }
# step <name> <body>: run body in a fresh bash after sourcing the helper
step() { local n=$1; shift; docker exec -e RUNNER_NAME="$n" "$P-$n" bash -c ". /g.sh; $*" 2>&1; }
trap 'docker rm -f $(docker ps -aq --filter "name=$P-") >/dev/null 2>&1; rm -rf "$LOCKHOST"' EXIT
echo "== $IMG"

docker run -d --name "$P-nomount" -v "$SCRIPT:/g.sh:ro" "$IMG" sleep 600 >/dev/null
out=$(step nomount 'gpu_lock exclusive 3'); [[ $? -eq 0 && $out == *"without the host GPU lock"* ]] && ok "no mount: notice, exit 0" || bad nomount "$out"

start a; start b; start c
step a 'gpu_lock exclusive 20 >/dev/null; sleep 12' & HOLD=$!; sleep 2
t0=$(date +%s); out=$(step b 'gpu_lock shared 3'); rc=$?; el=$(( $(date +%s)-t0 ))
[[ $rc -eq 1 && $out == *"Timed out"* && $el -le 4 ]] && ok "shared waits behind exclusive, times out in ${el}s" || bad timeout "rc=$rc el=$el $out"

# one deadline across turnstile + lock: c holds the turnstile 3 s, b asks for 5 s total
( step c 'gpu_lock exclusive 3 >/dev/null' ) & sleep 0.7
t0=$(date +%s.%N); out=$(step b 'gpu_lock shared 5'); el=$(echo "$(date +%s.%N)-$t0" | bc)
[[ $(echo "$el < 5.8" | bc) -eq 1 ]] && ok "5 s timeout fails after ${el}s (not 8 s)" || bad deadline "${el}s"
wait $HOLD

# lock is freed when the step ends (no release step needed)
out=$(step b 'gpu_lock exclusive 5'); [[ $out == *"Acquired host GPU lock (exclusive)"* ]] && ok "free after the holding step ended" || bad freed "$out"

# step killed mid-wait does not take the lock later (no orphan holder)
step a 'gpu_lock exclusive 20 >/dev/null; sleep 8' & HOLD=$!; sleep 2
docker exec "$P-b" bash -c ". /g.sh; gpu_lock exclusive 60" >/dev/null 2>&1 & W=$!; sleep 1; kill $W; wait $W 2>/dev/null
wait $HOLD; sleep 1
out=$(step c 'gpu_lock exclusive 3'); [[ $out == *"Acquired host GPU lock (exclusive)"* ]] && ok "killed waiter leaves no orphan" || bad orphan "$out"

# two shared holders at once; writer then waits
step a 'gpu_lock shared 5 >/dev/null; sleep 6' & sleep 1
out=$(step b 'gpu_lock shared 5'); [[ $out == *"Acquired host GPU lock (shared)"* ]] && ok "two shared holders" || bad shared "$out"
out=$(step c 'gpu_lock exclusive 2'); [[ $out == *"Timed out"* ]] && ok "writer waits for readers" || bad writer "$out"
wait

# explicit unlock, second lock in the same step rejected
out=$(step a 'gpu_lock exclusive 5 >/dev/null; gpu_lock shared 1; echo rc=$?; gpu_unlock'); [[ $out == *"already holds"* && $out == *"Released"* ]] && ok "double lock rejected, gpu_unlock releases" || bad double "$out"

# read-only lock dir: fails fast with an error, does not spin
docker rm -f "$P-r" >/dev/null 2>&1; docker run -d --name "$P-r" -v "$LOCKHOST:/run/lstt-ci-locks:ro" -v "$SCRIPT:/g.sh:ro" "$IMG" sleep 600 >/dev/null
t0=$(date +%s); out=$(timeout 15 docker exec "$P-r" bash -c ". /g.sh; gpu_lock exclusive 5" 2>&1); rc=$?; el=$(( $(date +%s)-t0 ))
[[ $rc -eq 1 && $out == *"::error::Cannot write"* && $el -le 3 ]] && ok "read-only dir: error in ${el}s" || bad readonly "rc=$rc el=$el $out"

# container removed while holding: lock free at once
step a 'gpu_lock exclusive 5 >/dev/null; sleep 300' & sleep 2; docker rm -f "$P-a" >/dev/null 2>&1
out=$(step b 'gpu_lock exclusive 5'); [[ $out == *"Acquired"* ]] && ok "removed container frees the lock" || bad removed "$out"

echo "== $IMG: $pass passed, $fail failed"; [ "$fail" -eq 0 ]
