#!/bin/sh
# Host-wide GPU-state lock for self-hosted CI containers (reference implementation).
#
#   gpu-state-lock.sh acquire exclusive|shared [timeout_seconds]
#   gpu-state-lock.sh release
#
# The host directory is bind-mounted into the job container at $LOCK_DIR. Without that
# mount the script does nothing, so jobs on other runners behave exactly as before.
#
# The lock outlives this step: a detached holder process keeps it until "release" runs,
# or until the job container is removed (cancel / failure / runner restart), when the
# kernel drops it. The turnstile stops a stream of shared holders from starving a writer.
set -eu

LOCK_DIR=${LSTT_GPU_LOCK_DIR:-/run/lstt-ci-locks}
LOCK=$LOCK_DIR/gpu-state.lock
TURNSTILE=$LOCK_DIR/gpu-state.turnstile
OWNER=$LOCK_DIR/gpu-state.owner
PIDFILE=/tmp/lstt-gpu-state-lock.pid
MAX_HOLD=${LSTT_GPU_LOCK_MAX_HOLD:-21600}  # holder self-expires after the 6 h default job timeout

case "${1:-}" in
acquire)
  mode=${2:?mode: exclusive|shared}
  timeout=${3:-3600}
  case "$mode" in exclusive) flag=-x ;; shared) flag=-s ;; *) echo "::error::bad mode '$mode'"; exit 2 ;; esac
  if [ ! -d "$LOCK_DIR" ]; then
    echo "No $LOCK_DIR mount on this runner: running without the host GPU lock."
    exit 0
  fi
  command -v flock >/dev/null || { echo "::error::flock(1) not found in this image (util-linux)"; exit 1; }
  if [ -s "$PIDFILE" ]; then echo "::error::This job already holds the host GPU lock"; exit 1; fi
  rm -f "$PIDFILE.err"
  echo "Waiting for host GPU lock ($mode). Last holder: $(cat "$OWNER" 2>/dev/null || echo none)"
  start=$(date +%s)
  nohup sh -c '
    exec 8>>"$1" 9>>"$2"
    flock -x -w "$4" 8 || { echo turnstile-timeout > "$3.err"; exit 1; }
    flock '"$flag"' -w "$4" 9 || { echo lock-timeout > "$3.err"; exit 1; }
    flock -u 8; exec 8>&-
    echo $$ > "$3.tmp"; mv "$3.tmp" "$3"
    exec sleep "$5"' sh "$TURNSTILE" "$LOCK" "$PIDFILE" "$timeout" "$MAX_HOLD" >/dev/null 2>&1 &
  while [ ! -s "$PIDFILE" ]; do
    if [ -s "$PIDFILE.err" ]; then
      echo "::error::Timed out after ${timeout}s waiting for the host GPU lock ($(cat "$PIDFILE.err")). Holder: $(cat "$OWNER" 2>/dev/null || echo unknown)"
      exit 1
    fi
    sleep 1
  done
  waited=$(( $(date +%s) - start ))
  printf '%s %s %s/%s run %s job %s since %s\n' "$mode" "${RUNNER_NAME:-?}" "${GITHUB_SERVER_URL:-}" \
    "${GITHUB_REPOSITORY:-?}" "${GITHUB_RUN_ID:-?}" "${GITHUB_JOB:-?}" "$(date -u +%FT%TZ)" > "$OWNER" 2>/dev/null || true
  echo "Acquired host GPU lock ($mode) after ${waited}s."
  [ -n "${GITHUB_STEP_SUMMARY:-}" ] && echo "Host GPU lock ($mode): waited ${waited}s" >> "$GITHUB_STEP_SUMMARY" || true
  ;;
release)
  if [ -s "$PIDFILE" ]; then
    kill "$(cat "$PIDFILE")" 2>/dev/null || true
    rm -f "$PIDFILE"
    echo "Released host GPU lock."
  else
    echo "Host GPU lock not held by this job; nothing to release."
  fi
  ;;
*)
  echo "usage: $0 acquire exclusive|shared [timeout_seconds] | release" >&2
  exit 2
  ;;
esac
