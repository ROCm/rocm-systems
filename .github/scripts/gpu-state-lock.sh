# shellcheck shell=bash
# Host-wide GPU-state lock for self-hosted CI containers. Source it from a step, take the
# lock around the GPU work, and let it go when the step ends:
#
#   . .github/scripts/gpu-state-lock.sh
#   gpu_lock exclusive 1500    # a step that changes GPU settings; "shared" for one that only reads
#   ... GPU work ...
#   gpu_unlock                 # optional: the lock is also dropped when the step's processes exit
#
# The host directory is bind-mounted into the job container at $LSTT_GPU_LOCK_DIR. Without
# that mount gpu_lock does nothing, so jobs on other runners behave as before.
#
# The lock belongs to the step's own shell (an open file, taken with flock(1)), so there is no
# holder process, pid file or release step. It is freed when the last process of the step
# that has the file open exits; a killed step's leftover processes keep it until they end or
# the job's container is removed. One deadline covers the whole wait. A writer waits behind
# the readers that hold the lock, and readers that arrive after it wait for it (turnstile).
#
# A lock that stays held: the host path is /var/lock/lstt-ci, gpu-state.owner names the last
# job that took the lock, and removing that job's container (docker rm -f) frees it.

GPU_LOCK_DIR=${LSTT_GPU_LOCK_DIR:-/run/lstt-ci-locks}

gpu_lock() {
  local mode=${1:?mode: exclusive|shared} timeout=${2:-1500}
  local lock="$GPU_LOCK_DIR/gpu-state.lock" turnstile="$GPU_LOCK_DIR/gpu-state.turnstile"
  local owner="$GPU_LOCK_DIR/gpu-state.owner" flag start deadline left
  case "$mode" in
    exclusive) flag=-x ;;
    shared) flag=-s ;;
    *) echo "::error::bad mode '$mode'"; return 2 ;;
  esac
  if [ ! -d "$GPU_LOCK_DIR" ]; then
    echo "No $GPU_LOCK_DIR mount on this runner: running without the host GPU lock."
    return 0
  fi
  command -v flock >/dev/null || { echo "::error::flock(1) not found in this image (util-linux)"; return 1; }
  if [ -n "${GPU_LOCK_HELD_SINCE:-}" ]; then
    echo "::error::This step already holds the host GPU lock"
    return 1
  fi
  # Fail at once, with a reason, when the lock files cannot be opened: a failed exec in a
  # step run with set -e would end the step with no message of ours.
  if ! { : >> "$lock" && : >> "$turnstile"; } 2>/dev/null; then
    echo "::error::Cannot write to $GPU_LOCK_DIR, so the host GPU lock cannot be taken."
    return 1
  fi
  exec 8>> "$turnstile" 9>> "$lock"
  start=$(date +%s)
  deadline=$(( start + timeout ))
  echo "Waiting for host GPU lock ($mode, up to ${timeout}s). Last holder: $(cat "$owner" 2>/dev/null || echo none)"
  # One deadline for both waits: the turnstile first, then the lock itself.
  left=$timeout
  if flock -x -w "$left" 8; then
    left=$(( deadline - $(date +%s) ))
    [ "$left" -ge 0 ] || left=0
    if flock "$flag" -w "$left" 9; then
      flock -u 8
      exec 8>&-
      GPU_LOCK_HELD_SINCE=$(date +%s)
      printf '%s %s %s/%s run %s job %s since %s\n' "$mode" "${RUNNER_NAME:-?}" "${GITHUB_SERVER_URL:-}" \
        "${GITHUB_REPOSITORY:-?}" "${GITHUB_RUN_ID:-?}" "${GITHUB_JOB:-?}" "$(date -u +%FT%TZ)" > "$owner" 2>/dev/null || true
      echo "Acquired host GPU lock ($mode) after $(( GPU_LOCK_HELD_SINCE - start ))s."
      if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
        echo "Host GPU lock ($mode): waited $(( GPU_LOCK_HELD_SINCE - start ))s" >> "$GITHUB_STEP_SUMMARY"
      fi
      return 0
    fi
  fi
  exec 8>&- 9>&-
  echo "::error::Timed out after ${timeout}s waiting for the host GPU lock. Holder: $(cat "$owner" 2>/dev/null || echo unknown)"
  return 1
}

gpu_unlock() {
  [ -n "${GPU_LOCK_HELD_SINCE:-}" ] || return 0
  exec 9>&-
  echo "Released host GPU lock after $(( $(date +%s) - GPU_LOCK_HELD_SINCE ))s."
  unset GPU_LOCK_HELD_SINCE
}
