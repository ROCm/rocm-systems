#!/usr/bin/env bash
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Gets a hipFile CI image onto the runner for a CI job, and prints the
# reference to run it with.
#
#   ci-get-image.sh IMAGE
#       Pulls IMAGE and prints IMAGE.
#   ci-get-image.sh IMAGE ARCHIVE_DIR LOCAL_TAG
#       Loads the image archive in ARCHIVE_DIR, tags the image LOCAL_TAG,
#       deletes the archive, and prints LOCAL_TAG. IMAGE only names the image
#       in messages.
#   ci-get-image.sh --test
#       Runs the tests of the parsing helpers, offline.
#
# A run that can't push images (a pull request from a fork) builds the images
# it needs and passes each one to the jobs as an archive in a run artifact
# (see hipfile-image-build.yml). The archive holds no image name, so jobs that
# share a self-hosted runner don't share a tag: each job tags the image with
# its own LOCAL_TAG, and removes only that when it's done.
#
# Docker's output goes to stderr, so stdout carries only the reference. A
# failure prints a GitHub Actions error annotation that says what to check.

# --- pure helpers ---------------------------------------------------------

# Reads `docker load` output on stdin and prints the loaded image: its ID for
# an archive without a name ("Loaded image ID: sha256:..."), or its name
# ("Loaded image: name:tag"). Fails unless the output names exactly one image.
loaded_image() {
  local images
  images=$(sed -n -e 's/^Loaded image ID: //p' -e 's/^Loaded image: //p')
  if [ -z "${images}" ] || [ "$(printf '%s\n' "${images}" | wc -l)" -ne 1 ]; then
    return 1
  fi
  printf '%s\n' "${images}"
}

# Succeeds if the argument is a valid local image reference, NAME:TAG, with a
# lowercase name and a tag of at most 128 characters.
valid_local_tag() {
  [[ "$1" =~ ^[a-z0-9]+([._/-][a-z0-9]+)*:[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]]
}

# --- actions --------------------------------------------------------------

_error() {
  local title="$1" message="$2"
  echo "::error title=${title}::${message}" >&2
}

pull_image() {
  local image="$1"
  if ! docker pull "${image}" >&2; then
    _error "Can't pull the CI image" "docker pull ${image} failed; the output above says why. If this workflow run's build_CI_image job built the image, check that job. Otherwise hipfile-image-update.yml (for a ROCm release) or hipfile-image-update-nightly.yml (for a nightly) should have published it. A registry outage or rate limit can also cause this; re-run the job."
    return 1
  fi
  printf '%s\n' "${image}"
}

load_image() {
  local image="$1" archive_dir="$2" local_tag="$3"
  local -a archives

  if ! valid_local_tag "${local_tag}"; then
    _error "Invalid local CI image tag" "'${local_tag}' isn't a valid image reference (a lowercase name, a colon, and a tag of up to 128 letters, digits, '_', '.', and '-'). The job builds it from its container name; check how the workflow sets AIS_CONTAINER_NAME."
    return 1
  fi

  shopt -s nullglob
  archives=("${archive_dir}"/*.tar)
  shopt -u nullglob
  if [ "${#archives[@]}" -ne 1 ]; then
    _error "No CI image archive" "Expected one image archive (*.tar) for ${image} in ${archive_dir}, from the artifact that build_CI_image uploads when it can't push, but found ${#archives[@]}. Check build_CI_image's \"Upload the image as an artifact\" step, and this job's artifact download."
    return 1
  fi

  load_and_tag "${image}" "${archives[0]}" "${local_tag}" || return 1
  # The archive is several GB, and the image is in Docker's store now.
  rm -f "${archives[0]}"
  printf '%s\n' "${local_tag}"
}

# How many times load_and_tag loads the archive before it gives up.
LOAD_ATTEMPTS=5

# Loads the image in archive and tags it local_tag. Until it's tagged, the
# image has only the tags of other jobs on the runner that loaded it, and if
# one of them removes the last of those, Docker deletes the image, and the tag
# fails. Loading the archive again brings the image back, so a failed tag is
# retried, up to LOAD_ATTEMPTS loads in all.
# Args: image (for messages) archive local_tag
load_and_tag() {
  local image="$1" archive="$2" local_tag="$3"
  local attempt output loaded

  for ((attempt = 1; attempt <= LOAD_ATTEMPTS; attempt++)); do
    echo "Loading ${image} from ${archive} (attempt ${attempt} of ${LOAD_ATTEMPTS})" >&2
    if ! output=$(docker load --input "${archive}" 2>&1); then
      printf '%s\n' "${output}" >&2
      df -h >&2 || true
      _error "Can't load the CI image" "docker load of ${archive} (${image}) failed; its output, and the free disk space, are above. A full disk can cause this, especially on a self-hosted runner, which keeps its images; otherwise the artifact may be damaged, so re-run build_CI_image."
      return 1
    fi
    printf '%s\n' "${output}" >&2

    if ! loaded=$(printf '%s\n' "${output}" | loaded_image); then
      _error "Can't tell which CI image was loaded" "docker load didn't report exactly one image for ${image} (its output is above), so the image can't be tagged ${local_tag}. The archive should hold one image, from build_CI_image."
      return 1
    fi
    if docker tag "${loaded}" "${local_tag}" >&2; then
      return 0
    fi
    if ((attempt < LOAD_ATTEMPTS)); then
      echo "Couldn't tag ${loaded} as ${local_tag}. Another job on this runner may have removed the image after it was loaded, so loading it again." >&2
    fi
  done

  _error "Can't tag the CI image" "docker tag ${loaded} ${local_tag} failed after ${LOAD_ATTEMPTS} loads of ${archive} (${image}); the output above says why. If the image kept disappearing, other jobs on this self-hosted runner removed it each time; re-run the job."
  return 1
}

# --- test suite -----------------------------------------------------------

_assert_eq() {
  local label="$1" actual="$2" expected="$3"
  if [ "${actual}" = "${expected}" ]; then
    printf '  PASS  %s\n        -> %s\n' "${label}" "${actual}"
  else
    printf '  FAIL  %s\n        expected: %s\n        got:      %s\n' \
      "${label}" "${expected}" "${actual}"
    return 1
  fi
}

_run_tests() {
  set -uo pipefail
  local failures=0 out rc

  echo "Test 1: loaded_image, an archive without a name -> its ID"
  out=$(printf 'abc123: Loading layer  1.2GB/1.2GB\nLoaded image ID: sha256:0123abcd\n' | loaded_image)
  _assert_eq "  output" "${out}" "sha256:0123abcd" || failures=$((failures+1))

  echo
  echo "Test 2: loaded_image, an archive with a name -> its name"
  out=$(printf 'Loaded image: ghcr.io/rocm/hipfile/ais_ci_ubuntu:latest-rocm10.2.0\n' | loaded_image)
  _assert_eq "  output" "${out}" "ghcr.io/rocm/hipfile/ais_ci_ubuntu:latest-rocm10.2.0" \
    || failures=$((failures+1))

  echo
  echo "Test 3: loaded_image, two images -> fails"
  printf 'Loaded image ID: sha256:aaaa\nLoaded image ID: sha256:bbbb\n' | loaded_image >/dev/null
  rc=$?
  _assert_eq "  exit status" "${rc}" "1" || failures=$((failures+1))

  echo
  echo "Test 4: loaded_image, no image -> fails"
  printf 'open /root/x.tar: no such file or directory\n' | loaded_image >/dev/null
  rc=$?
  _assert_eq "  exit status" "${rc}" "1" || failures=$((failures+1))

  echo
  echo "Test 5: valid_local_tag accepts container-name tags, mixed case included"
  valid_local_tag "hipfile-ci-image:17033_sanitizers_asan_amdclang_Debug"
  rc=$?
  _assert_eq "  exit status" "${rc}" "0" || failures=$((failures+1))
  valid_local_tag "hipfile-ci-image:17033_run_system_tests_system_ext4_ubuntu_10.2.0_amdclangplusplus_20"
  rc=$?
  _assert_eq "  exit status (dots)" "${rc}" "0" || failures=$((failures+1))

  echo
  echo "Test 6: valid_local_tag rejects bad references"
  local bad
  for bad in "hipfile-ci-image:" "Hipfile:x" "hipfile-ci-image:a+b" "hipfile-ci-image:-x" \
      "hipfile-ci-image:$(printf 'x%.0s' {1..129})"; do
    valid_local_tag "${bad}"
    rc=$?
    _assert_eq "  '${bad:0:40}' exit status" "${rc}" "1" || failures=$((failures+1))
  done

  # Offline seam for load_and_tag: a docker function, which takes precedence
  # over the command. Its first _TAG_FAILURES tags fail, as if another job had
  # removed the image. The tags run in this shell, so _TAGS counts them, and
  # so the loads, since each load is followed by one tag.
  local _TAG_FAILURES _TAGS
  docker() {
    case "$1" in
      load) echo "Loaded image ID: sha256:feed" ;;
      tag)
        _TAGS=$((_TAGS + 1))
        [ "${_TAGS}" -gt "${_TAG_FAILURES}" ]
        ;;
      *) return 99 ;;
    esac
  }

  echo
  echo "Test 7: load_and_tag, the image disappears once -> loads it again and tags it"
  _TAG_FAILURES=1 _TAGS=0
  load_and_tag img /no/archive.tar "hipfile-ci-image:job" 2>/dev/null
  rc=$?
  _assert_eq "  exit status" "${rc}" "0" || failures=$((failures+1))
  _assert_eq "  loads" "${_TAGS}" "2" || failures=$((failures+1))

  echo
  echo "Test 8: load_and_tag, the image keeps disappearing -> gives up with an error"
  _TAG_FAILURES=99 _TAGS=0
  out=$(load_and_tag img /no/archive.tar "hipfile-ci-image:job" 2>&1)
  rc=$?
  _assert_eq "  exit status" "${rc}" "1" || failures=$((failures+1))
  _assert_eq "  error" "$(printf '%s\n' "${out}" | grep -c "^::error title=Can't tag the CI image::")" "1" \
    || failures=$((failures+1))
  # Counted in a subshell this time, so count the loads in the output.
  _assert_eq "  loads" "$(printf '%s\n' "${out}" | grep -c '^Loading img from')" "${LOAD_ATTEMPTS}" \
    || failures=$((failures+1))

  echo
  if [ "${failures}" -eq 0 ]; then
    echo "All tests passed."
  else
    echo "${failures} test(s) FAILED."
    return 1
  fi
}

# --- dispatch -------------------------------------------------------------

case "$#:${1:-}" in
  1:--test) _run_tests ;;
  1:*)      set -euo pipefail; pull_image "$1" ;;
  3:*)      set -euo pipefail; load_image "$1" "$2" "$3" ;;
  *)
    echo "usage: ci-get-image.sh IMAGE [ARCHIVE_DIR LOCAL_TAG] | ci-get-image.sh --test" >&2
    exit 2
    ;;
esac
