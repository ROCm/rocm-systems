#!/usr/bin/env bash
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Single source of truth for the "which images do we build" logic used by the
# Precheck job in .github/workflows/hipfile-ci-toplevel.yml ("Compute images to
# build" step). compute_build_set decides the matrix of images to (re)build:
#   - a Dockerfile change rebuilds the whole catalog;
#   - otherwise only nightly rows may need building (other versions reuse their
#     latest-rocm<ver> images from hipfile-image-update.yml), and a nightly row
#     is built only when its image isn't already published.
# A run that can't push images (a pull request from a fork) builds no nightly
# image: use_published_nightly points each nightly row whose image isn't
# published at the newest nightly image that is. If it changes a Dockerfile, it
# builds every image, and passes them to the jobs as run artifacts
# (plan_ci_images).
#
# Two ways to use it:
#   Sourced (CI):  source build-ci-images-matrix.sh
#                  -> sets shell vars build_CI_images_matrix, ci_images, and
#                     published_ci_images (see plan_ci_images) from the env
#                     vars CAN_PUSH_IMAGES, CHANGED_DOCKERFILE,
#                     FULL_CI_IMAGES_MATRIX, CI_IMAGES, PUBLISHED_CI_IMAGES,
#                     NIGHTLY_BUILD, NIGHTLY_RECENT_BUILDS, and
#                     AIS_DEFAULT_CI_IMAGE_KEY (querying GHCR for nightly rows)
#   Tests:         bash build-ci-images-matrix.sh --test
#
# The only impurity is the registry-existence check, isolated behind
# _image_published so --test can override it and run offline. Everything else is
# pure; because the same code is shipped to CI and exercised by --test, the two
# can never drift.

# --- pure helpers: the jq, one copy each ----------------------------------

# Keep only the nightly rows of a matrix (rocm_versions == "nightly") -- the
# only rows whose target moves daily and so may need (re)building this run.
# Args: matrix (JSON {include:[...]})
filter_nightly_rows() {
  local matrix="$1"
  printf '%s' "${matrix}" \
    | jq -c '{include: [.include[] | select(.rocm_versions == "nightly")]}'
}

# Keep only candidate rows whose "<supported_platforms>-<rocm_versions>" key is
# present in to_build.
# Args: candidate (JSON {include:[...]}) to_build (space-separated keys)
select_to_build() {
  local candidate="$1" to_build="$2"
  printf '%s' "${candidate}" | jq -c --arg tb "${to_build}" \
    '($tb | split(" ") | map(select(length > 0))) as $b
     | {include: [.include[]
         | select((.supported_platforms + "-" + .rocm_versions) as $k | $b | index($k))]}'
}

# --- impurity seam --------------------------------------------------------

# Returns 0 if the image ref already exists in the registry. This is the one
# I/O point; --test overrides it to keep the suite offline.
# Args: image_ref
_image_published() {
  docker buildx imagetools inspect "$1" >/dev/null 2>&1
}

# --- orchestration --------------------------------------------------------

# Emit the matrix of images to (re)build on stdout. Progress notes go to stderr
# so stdout carries only the JSON result.
# Args: changed_dockerfile ("1" or other) full_ci_images_matrix (JSON)
#       ci_images (JSON map: "<sp>-<rv>" -> {ci_image, ci_image_cache})
compute_build_set() {
  local changed_dockerfile="$1" full_ci_images_matrix="$2" ci_images="$3"

  if [ "${changed_dockerfile}" = "1" ]; then
    printf '%s' "${full_ci_images_matrix}"
    return
  fi

  local nightly_matrix to_build="" key img
  nightly_matrix=$(filter_nightly_rows "${full_ci_images_matrix}")

  # A nightly row is (re)built when its image is missing.
  for key in $(printf '%s' "${nightly_matrix}" \
      | jq -r '.include[] | "\(.supported_platforms)-\(.rocm_versions)"'); do
    img=$(printf '%s' "${ci_images}" | jq -r --arg k "${key}" '.[$k].ci_image')
    if ! _image_published "${img}"; then
      echo "Nightly image not yet published, will build: ${key}" >&2
      to_build="${to_build}${key} "
    fi
  done

  select_to_build "${nightly_matrix}" "${to_build}"
}

# For a run that can't push images, and so can't build a missing nightly image:
# point each nightly row whose image isn't published at the image of the newest
# earlier build in recent_builds that is. A nightly image is missing between
# ROCm's nightly publish (about 00:00 UTC) and the refresh by
# hipfile-image-update-nightly.yml (about 08:00 UTC), or after that refresh
# fails, so the older image is usually a day old.
# Prints the updated ci_images on stdout, and, unless announce is "false", a
# notice for each row it changes on stderr. Fails, with an error that says what
# to do, if a row has no published image in recent_builds.
# Args: ci_images (JSON map: "<sp>-<rv>" -> {ci_image, ci_image_cache})
#       full_ci_images_matrix (JSON)
#       nightly_build (the build id the nightly ci_images end with)
#       recent_builds (space-separated build ids, newest first)
#       announce ("false" or other; optional)
use_published_nightly() {
  local ci_images="$1" full_ci_images_matrix="$2" nightly_build="$3" recent_builds="$4"
  local announce="${5:-true}"
  local nightly_matrix key img prefix candidate fallback

  nightly_matrix=$(filter_nightly_rows "${full_ci_images_matrix}")
  for key in $(printf '%s' "${nightly_matrix}" \
      | jq -r '.include[] | "\(.supported_platforms)-\(.rocm_versions)"'); do
    img=$(printf '%s' "${ci_images}" | jq -r --arg k "${key}" '.[$k].ci_image')
    if _image_published "${img}"; then
      continue
    fi

    # ci-images.sh ends a nightly image's tag with the build id, so another
    # build's image has the same name with that build id instead.
    prefix="${img%"${nightly_build}"}"
    if [ -z "${nightly_build}" ] || [ "${prefix}" = "${img}" ]; then
      echo "::error title=Unexpected nightly CI image name::${key}'s CI image ${img} isn't published, and its tag doesn't end with the nightly build id '${nightly_build}', so the older images to use instead can't be named. Check that util/ci-images.sh still ends nightly tags with the build id that util/resolve-rocm-nightly.sh reports." >&2
      return 1
    fi

    fallback=""
    for candidate in ${recent_builds}; do
      if [ "${candidate}" != "${nightly_build}" ] && _image_published "${prefix}${candidate}"; then
        fallback="${prefix}${candidate}"
        break
      fi
    done
    if [ -z "${fallback}" ]; then
      echo "::error title=No published nightly CI image for ${key}::${img} isn't published, and this run can't build it, since a pull request from a fork gets a read-only GITHUB_TOKEN that can't push images. No other recent ROCm nightly build (${recent_builds}) has a published image either, so the nightly image refresh, hipfile-image-update-nightly.yml, has probably been failing. A maintainer should fix that workflow or run it by hand, and then re-run this one." >&2
      return 1
    fi

    [ "${announce}" = "false" ] \
      || echo "::notice title=Using an older nightly CI image for ${key}::${img} isn't published yet, and this run can't build it, since a pull request from a fork gets a read-only GITHUB_TOKEN that can't push images. Using ${fallback} instead. hipfile-image-update-nightly.yml publishes each day's image at about 08:00 UTC; re-run this workflow after that to test with the newest nightly." >&2
    ci_images=$(printf '%s' "${ci_images}" \
      | jq -c --arg k "${key}" --arg img "${fallback}" '.[$k].ci_image = $img')
  done

  printf '%s' "${ci_images}"
}

# Prints ci_images with a ci_image_artifact field in every entry: the name of
# the run artifact that build_CI_image saves the image in, if share is "true",
# and "" otherwise.
# Args: ci_images (JSON map) share ("true" or other)
with_artifact_names() {
  local ci_images="$1" share="$2"
  printf '%s' "${ci_images}" | jq -c --argjson share "$([ "${share}" = "true" ] && echo true || echo false)" \
    'with_entries(.value.ci_image_artifact = (if $share then "hipfile-ci-image-" + .key else "" end))'
}

# Decides which images to build and which the jobs use, and sets:
#   build_CI_images_matrix  the images build_CI_image builds
#   ci_images               the images the jobs use, keyed like ci_images_in,
#                           each with a ci_image_artifact field that names the
#                           run artifact holding it, or is "" if the job pulls
#                           it
#   published_ci_images     published images, keyed the same, for jobs that
#                           can only use one (CodeQL's job container). When
#                           ci_images comes from run artifacts, it has only
#                           published_key's image.
# A run that can push builds what compute_build_set says, and its jobs pull
# the images. A run that can't push:
#   - without a Dockerfile change, builds nothing, and uses the published
#     images, falling back to older nightly images where it has to;
#   - with a Dockerfile change, builds every image without pushing, and passes
#     them to the jobs as run artifacts. That's slow, since every job downloads
#     and loads a multi-GB image, so it prints a notice that says so. Only
#     published_key's image has to be published.
# Args: can_push ("true" or other) changed_dockerfile ("1" or other)
#       full_ci_images_matrix (JSON)
#       ci_images_in (JSON map, tagged for this run)
#       published_ci_images_in (JSON map, tagged as hipfile-image-update*.yml
#       publish them)
#       nightly_build recent_builds (as for use_published_nightly)
#       published_key (the key of the image the jobs that need a published
#       image use)
plan_ci_images() {
  local can_push="$1" changed_dockerfile="$2" full_ci_images_matrix="$3"
  local ci_images_in="$4" published_ci_images_in="$5" nightly_build="$6" recent_builds="$7"
  local published_key="$8"
  local published_matrix

  if [ "${can_push}" = "true" ]; then
    build_CI_images_matrix=$(compute_build_set \
      "${changed_dockerfile}" "${full_ci_images_matrix}" "${ci_images_in}") || return 1
    ci_images=$(with_artifact_names "${ci_images_in}" false) || return 1
    published_ci_images="${ci_images}"
    return 0
  fi

  if [ "${changed_dockerfile}" = "1" ]; then
    echo "::notice title=CI images are shared as artifacts::This pull request is from a fork and changes a CI Dockerfile. A fork gets a read-only GITHUB_TOKEN, so it can't push the CI images it builds. Instead, build_CI_image saves each image as a run artifact, and every job downloads and loads it. Expect this run to take noticeably longer than usual. CodeQL can only use a published image, so it analyzes with the newest published one, not this pull request's." >&2
    build_CI_images_matrix="${full_ci_images_matrix}"
    ci_images=$(with_artifact_names "${ci_images_in}" true) || return 1

    # Only the jobs that need a published image use one, so only their row
    # needs one. The notice above covers them, so a fallback isn't announced.
    published_matrix=$(printf '%s' "${full_ci_images_matrix}" | jq -c --arg k "${published_key}" \
      '{include: [.include[] | select(.supported_platforms + "-" + .rocm_versions == $k)]}') \
      || return 1
    published_ci_images=$(printf '%s' "${published_ci_images_in}" \
      | jq -c --arg k "${published_key}" 'with_entries(select(.key == $k))') || return 1
    published_ci_images=$(use_published_nightly "${published_ci_images}" \
      "${published_matrix}" "${nightly_build}" "${recent_builds}" false) || return 1
    published_ci_images=$(with_artifact_names "${published_ci_images}" false) || return 1
    return 0
  fi

  published_ci_images=$(use_published_nightly "${published_ci_images_in}" \
    "${full_ci_images_matrix}" "${nightly_build}" "${recent_builds}") || return 1
  published_ci_images=$(with_artifact_names "${published_ci_images}" false) || return 1
  build_CI_images_matrix='{"include":[]}'
  ci_images="${published_ci_images}"
}

# --- test suite -----------------------------------------------------------

_assert_eq() {
  local label="$1" actual="$2" expected="$3"
  local a_norm e_norm
  a_norm=$(printf '%s' "${actual}"   | jq -cS '.include |= sort')
  e_norm=$(printf '%s' "${expected}" | jq -cS '.include |= sort')
  if [ "${a_norm}" = "${e_norm}" ]; then
    printf '  PASS  %s\n        -> %s\n' "${label}" "${a_norm}"
  else
    printf '  FAIL  %s\n        expected: %s\n        got:      %s\n' \
      "${label}" "${e_norm}" "${a_norm}"
    return 1
  fi
}

# Like _assert_eq, for JSON that isn't a matrix (the ci_images map).
_assert_json_eq() {
  local label="$1" actual="$2" expected="$3"
  local a_norm e_norm
  a_norm=$(printf '%s' "${actual}"   | jq -cS .)
  e_norm=$(printf '%s' "${expected}" | jq -cS .)
  if [ "${a_norm}" = "${e_norm}" ]; then
    printf '  PASS  %s\n        -> %s\n' "${label}" "${a_norm}"
  else
    printf '  FAIL  %s\n        expected: %s\n        got:      %s\n' \
      "${label}" "${e_norm}" "${a_norm}"
    return 1
  fi
}

_run_tests() {
  set -uo pipefail
  local failures=0

  # Offline seam: treat refs listed in _PUBLISHED as already published, so the
  # compute_build_set tests need no registry. Visible to _image_published via
  # bash dynamic scoping.
  local _PUBLISHED=""
  _image_published() {
    case " ${_PUBLISHED} " in
      *" $1 "*) return 0 ;;
      *)        return 1 ;;
    esac
  }

  local CI_IMAGES_FIX='{
    "ubuntu-nightly":{"ci_image":"reg/ubuntu:nightly"},
    "rocky-nightly":{"ci_image":"reg/rocky:nightly"}
  }'
  local FULL='{"include":[{"supported_platforms":"ubuntu","rocm_versions":"7.2.2"},{"supported_platforms":"ubuntu","rocm_versions":"nightly"}]}'
  local TWO_NIGHTLY='{"include":[{"supported_platforms":"ubuntu","rocm_versions":"nightly"},{"supported_platforms":"rocky","rocm_versions":"nightly"}]}'

  echo "Test 1: filter_nightly_rows keeps only nightly rows"
  _assert_eq "  output" \
    "$(filter_nightly_rows "${FULL}")" \
    '{"include":[{"supported_platforms":"ubuntu","rocm_versions":"nightly"}]}' || failures=$((failures+1))

  echo
  echo "Test 2: filter_nightly_rows with no nightly row -> empty"
  _assert_eq "  output" \
    "$(filter_nightly_rows '{"include":[{"supported_platforms":"ubuntu","rocm_versions":"7.2.2"}]}')" \
    '{"include":[]}' || failures=$((failures+1))

  echo
  echo "Test 3: select_to_build keeps only rows whose key is in to_build"
  _assert_eq "  output" \
    "$(select_to_build "${TWO_NIGHTLY}" 'rocky-nightly')" \
    '{"include":[{"supported_platforms":"rocky","rocm_versions":"nightly"}]}' || failures=$((failures+1))

  echo
  echo "Test 4: select_to_build with empty to_build -> empty"
  _assert_eq "  output" \
    "$(select_to_build "${TWO_NIGHTLY}" '')" \
    '{"include":[]}' || failures=$((failures+1))

  echo
  echo "Test 5: select_to_build ignores keys not in the candidate set"
  _assert_eq "  output" \
    "$(select_to_build '{"include":[{"supported_platforms":"ubuntu","rocm_versions":"nightly"}]}' 'rocky-nightly')" \
    '{"include":[]}' || failures=$((failures+1))

  echo
  echo "Test 6: compute_build_set with Dockerfile change -> full catalog"
  _PUBLISHED="reg/ubuntu:nightly"
  _assert_eq "  output" \
    "$(compute_build_set "1" "${FULL}" "${CI_IMAGES_FIX}")" \
    "${FULL}" || failures=$((failures+1))

  echo
  echo "Test 7: compute_build_set, nightly published -> empty (skip)"
  _PUBLISHED="reg/ubuntu:nightly"
  _assert_eq "  output" \
    "$(compute_build_set "0" "${FULL}" "${CI_IMAGES_FIX}")" \
    '{"include":[]}' || failures=$((failures+1))

  echo
  echo "Test 8: compute_build_set, nightly missing -> build it"
  _PUBLISHED=""
  _assert_eq "  output" \
    "$(compute_build_set "0" "${FULL}" "${CI_IMAGES_FIX}")" \
    '{"include":[{"supported_platforms":"ubuntu","rocm_versions":"nightly"}]}' || failures=$((failures+1))

  echo
  echo "Test 9: compute_build_set, two nightly rows, only the unpublished one is built"
  _PUBLISHED="reg/rocky:nightly"
  _assert_eq "  output" \
    "$(compute_build_set "0" "${TWO_NIGHTLY}" "${CI_IMAGES_FIX}")" \
    '{"include":[{"supported_platforms":"ubuntu","rocm_versions":"nightly"}]}' || failures=$((failures+1))

  # Fixtures for the runs that can't push: nightly tags end with the build id,
  # as ci-images.sh makes them.
  local NEW="20260603-300" MID="20260602-200" OLD="20260601-100"
  local RECENT="${NEW} ${MID} ${OLD}"
  local IMAGES_NEW='{
    "ubuntu-7.2.2":{"ci_image":"reg/ubuntu:latest-rocm7.2.2","ci_image_cache":"reg/ubuntu:latest-rocm7.2.2-cache"},
    "ubuntu-nightly":{"ci_image":"reg/ubuntu:latest-rocm-nightly-20260603-300","ci_image_cache":"reg/ubuntu:latest-rocm-nightly-cache"},
    "rocky-nightly":{"ci_image":"reg/rocky:latest-rocm-nightly-20260603-300","ci_image_cache":"reg/rocky:latest-rocm-nightly-cache"}
  }'
  local FULL_TWO_NIGHTLY='{"include":[{"supported_platforms":"ubuntu","rocm_versions":"7.2.2"},{"supported_platforms":"ubuntu","rocm_versions":"nightly"},{"supported_platforms":"rocky","rocm_versions":"nightly"}]}'
  local err rc

  echo
  echo "Test 10: use_published_nightly, every nightly image published -> unchanged"
  _PUBLISHED="reg/ubuntu:latest-rocm-nightly-${NEW} reg/rocky:latest-rocm-nightly-${NEW}"
  _assert_json_eq "  output" \
    "$(use_published_nightly "${IMAGES_NEW}" "${FULL_TWO_NIGHTLY}" "${NEW}" "${RECENT}" 2>/dev/null)" \
    "${IMAGES_NEW}" || failures=$((failures+1))

  echo
  echo "Test 11: use_published_nightly, each missing row takes its own newest published build"
  # ubuntu falls back one build and rocky two; the non-nightly row isn't
  # checked, though it isn't in _PUBLISHED.
  _PUBLISHED="reg/ubuntu:latest-rocm-nightly-${MID} reg/ubuntu:latest-rocm-nightly-${OLD} reg/rocky:latest-rocm-nightly-${OLD}"
  _assert_json_eq "  output" \
    "$(use_published_nightly "${IMAGES_NEW}" "${FULL_TWO_NIGHTLY}" "${NEW}" "${RECENT}" 2>/dev/null)" \
    "$(printf '%s' "${IMAGES_NEW}" | jq -c \
        '.["ubuntu-nightly"].ci_image = "reg/ubuntu:latest-rocm-nightly-20260602-200"
         | .["rocky-nightly"].ci_image = "reg/rocky:latest-rocm-nightly-20260601-100"')" \
    || failures=$((failures+1))

  echo
  echo "Test 12: use_published_nightly announces each fallback with a notice"
  err=$(use_published_nightly "${IMAGES_NEW}" "${FULL_TWO_NIGHTLY}" "${NEW}" "${RECENT}" 2>&1 >/dev/null)
  _assert_json_eq "  notices" \
    "$(printf '%s\n' "${err}" | grep -c '^::notice title=Using an older nightly CI image for ')" 2 \
    || failures=$((failures+1))

  echo
  echo "Test 13: use_published_nightly, no published build -> fails with an error"
  _PUBLISHED="reg/ubuntu:latest-rocm-nightly-${MID} reg/ubuntu:latest-rocm-nightly-${OLD}"
  err=$(use_published_nightly "${IMAGES_NEW}" "${FULL_TWO_NIGHTLY}" "${NEW}" "${RECENT}" 2>&1 >/dev/null)
  rc=$?
  _assert_json_eq "  exit status" "${rc}" 1 || failures=$((failures+1))
  _assert_json_eq "  error names the row" \
    "$(printf '%s\n' "${err}" | grep -c '^::error title=No published nightly CI image for rocky-nightly::')" 1 \
    || failures=$((failures+1))

  echo
  echo "Test 14: use_published_nightly, tag without the build id -> fails with an error"
  _PUBLISHED=""
  err=$(use_published_nightly "${IMAGES_NEW}" "${FULL_TWO_NIGHTLY}" "" "${RECENT}" 2>&1 >/dev/null)
  rc=$?
  _assert_json_eq "  exit status" "${rc}" 1 || failures=$((failures+1))
  _assert_json_eq "  error" \
    "$(printf '%s\n' "${err}" | grep -c '^::error title=Unexpected nightly CI image name::')" 1 \
    || failures=$((failures+1))

  # The same images, tagged for a pull request that changes a Dockerfile, and
  # the expected maps: no artifacts, and every image in an artifact.
  local IMAGES_PR
  IMAGES_PR=$(printf '%s' "${IMAGES_NEW}" \
    | jq -c '.[].ci_image |= sub(":latest-rocm"; ":refs-pull-42-merge-rocm")')
  local NO_ARTIFACTS='.[].ci_image_artifact = ""'
  # CodeQL's image, as AIS_DEFAULT_CI_IMAGE_KEY names it.
  local KEY="ubuntu-nightly"
  local build_CI_images_matrix ci_images published_ci_images

  echo
  echo "Test 15: with_artifact_names names an artifact per key, or none"
  _assert_json_eq "  share" "$(with_artifact_names "${IMAGES_PR}" true)" \
    "$(printf '%s' "${IMAGES_PR}" | jq -c \
        '.["ubuntu-7.2.2"].ci_image_artifact = "hipfile-ci-image-ubuntu-7.2.2"
         | .["ubuntu-nightly"].ci_image_artifact = "hipfile-ci-image-ubuntu-nightly"
         | .["rocky-nightly"].ci_image_artifact = "hipfile-ci-image-rocky-nightly"')" \
    || failures=$((failures+1))
  _assert_json_eq "  don't share" "$(with_artifact_names "${IMAGES_PR}" false)" \
    "$(printf '%s' "${IMAGES_PR}" | jq -c "${NO_ARTIFACTS}")" || failures=$((failures+1))

  echo
  echo "Test 16: plan_ci_images, can push -> builds the missing nightly image, pulls"
  _PUBLISHED="reg/rocky:latest-rocm-nightly-${NEW} reg/ubuntu:latest-rocm-nightly-${MID}"
  plan_ci_images "true" "0" "${FULL_TWO_NIGHTLY}" "${IMAGES_NEW}" "${IMAGES_NEW}" "${NEW}" "${RECENT}" "${KEY}" 2>/dev/null
  _assert_eq "  build_CI_images_matrix" "${build_CI_images_matrix}" \
    '{"include":[{"supported_platforms":"ubuntu","rocm_versions":"nightly"}]}' || failures=$((failures+1))
  _assert_json_eq "  ci_images" "${ci_images}" \
    "$(printf '%s' "${IMAGES_NEW}" | jq -c "${NO_ARTIFACTS}")" || failures=$((failures+1))
  _assert_json_eq "  published_ci_images" "${published_ci_images}" "${ci_images}" \
    || failures=$((failures+1))

  echo
  echo "Test 17: plan_ci_images, can push, Dockerfile change -> builds everything, pulls"
  plan_ci_images "true" "1" "${FULL_TWO_NIGHTLY}" "${IMAGES_PR}" "${IMAGES_NEW}" "${NEW}" "${RECENT}" "${KEY}" 2>/dev/null
  _assert_eq "  build_CI_images_matrix" "${build_CI_images_matrix}" "${FULL_TWO_NIGHTLY}" \
    || failures=$((failures+1))
  _assert_json_eq "  ci_images" "${ci_images}" \
    "$(printf '%s' "${IMAGES_PR}" | jq -c "${NO_ARTIFACTS}")" || failures=$((failures+1))

  echo
  echo "Test 18: plan_ci_images, can't push -> builds nothing, uses the older image"
  plan_ci_images "false" "0" "${FULL_TWO_NIGHTLY}" "${IMAGES_NEW}" "${IMAGES_NEW}" "${NEW}" "${RECENT}" "${KEY}" 2>/dev/null
  _assert_eq "  build_CI_images_matrix" "${build_CI_images_matrix}" '{"include":[]}' \
    || failures=$((failures+1))
  _assert_json_eq "  ci_images" "${ci_images}" \
    "$(printf '%s' "${IMAGES_NEW}" | jq -c \
        '.["ubuntu-nightly"].ci_image = "reg/ubuntu:latest-rocm-nightly-20260602-200"
         | '"${NO_ARTIFACTS}")" \
    || failures=$((failures+1))
  _assert_json_eq "  published_ci_images" "${published_ci_images}" "${ci_images}" \
    || failures=$((failures+1))

  echo
  echo "Test 19: plan_ci_images, can't push, Dockerfile change -> builds everything,"
  echo "         shares it as artifacts, says so, and publishes the older image for CodeQL"
  err=$(plan_ci_images "false" "1" "${FULL_TWO_NIGHTLY}" "${IMAGES_PR}" "${IMAGES_NEW}" \
    "${NEW}" "${RECENT}" "${KEY}" 2>&1 >/dev/null)
  plan_ci_images "false" "1" "${FULL_TWO_NIGHTLY}" "${IMAGES_PR}" "${IMAGES_NEW}" "${NEW}" "${RECENT}" "${KEY}" 2>/dev/null
  _assert_eq "  build_CI_images_matrix" "${build_CI_images_matrix}" "${FULL_TWO_NIGHTLY}" \
    || failures=$((failures+1))
  _assert_json_eq "  ci_images" "${ci_images}" "$(with_artifact_names "${IMAGES_PR}" true)" \
    || failures=$((failures+1))
  _assert_json_eq "  published_ci_images (CodeQL's only)" "${published_ci_images}" \
    '{"ubuntu-nightly":{"ci_image":"reg/ubuntu:latest-rocm-nightly-20260602-200","ci_image_cache":"reg/ubuntu:latest-rocm-nightly-cache","ci_image_artifact":""}}' \
    || failures=$((failures+1))
  _assert_json_eq "  notice" \
    "$(printf '%s\n' "${err}" | grep -c '^::notice title=CI images are shared as artifacts::')" 1 \
    || failures=$((failures+1))
  _assert_json_eq "  no fallback notices" \
    "$(printf '%s\n' "${err}" | grep -c '^::notice title=Using an older')" 0 \
    || failures=$((failures+1))

  echo
  echo "Test 20: plan_ci_images, can't push, Dockerfile change, only CodeQL's image"
  echo "         published -> succeeds (the other platforms come from artifacts)"
  _PUBLISHED="reg/ubuntu:latest-rocm-nightly-${OLD}"
  plan_ci_images "false" "1" "${FULL_TWO_NIGHTLY}" "${IMAGES_PR}" "${IMAGES_NEW}" "${NEW}" "${RECENT}" "${KEY}" 2>/dev/null
  rc=$?
  _assert_json_eq "  exit status" "${rc}" 0 || failures=$((failures+1))
  _assert_json_eq "  published_ci_images" "${published_ci_images}" \
    '{"ubuntu-nightly":{"ci_image":"reg/ubuntu:latest-rocm-nightly-20260601-100","ci_image_cache":"reg/ubuntu:latest-rocm-nightly-cache","ci_image_artifact":""}}' \
    || failures=$((failures+1))
  _assert_json_eq "  ci_images" "${ci_images}" "$(with_artifact_names "${IMAGES_PR}" true)" \
    || failures=$((failures+1))

  echo
  echo "Test 21: plan_ci_images, can't push and nothing published -> fails, either way"
  _PUBLISHED=""
  plan_ci_images "false" "0" "${FULL_TWO_NIGHTLY}" "${IMAGES_NEW}" "${IMAGES_NEW}" "${NEW}" "${RECENT}" "${KEY}" 2>/dev/null
  rc=$?
  _assert_json_eq "  exit status" "${rc}" 1 || failures=$((failures+1))
  plan_ci_images "false" "1" "${FULL_TWO_NIGHTLY}" "${IMAGES_PR}" "${IMAGES_NEW}" "${NEW}" "${RECENT}" "${KEY}" 2>/dev/null
  rc=$?
  _assert_json_eq "  exit status (Dockerfile change)" "${rc}" 1 || failures=$((failures+1))

  echo
  if [ "${failures}" -eq 0 ]; then
    echo "All tests passed."
  else
    echo "${failures} test(s) FAILED."
    return 1
  fi
}

# --- dispatch -------------------------------------------------------------
# When sourced, ${BASH_SOURCE[0]} (this file) differs from ${0} (the caller's
# shell); when executed they are equal. So "!=" means "we are being sourced".
# Do NOT set shell options at top level: sourcing must not mutate the caller.
if [ "${BASH_SOURCE[0]}" != "${0}" ]; then
  # plan_ci_images sets build_CI_images_matrix, ci_images, and
  # published_ci_images for the sourcing CI step. The return makes the source
  # command fail when it does.
  # SC2153: the UPPER_CASE names are CI env vars, not typos of the lowercase args.
  # shellcheck disable=SC2153
  plan_ci_images "${CAN_PUSH_IMAGES}" "${CHANGED_DOCKERFILE}" "${FULL_CI_IMAGES_MATRIX}" \
    "${CI_IMAGES}" "${PUBLISHED_CI_IMAGES}" "${NIGHTLY_BUILD}" "${NIGHTLY_RECENT_BUILDS}" \
    "${AIS_DEFAULT_CI_IMAGE_KEY}" || return 1
else
  case "${1:-}" in
    --test) _run_tests ;;
    *) echo "usage: source build-ci-images-matrix.sh | bash build-ci-images-matrix.sh --test" >&2; exit 2 ;;
  esac
fi
