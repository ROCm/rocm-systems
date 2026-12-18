#!/usr/bin/env bash
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Deletes stale hipFile CI images from GHCR. Used by
# .github/workflows/hipfile-image-cleanup.yml.
#
# For each platform in the CI image catalog, it looks at every version of the
# ghcr.io/<owner>/hipfile/ais_ci_<platform> package and deletes:
#   - tagged versions whose tags are all CI tags that can be deleted
#     (latest-rocm-nightly-<build>[-nvidia], refs-pull-<N>-merge-rocm<ver>,
#     and refs-pull-<N>-merge-rocm-nightly-<build>), and that haven't been
#     updated for RETENTION_DAYS days. The newest nightly image is always
#     kept, even if it's older than that.
#   - untagged versions more than a day old.
# Versions with any other tag are kept, and reported. So is everything that a
# kept image index refers to, directly or through other indexes, whether
# tagged or not.
#
# Every image index is deleted before the versions it refers to, so that one
# that fails to delete still has its children. Nothing is deleted if any
# lookup fails, or if the package changes while the deletions are planned.
#
# The latest-rocm<ver> and latest-rocm-nightly images and their -nvidia and
# -cache variants are always kept. Release branches' CI uses ROCm versions
# that this branch's catalog doesn't list, and CI only rebuilds missing
# nightly images.
#
# Two ways to use it:
#   Run (CI):  ci-image-cleanup.sh [--delete]
#              env: GHCR_OWNER, FULL_CI_IMAGES_MATRIX (from ci-matrices.sh),
#                   RETENTION_DAYS (default 14), GH_TOKEN (for gh)
#              Without --delete, only lists what it would delete.
#   Tests:     ci-image-cleanup.sh --test
#
# The registry and API calls are isolated behind the _list_versions,
# _registry_token, _fetch_manifest, and _delete_version seams, so --test can
# override them and run offline.

# --- pure helpers: the jq, one copy each ----------------------------------

# The parts of CI tags: a ROCm version (10.2.0) and a nightly build
# (20261204-47232659856).
ROCM_VERSION_REGEX='[0-9]+(\.[0-9]+)+'
NIGHTLY_BUILD_REGEX='[0-9]{8}-[0-9]+'

# Matches the CI tags that can be deleted. Only versions whose tags all match
# are deleted.
DELETABLE_TAG_REGEX="^(latest-rocm-nightly-${NIGHTLY_BUILD_REGEX}(-nvidia)?|refs-pull-[0-9]+-merge-rocm(${ROCM_VERSION_REGEX}|-nightly-${NIGHTLY_BUILD_REGEX}))\$"

# Matches the CI tags that are never deleted: latest-rocm<ver> and
# latest-rocm-nightly, and their -nvidia, -cache, and -nvidia-cache variants.
KEEP_TAG_REGEX="^latest-rocm(${ROCM_VERSION_REGEX}|-nightly)(-nvidia)?(-cache)?\$"

# Matches the tags of the nightly images, the newest of which is always kept.
NIGHTLY_TAG_REGEX="^latest-rocm-nightly-${NIGHTLY_BUILD_REGEX}\$"

# Emit the sorted, deduplicated platforms in the catalog.
# Args: full_ci_images_matrix (JSON {include:[...]})
catalog_platforms() {
  local matrix="$1"
  printf '%s' "${matrix}" | jq -c '[.include[].supported_platforms] | unique'
}

# Emit the tagged versions to delete. Ages come from updated_at, which is
# never earlier than created_at, so a version that gained a tag recently
# counts as new.
# Args: versions (JSON array from the GitHub packages API) now (seconds since
#       the epoch) retention_days
select_stale_tagged() {
  local versions="$1" now="$2" retention_days="$3"
  printf '%s' "${versions}" | jq -c \
    --argjson now "${now}" \
    --argjson days "${retention_days}" \
    --arg deletable_tag "${DELETABLE_TAG_REGEX}" \
    --arg nightly_tag "${NIGHTLY_TAG_REGEX}" '
    ($now - $days * 86400) as $cutoff
    | ([ .[] | select(any(.metadata.container.tags[]; test($nightly_tag))) ]
        | max_by(.updated_at) | .id) as $newest_nightly
    | [ .[]
        | .metadata.container.tags as $tags
        | select(($tags | length) > 0)
        | select((.updated_at | fromdateiso8601) < $cutoff)
        | select(.id != $newest_nightly)
        | select(all($tags[]; test($deletable_tag)))
        | {id, name, updated_at, tags: $tags}
      ]'
}

# Emit the untagged versions to delete: those more than a day old.
# Args: versions (JSON array) now
select_stale_untagged() {
  local versions="$1" now="$2"
  printf '%s' "${versions}" | jq -c --argjson now "${now}" '
    [ .[]
      | select((.metadata.container.tags | length) == 0)
      | select((.updated_at | fromdateiso8601) < $now - 86400)
      | {id, name, updated_at, tags: []}
    ]'
}

# The helpers that take more than one JSON value read them all from stdin, since
# a command-line argument is limited to 128 KiB.

# Emit the versions that aren't in stale.
# Args: versions (JSON array) stale (JSON array)
kept_versions() {
  local versions="$1" stale="$2"
  printf '%s\n%s\n' "${versions}" "${stale}" | jq -c '
    input as $stale
    | ([ $stale[].id ]) as $stale_ids
    | [ .[]
        | select(.id | IN($stale_ids[]) | not)
        | {id, name, updated_at, tags: .metadata.container.tags}
      ]'
}

# Emit the versions in stale whose digests aren't in protected_digests.
# Args: stale (JSON array) protected_digests (JSON array)
drop_protected() {
  local stale="$1" protected_digests="$2"
  printf '%s\n%s\n' "${stale}" "${protected_digests}" | jq -c '
    input as $protected
    | [ .[] | select(.name | IN($protected[]) | not) ]'
}

# Emit the digests of an image index's child manifests, or [] for an image
# manifest.
# Args: manifest (JSON)
child_digests() {
  local manifest="$1"
  printf '%s' "${manifest}" | jq -c '[.manifests[]?.digest]'
}

# Emit the digests reachable from roots in graph, roots included.
# Args: roots (JSON array of digests) graph (JSON object mapping each digest to
#       its child digests)
reachable_digests() {
  local roots="$1" graph="$2"
  printf '%s\n%s\n' "${roots}" "${graph}" | jq -c '
    input as $graph
    | [ .[] | recurse($graph[.][]?) ] | unique'
}

# Emit stale in deletion order: every version before the versions it refers
# to, directly or through others, so that no image index is left without its
# children. Otherwise, stale's order is kept.
# Args: stale (JSON array) graph (JSON object, as for reachable_digests)
order_parents_first() {
  local stale="$1" graph="$2"
  printf '%s\n%s\n' "${stale}" "${graph}" | jq -c '
    input as $graph
    # The longest path to a manifest with no children. A version is always
    # higher than everything it refers to.
    | def height:
        [ $graph[.][]? | height + 1 ] | max // 0;
      [ to_entries[] | {i: .key, version: .value, height: (.value.name | height)} ]
      | sort_by(-.height, .i)
      | map(.version)'
}

# Succeed if versions and versions_again list the same versions, with the
# same tags and update times.
# Args: versions (JSON array) versions_again (JSON array)
same_versions() {
  local versions="$1" versions_again="$2"
  printf '%s\n%s\n' "${versions}" "${versions_again}" | jq -e -s '
    map(map({id, updated_at, tags: .metadata.container.tags}) | sort_by(.id))
    | .[0] == .[1]' >/dev/null
}

# Emit the versions of a package to delete, in deletion order: the stale
# versions that nothing kept refers to, directly or through others. This runs
# where errexit is off (cleanup_all calls cleanup_package in an || list), so
# it checks every step.
# Args: versions (JSON array) graph (JSON object, as for reachable_digests)
#       now retention_days
plan_deletions() {
  local versions="$1" graph="$2" now="$3" retention_days="$4"
  local stale_tagged stale_untagged stale roots protected
  stale_tagged=$(select_stale_tagged "${versions}" "${now}" "${retention_days}") || return 1
  stale_untagged=$(select_stale_untagged "${versions}" "${now}") || return 1
  stale=$(printf '%s\n%s\n' "${stale_tagged}" "${stale_untagged}" | jq -c -s 'add') || return 1
  roots=$(kept_versions "${versions}" "${stale}" | jq -c '[.[].name]') || return 1
  protected=$(reachable_digests "${roots}" "${graph}") || return 1
  stale=$(drop_protected "${stale}" "${protected}") || return 1
  order_parents_first "${stale}" "${graph}"
}

# Emit the tags that CI doesn't create: those that are neither deletable nor
# always kept. A version with one is never deleted.
# Args: versions (JSON array)
unknown_tags() {
  local versions="$1"
  printf '%s' "${versions}" | jq -c \
    --arg deletable_tag "${DELETABLE_TAG_REGEX}" \
    --arg keep_tag "${KEEP_TAG_REGEX}" '
    [ .[].metadata.container.tags[]
      | select((test($deletable_tag) or test($keep_tag)) | not)
    ] | unique'
}

# --- impurity seams -------------------------------------------------------

# Emit every version of a package as one JSON array.
# Args: owner package
_list_versions() {
  local owner="$1" package="$2"
  gh api --paginate "/orgs/${owner}/packages/container/${package//\//%2F}/versions?per_page=100" \
    | jq -s -c 'add // []'
}

# Emit an anonymous pull token for a public repository in the registry.
# Args: repository (lower case, e.g. rocm/hipfile/ais_ci_ubuntu)
_registry_token() {
  local repository="$1"
  curl -fsS --retry 4 --retry-all-errors \
    "https://ghcr.io/token?scope=repository:${repository}:pull&service=ghcr.io" \
    | jq -er '.token'
}

# Emit the manifest with the given digest. Retries, since the cleanup fetches
# the manifest of every version.
# Args: repository token digest
_fetch_manifest() {
  local repository="$1" token="$2" digest="$3"
  curl -fsS --retry 4 --retry-all-errors \
    -H "Authorization: Bearer ${token}" \
    -H 'Accept: application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json' \
    "https://ghcr.io/v2/${repository}/manifests/${digest}"
}

# Args: owner package version_id
_delete_version() {
  local owner="$1" package="$2" id="$3"
  gh api --silent --method DELETE "/orgs/${owner}/packages/container/${package//\//%2F}/versions/${id}"
}

# --- orchestration --------------------------------------------------------

# Print one version as a line of the log.
# Args: verb version (JSON)
_print_version() {
  local verb="$1" version="$2"
  printf '%s' "${version}" | jq -r --arg verb "${verb}" \
    '"  \($verb) \(.id) \(.updated_at) \(if (.tags | length) > 0 then (.tags | join(",")) else "untagged " + .name end)"'
}

# Emit the child digests of every version, as a JSON object mapping each
# version's digest to its children.
# Args: repository token versions (JSON array)
manifest_graph() {
  local repository="$1" token="$2" versions="$3"
  local digests digest manifest entry entries=""
  digests=$(printf '%s' "${versions}" | jq -r '.[].name') || return 1
  while read -r digest; do
    [ -n "${digest}" ] || continue
    if ! manifest=$(_fetch_manifest "${repository}" "${token}" "${digest}"); then
      echo "  ERROR: can't fetch manifest ${digest}" >&2
      return 1
    fi
    entry=$(child_digests "${manifest}" | jq -c --arg digest "${digest}" '{($digest): .}') || return 1
    entries+="${entry}"$'\n'
  done <<<"${digests}"
  printf '%s' "${entries}" | jq -c -s 'add // {}'
}

# Delete, or list, the stale versions of one platform's package. Nothing is
# deleted unless every lookup succeeds and the package doesn't change while
# the deletions are planned, and deleting stops at the first failure. Returns
# 1 if anything fails.
# Args: owner platform now retention_days delete (1 or 0)
cleanup_package() {
  local owner="$1" platform="$2" now="$3" retention_days="$4" delete="$5"
  local package="hipfile/ais_ci_${platform}"
  local repository
  repository=$(printf '%s' "${owner}/${package}" | tr '[:upper:]' '[:lower:]')

  echo "Package ${package}:"

  local versions token graph plan
  if ! versions=$(_list_versions "${owner}" "${package}"); then
    echo "  ERROR: can't list the versions; deleting nothing" >&2
    return 1
  fi
  if ! token=$(_registry_token "${repository}"); then
    echo "  ERROR: can't get a registry token; deleting nothing" >&2
    return 1
  fi
  if ! graph=$(manifest_graph "${repository}" "${token}" "${versions}"); then
    echo "  ERROR: can't read the manifests; deleting nothing" >&2
    return 1
  fi
  if ! plan=$(plan_deletions "${versions}" "${graph}" "${now}" "${retention_days}"); then
    echo "  ERROR: can't plan the deletions; deleting nothing" >&2
    return 1
  fi

  kept_versions "${versions}" "${plan}" \
    | jq -r '.[] | select((.tags | length) > 0) | "  keep \(.id) \(.updated_at) \(.tags | join(","))"'
  local unknown
  unknown=$(unknown_tags "${versions}")
  if [ "${unknown}" != "[]" ]; then
    echo "  Kept because their tags aren't CI tags: ${unknown}"
  fi

  # The image workflows can push while the deletions are planned, tagging a
  # stale version or adding an index that refers to one.
  local versions_again
  if [ "${delete}" = "1" ]; then
    if ! versions_again=$(_list_versions "${owner}" "${package}"); then
      echo "  ERROR: can't list the versions again; deleting nothing" >&2
      return 1
    fi
    if ! same_versions "${versions}" "${versions_again}"; then
      echo "  ERROR: the package changed while the deletions were planned; deleting nothing" >&2
      return 1
    fi
  fi

  local verb="would delete" lines version id
  [ "${delete}" = "1" ] && verb="delete"
  if ! lines=$(printf '%s' "${plan}" | jq -c '.[]'); then
    echo "  ERROR: can't read the plan; deleting nothing" >&2
    return 1
  fi
  while read -r version; do
    [ -n "${version}" ] || continue
    _print_version "${verb}" "${version}"
    if [ "${delete}" = "1" ]; then
      if ! id=$(printf '%s' "${version}" | jq -r '.id') || ! [[ "${id}" =~ ^[0-9]+$ ]]; then
        echo "  ERROR: bad version id '${id}'; deleting nothing more" >&2
        return 1
      fi
      # Parents come first, so stopping leaves no kept index without its
      # children.
      if ! _delete_version "${owner}" "${package}" "${id}"; then
        echo "  ERROR: failed to delete ${id}; deleting nothing more" >&2
        return 1
      fi
    fi
  done <<<"${lines}"

  echo "  $(printf '%s' "${versions}" | jq 'length') versions, ${verb} $(printf '%s' "${plan}" | jq 'length')"
}

# Args: owner full_ci_images_matrix now retention_days delete (1 or 0)
cleanup_all() {
  local owner="$1" matrix="$2" now="$3" retention_days="$4" delete="$5"
  local platforms platform failures=0

  platforms=$(catalog_platforms "${matrix}")
  if [ "${platforms}" = "[]" ]; then
    echo "ERROR: the CI image catalog has no platforms" >&2
    return 1
  fi
  for platform in $(printf '%s' "${platforms}" | jq -r '.[]'); do
    cleanup_package "${owner}" "${platform}" "${now}" "${retention_days}" "${delete}" \
      || failures=$((failures + 1))
  done
  [ "${failures}" -eq 0 ]
}

# --- test suite -----------------------------------------------------------

_assert_eq() {
  local label="$1" actual="$2" expected="$3"
  local a_norm e_norm
  a_norm=$(printf '%s' "${actual}" | jq -cS .)
  e_norm=$(printf '%s' "${expected}" | jq -cS .)
  if [ "${a_norm}" = "${e_norm}" ]; then
    printf '  PASS  %s\n        -> %s\n' "${label}" "${a_norm}"
  else
    printf '  FAIL  %s\n        expected: %s\n        got:      %s\n' \
      "${label}" "${e_norm}" "${a_norm}"
    return 1
  fi
}

# Emit a version as the GitHub packages API does.
# Args: id updated_at tags (JSON array)
_fixture_version() {
  jq -c -n --argjson id "$1" --arg at "$2" --argjson tags "$3" \
    '{id: $id, name: ("sha256:" + ($id | tostring)), created_at: $at, updated_at: $at,
      metadata: {package_type: "container", container: {tags: $tags}}}'
}

_run_tests() {
  set -uo pipefail
  local failures=0

  # 2026-12-04T00:00:00Z
  local NOW=1796342400
  local OLD="2026-11-01T00:00:00Z" RECENT="2026-12-01T00:00:00Z" TODAY="2026-12-03T12:00:00Z"
  local MATRIX='{"include":[
    {"supported_platforms":"ubuntu","rocm_versions":"10.2.0"},
    {"supported_platforms":"ubuntu","rocm_versions":"nightly"},
    {"supported_platforms":"rocky","rocm_versions":"nightly"}]}'

  echo "Test 1: catalog_platforms lists each platform once"
  _assert_eq "  output" "$(catalog_platforms "${MATRIX}")" '["rocky","ubuntu"]' \
    || failures=$((failures+1))

  local VERSIONS
  VERSIONS=$(jq -c -s . <<EOF
$(_fixture_version 1 "${OLD}" '["latest-rocm10.2.0"]')
$(_fixture_version 2 "${OLD}" '["latest-rocm10.2.0-cache"]')
$(_fixture_version 3 "${OLD}" '["latest-rocm-nightly-cache"]')
$(_fixture_version 4 "${OLD}" '["latest-rocm7.2.0"]')
$(_fixture_version 5 "${OLD}" '["latest-rocm7.2.0-nvidia-cache"]')
$(_fixture_version 6 "${OLD}" '["latest-rocm-nightly-20261101-1"]')
$(_fixture_version 7 "${RECENT}" '["latest-rocm-nightly-20261201-2"]')
$(_fixture_version 8 "${OLD}" '["refs-pull-12-merge-rocm10.2.0"]')
$(_fixture_version 9 "${RECENT}" '["refs-pull-13-merge-rocm10.2.0"]')
$(_fixture_version 10 "${OLD}" '["refs-pull-14-merge-rocm-nightly-20261101-1"]')
$(_fixture_version 11 "${OLD}" '["hello-world"]')
$(_fixture_version 12 "${OLD}" '["latest-rocm7.2.0","hello-world"]')
$(_fixture_version 13 "${OLD}" '[]')
$(_fixture_version 14 "${OLD}" '[]')
$(_fixture_version 15 "${TODAY}" '[]')
$(_fixture_version 16 "${OLD}" '[]')
$(_fixture_version 17 "${OLD}" '[]')
$(_fixture_version 18 "${OLD}" '["latest-rocm-backup"]')
$(_fixture_version 19 "${OLD}" '["refs-pull-12-merge-rocm10.2.0-backup"]')
$(_fixture_version 20 "${OLD}" '["latest-rocm-nightly-20261101-1-nvidia"]')
$(_fixture_version 21 "${OLD}" '["latest-rocm-nightly-nvidia-cache"]')
EOF
)

  echo
  echo "Test 2: select_stale_tagged picks old deletable CI tags, but not the"
  echo "        latest-rocm images, their caches, or tags CI doesn't create"
  _assert_eq "  ids" \
    "$(select_stale_tagged "${VERSIONS}" "${NOW}" 14 | jq -c '[.[].id]')" \
    '[6,8,10,20]' || failures=$((failures+1))

  echo
  echo "Test 3: select_stale_tagged keeps the newest nightly, however old, and"
  echo "        only a nightly image can be the newest"
  local OLD_NIGHTLIES
  OLD_NIGHTLIES=$(jq -c -s . <<EOF
$(_fixture_version 1 "2026-10-01T00:00:00Z" '["latest-rocm-nightly-20261001-1"]')
$(_fixture_version 2 "2026-10-02T00:00:00Z" '["latest-rocm-nightly-20261002-2"]')
$(_fixture_version 3 "2026-10-03T00:00:00Z" '["latest-rocm-nightly-cache"]')
$(_fixture_version 4 "2026-10-04T00:00:00Z" '["latest-rocm-nightly-20261004-4-backup"]')
$(_fixture_version 5 "2026-10-05T00:00:00Z" '["latest-rocm-nightly-20261005-5-nvidia"]')
EOF
)
  _assert_eq "  ids" \
    "$(select_stale_tagged "${OLD_NIGHTLIES}" "${NOW}" 14 | jq -c '[.[].id]')" \
    '[1,5]' || failures=$((failures+1))

  echo
  echo "Test 4: select_stale_tagged honors the retention period"
  _assert_eq "  ids, 60 days" \
    "$(select_stale_tagged "${VERSIONS}" "${NOW}" 60 | jq -c '[.[].id]')" \
    '[]' || failures=$((failures+1))

  echo
  echo "Test 5: kept_versions is every version that isn't stale"
  _assert_eq "  ids" \
    "$(kept_versions "${VERSIONS}" "$(select_stale_tagged "${VERSIONS}" "${NOW}" 14)" | jq -c '[.[].id]')" \
    '[1,2,3,4,5,7,9,11,12,13,14,15,16,17,18,19,21]' || failures=$((failures+1))

  echo
  echo "Test 6: select_stale_untagged picks untagged versions more than a day old"
  _assert_eq "  ids" \
    "$(select_stale_untagged "${VERSIONS}" "${NOW}" | jq -c '[.[].id]')" \
    '[13,14,16,17]' || failures=$((failures+1))

  echo
  echo "Test 7: drop_protected removes protected digests"
  _assert_eq "  ids" \
    "$(drop_protected "$(select_stale_untagged "${VERSIONS}" "${NOW}")" '["sha256:14","sha256:99"]' | jq -c '[.[].id]')" \
    '[13,16,17]' || failures=$((failures+1))

  echo
  echo "Test 8: child_digests lists an index's manifests, and nothing for a manifest"
  _assert_eq "  index" \
    "$(child_digests '{"mediaType":"application/vnd.oci.image.index.v1+json","manifests":[{"digest":"sha256:a"},{"digest":"sha256:b"}]}')" \
    '["sha256:a","sha256:b"]' || failures=$((failures+1))
  _assert_eq "  manifest" \
    "$(child_digests '{"mediaType":"application/vnd.oci.image.manifest.v1+json","layers":[{"digest":"sha256:c"}]}')" \
    '[]' || failures=$((failures+1))

  # The image indexes among VERSIONS:
  #   - kept version 1 refers to untagged version 14 and to stale tagged
  #     version 8, which refers to untagged version 13.
  #   - recent untagged version 15 refers to version 16.
  #   - stale untagged version 17 refers to stale tagged version 10.
  local GRAPH='{"sha256:1":["sha256:14","sha256:8"],"sha256:8":["sha256:13"],
    "sha256:15":["sha256:16"],"sha256:17":["sha256:10"]}'

  echo
  echo "Test 9: reachable_digests follows indexes all the way down"
  _assert_eq "  digests" \
    "$(reachable_digests '["sha256:1","sha256:15"]' "${GRAPH}")" \
    '["sha256:1","sha256:13","sha256:14","sha256:15","sha256:16","sha256:8"]' \
    || failures=$((failures+1))

  echo
  echo "Test 10: order_parents_first puts every index before what it refers to"
  _assert_eq "  chain" \
    "$(order_parents_first '[{"name":"c"},{"name":"b"},{"name":"x"},{"name":"a"}]' \
      '{"a":["b"],"b":["c"]}' | jq -c '[.[].name]')" \
    '["a","b","c","x"]' || failures=$((failures+1))
  _assert_eq "  untagged index before its tagged child" \
    "$(order_parents_first \
      "$(printf '%s' "${VERSIONS}" | jq -c '[.[] | select(.id | IN(6, 10, 17))]')" \
      "${GRAPH}" | jq -c '[.[].id]')" \
    '[17,6,10]' || failures=$((failures+1))

  echo
  echo "Test 11: same_versions notices new versions and changed tags"
  local status=0
  same_versions "${VERSIONS}" "$(printf '%s' "${VERSIONS}" | jq -c 'reverse')" || status=$?
  _assert_eq "  reordered" "${status}" 0 || failures=$((failures+1))
  status=0
  same_versions "${VERSIONS}" \
    "$(printf '%s' "${VERSIONS}" | jq -c ". + [$(_fixture_version 99 "${TODAY}" '[]')]")" || status=$?
  _assert_eq "  new version" "${status}" 1 || failures=$((failures+1))
  status=0
  same_versions "${VERSIONS}" \
    "$(printf '%s' "${VERSIONS}" | jq -c '(.[] | select(.id == 13) | .metadata.container.tags) = ["latest-rocm10.2.0"]')" \
    || status=$?
  _assert_eq "  new tag" "${status}" 1 || failures=$((failures+1))

  echo
  echo "Test 12: plan_deletions keeps what kept versions refer to, and orders"
  echo "         parents first"
  _assert_eq "  ids" \
    "$(plan_deletions "${VERSIONS}" "${GRAPH}" "${NOW}" 14 | jq -c '[.[].id]')" \
    '[17,6,10,20]' || failures=$((failures+1))

  echo
  echo "Test 13: unknown_tags reports tags that CI doesn't create, matching CI's"
  echo "         tags in full"
  _assert_eq "  fixture" "$(unknown_tags "${VERSIONS}")" \
    '["hello-world","latest-rocm-backup","refs-pull-12-merge-rocm10.2.0-backup"]' \
    || failures=$((failures+1))
  local TAGS='["latest-rocm10.2.0","latest-rocm10.2.0-nvidia-cache","latest-rocm-nightly",
    "latest-rocm-nightly-nvidia-cache","latest-rocm-nightly-20261101-1-nvidia",
    "refs-pull-1-merge-rocm10.2.0","refs-pull-1-merge-rocm-nightly-20261101-1",
    "latest-rocm","latest-rocm10","latest-rocm10.2.0-backup","latest-rocm-nightly-1-2",
    "latest-rocm-nightly-20261101-1-cache","refs-pull-x-merge-rocm10.2.0",
    "refs-pull-1-merge-rocm-nightly"]'
  _assert_eq "  formats" \
    "$(unknown_tags "$(jq -c -n --argjson tags "${TAGS}" '[{metadata: {container: {tags: $tags}}}]')")" \
    '["latest-rocm","latest-rocm-nightly-1-2","latest-rocm-nightly-20261101-1-cache","latest-rocm10",
      "latest-rocm10.2.0-backup","refs-pull-1-merge-rocm-nightly","refs-pull-x-merge-rocm10.2.0"]' \
    || failures=$((failures+1))

  # Offline seams. Visible to cleanup_package via bash dynamic scoping.
  local _DELETED="" _FETCH_FAILS="" _DELETE_FAILS="" _LISTED=""
  local _TMP_DIR
  _TMP_DIR=$(mktemp -d)
  # When _LISTED names a file, every listing after the first adds a version.
  _list_versions() {
    if [ -n "${_LISTED}" ] && [ -e "${_LISTED}" ]; then
      printf '%s' "${VERSIONS}" | jq -c ". + [$(_fixture_version 99 "${TODAY}" '[]')]"
      return
    fi
    [ -n "${_LISTED}" ] && : >"${_LISTED}"
    printf '%s' "${VERSIONS}"
  }
  _registry_token() { echo token; }
  _fetch_manifest() {
    [ "$3" = "${_FETCH_FAILS}" ] && return 1
    printf '%s' "${GRAPH}" | jq -c --arg digest "$3" '{manifests: [(.[$digest] // [])[] | {digest: .}]}'
  }
  _delete_version() {
    [ "$3" = "${_DELETE_FAILS}" ] && return 1
    _DELETED="${_DELETED}$3 "
  }

  echo
  echo "Test 14: manifest_graph lists every version's children"
  local graph
  graph=$(manifest_graph repository token "${VERSIONS}")
  _assert_eq "  versions" "$(printf '%s' "${graph}" | jq 'length')" 21 || failures=$((failures+1))
  _assert_eq "  indexes" "$(printf '%s' "${graph}" | jq -c 'with_entries(select(.value != []))')" \
    "${GRAPH}" || failures=$((failures+1))

  echo
  echo "Test 15: cleanup_package --delete deletes parents first, keeping"
  echo "         everything a kept version refers to"
  cleanup_package ROCm ubuntu "${NOW}" 14 1 >/dev/null
  _assert_eq "  deleted" "\"${_DELETED}\"" '"17 6 10 20 "' || failures=$((failures+1))

  echo
  echo "Test 16: cleanup_package without --delete deletes nothing"
  _DELETED=""
  cleanup_package ROCm ubuntu "${NOW}" 14 0 >/dev/null
  _assert_eq "  deleted" "\"${_DELETED}\"" '""' || failures=$((failures+1))

  echo
  echo "Test 17: cleanup_package deletes nothing, and fails, when a lookup fails"
  for _FETCH_FAILS in sha256:7 sha256:17; do
    _DELETED="" status=0
    cleanup_package ROCm ubuntu "${NOW}" 14 1 >/dev/null 2>&1 || status=$?
    _assert_eq "  deleted, ${_FETCH_FAILS} fails" "\"${_DELETED}\"" '""' || failures=$((failures+1))
    _assert_eq "  status, ${_FETCH_FAILS} fails" "${status}" 1 || failures=$((failures+1))
  done
  _FETCH_FAILS=""

  echo
  echo "Test 18: cleanup_package stops deleting, and fails, when a deletion fails,"
  echo "         leaving the failed index's children"
  _DELETED="" _DELETE_FAILS=17 status=0
  cleanup_package ROCm ubuntu "${NOW}" 14 1 >/dev/null 2>&1 || status=$?
  _assert_eq "  deleted" "\"${_DELETED}\"" '""' || failures=$((failures+1))
  _assert_eq "  status" "${status}" 1 || failures=$((failures+1))
  _DELETE_FAILS=""

  echo
  echo "Test 19: cleanup_package deletes nothing, and fails, when the package"
  echo "         changes while the deletions are planned"
  _DELETED="" _LISTED="${_TMP_DIR}/listed" status=0
  cleanup_package ROCm ubuntu "${NOW}" 14 1 >/dev/null 2>&1 || status=$?
  _assert_eq "  deleted" "\"${_DELETED}\"" '""' || failures=$((failures+1))
  _assert_eq "  status" "${status}" 1 || failures=$((failures+1))
  _LISTED=""
  rm -rf "${_TMP_DIR}"

  echo
  echo "Test 20: cleanup_all fails on an empty catalog"
  status=0
  cleanup_all ROCm '{"include":[]}' "${NOW}" 14 0 >/dev/null 2>&1 || status=$?
  _assert_eq "  status" "${status}" 1 || failures=$((failures+1))

  echo
  if [ "${failures}" -eq 0 ]; then
    echo "All tests passed."
  else
    echo "${failures} test(s) FAILED."
    return 1
  fi
}

# --- dispatch -------------------------------------------------------------

set -euo pipefail
case "${1:-}" in
  --test) _run_tests ;;
  ""|--delete)
    delete=0
    [ "${1:-}" = "--delete" ] && delete=1
    cleanup_all "${GHCR_OWNER:?}" "${FULL_CI_IMAGES_MATRIX:?}" "$(date +%s)" \
      "${RETENTION_DAYS:-14}" "${delete}"
    ;;
  *) echo "usage: ci-image-cleanup.sh [--delete] | ci-image-cleanup.sh --test" >&2; exit 2 ;;
esac
