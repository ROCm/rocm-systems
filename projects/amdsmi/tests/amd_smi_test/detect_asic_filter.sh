#!/bin/bash
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# detect_asic_filter.sh — Detect the GPU ASIC and build the appropriate
# gtest negative filter from amdsmitst.exclude.
#
# Usage:
#   source amdsmitst.exclude        # loads FILTER[] and BLACKLIST_ALL_ASICS
#   source detect_asic_filter.sh    # sets GTEST_EXCLUDE
#   ./amdsmitst --gtest_filter="-${GTEST_EXCLUDE}"
#
# AMDSMI_TEST_GFX=<gfx> (optional, for example gfx1100): choose the filter for this gfx target
# instead of for the first GPU found. A CI job routed to one gfx target sets it, because a host
# can own GPUs of several models. The filter key is the ASIC name from GFX_TO_ASIC, else the
# gfx_target_version (the key of ip-discovery GPUs), else the gfx name. A log line says when
# the variable applies. The tests still run on every GPU, so on a host with two GPU models
# the filter follows the target, not the GPUs the tests touch.
#
# Requires: FILTER (associative array) and BLACKLIST_ALL_ASICS from
#           amdsmitst.exclude to already be sourced.

# ---------- gfx string to ASIC name mapping ----------
# Maps TARGET_GRAPHICS_VERSION strings from amd-smi to the ASIC name or
# gfx_target_version used as FILTER keys in amdsmitst.exclude.
declare -A GFX_TO_ASIC=(
    [gfx900]=vega10
    [gfx906]=vega20
    [gfx908]=arcturus
    [gfx90a]=aldebaran
    [gfx940]=90400
    [gfx941]=90401
    [gfx942]=90402
    [gfx1030]=sienna_cichlid
)

# FILTER key for a gfx name: the ASIC name from GFX_TO_ASIC, else its gfx_target_version (the
# key style of ip-discovery GPUs, such as FILTER[90400]), else the gfx name itself. Prints
# nothing when amdsmitst.exclude has none of them.
filter_key_for_gfx() {
    local gfx=$1 digits=${1#gfx} version="" key
    if [[ "$digits" =~ ^[0-9]+[0-9a-f][0-9a-f]$ ]]; then
        # gfx90a -> 90010: major, one minor digit, one stepping digit (hex).
        version=$(( ${digits:0:${#digits}-2} * 10000 + 16#${digits: -2:1} * 100 + 16#${digits: -1} ))
    fi
    for key in "${GFX_TO_ASIC[$gfx]:-}" "$version" "$gfx"; do
        if [ -n "$key" ] && [ -n "${FILTER[$key]+x}" ]; then
            echo "$key"
            return 0
        fi
    done
    return 0
}

# ---------- ASIC detection ----------
# Method 1: KFD topology nodes expose the ASIC name.  Newer GPUs
# ("ip discovery") require gfx_target_version from the node properties.
ASIC_NAME=""
for node_dir in /sys/class/kfd/kfd/topology/nodes/*/; do
    if [ -f "${node_dir}name" ]; then
        node_name=$(cat "${node_dir}name" 2>/dev/null | tr -d '[:space:]')
        if [ -n "$node_name" ] && [ "$node_name" != "ip_discovery" ] && \
           [ "$node_name" != "ipdiscovery" ]; then
            ASIC_NAME="$node_name"
            break
        fi
        # For ip discovery nodes, fall back to gfx_target_version
        if [ "$node_name" = "ip_discovery" ] || [ "$node_name" = "ipdiscovery" ]; then
            if [ -f "${node_dir}properties" ]; then
                gfx_ver=$(grep 'gfx_target_version' "${node_dir}properties" 2>/dev/null | awk '{print $2}')
                if [ -n "$gfx_ver" ] && [ "$gfx_ver" != "0" ]; then
                    ASIC_NAME="$gfx_ver"
                    break
                fi
            fi
        fi
    fi
done

# Method 2: If KFD topology didn't yield an ASIC, try amd-smi.
# This is more reliable inside Docker containers where sysfs may be
# partially mounted.
if [ -z "$ASIC_NAME" ] && command -v amd-smi >/dev/null 2>&1; then
    gfx_str=$(amd-smi static --asic 2>/dev/null \
              | grep 'TARGET_GRAPHICS_VERSION' \
              | head -1 \
              | awk '{print $NF}')
    if [ -n "$gfx_str" ]; then
        # Map gfx string to FILTER key
        key=$(filter_key_for_gfx "$gfx_str")
        if [ -n "$key" ]; then
            ASIC_NAME="$key"
            echo "KFD detection failed — amd-smi detected $gfx_str → $ASIC_NAME" >&2
        else
            echo "KFD detection failed — amd-smi detected $gfx_str (no FILTER mapping)" >&2
        fi
    fi
fi

# A CI job routed to one gfx target picks its filter by that target, not by the first GPU found:
# a host can own several GPU models. No FILTER entry for the target means the global list.
if [ -n "${AMDSMI_TEST_GFX:-}" ]; then
    detected_asic="${ASIC_NAME:-unknown}"
    ASIC_NAME=$(filter_key_for_gfx "$AMDSMI_TEST_GFX")
    if [ -n "$ASIC_NAME" ]; then
        echo "AMDSMI_TEST_GFX=$AMDSMI_TEST_GFX overrides the detected ASIC ($detected_asic): filter key $ASIC_NAME" >&2
    else
        echo "AMDSMI_TEST_GFX=$AMDSMI_TEST_GFX overrides the detected ASIC ($detected_asic): no FILTER entry, using the global list" >&2
    fi
fi

# ---------- Virtualization detection ----------
VIRT_MODE=""
virt_file=$(find /sys/class/drm/card*/device/ -name 'current_virtualization_mode' 2>/dev/null | head -1)
if [ -n "$virt_file" ]; then
    virt_val=$(cat "$virt_file" 2>/dev/null | tr -d '[:space:]')
    if [ "$virt_val" = "SRIOV" ] || [ "$virt_val" = "VF" ]; then
        VIRT_MODE="virtualization"
    fi
fi

# ---------- Build combined gtest exclude filter ----------
# Start with the ASIC-specific blacklist, or fall back to the global one.
if [ -n "$ASIC_NAME" ] && [ -n "${FILTER[$ASIC_NAME]+x}" ]; then
    GTEST_EXCLUDE="${FILTER[$ASIC_NAME]}"
    echo "Detected ASIC: $ASIC_NAME — using device-specific blacklist" >&2
else
    GTEST_EXCLUDE="${BLACKLIST_ALL_ASICS}"
    echo "ASIC '${ASIC_NAME:-unknown}' has no specific filter — using global blacklist" >&2
fi

# Layer on virtualization exclusions if running in a VM/VF.
if [ -n "$VIRT_MODE" ] && [ -n "${FILTER[$VIRT_MODE]+x}" ]; then
    GTEST_EXCLUDE="${GTEST_EXCLUDE}${FILTER[$VIRT_MODE]}"
    echo "Virtualization detected — appending virtualization blacklist" >&2
fi

echo "Final gtest negative filter: -${GTEST_EXCLUDE}" >&2
