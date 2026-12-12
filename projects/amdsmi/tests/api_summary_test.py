# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import contextlib
import io
import os
import pathlib
import re
import sys
import tempfile
import unittest

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import api_summary

HEADER = pathlib.Path(__file__).resolve().parents[1] / "include" / "amd_smi" / "amdsmi.h"

# Shaped like amdsmi.h: the prose after @ingroup holds "(...);", with and
# without an amdsmi_ name before it, which the old parser read as the API.
SYNTHETIC_HEADER = """
/**
 *  @brief Get the node power information.
 *
 *  @ingroup tagNodeInfo
 *
 *  The limit is the bound that ::amdsmi_set_npm_limit
 *  checks before the write (mirroring ::amdsmi_set_power_cap);
 *  callers may still query it here.
 */
amdsmi_status_t amdsmi_get_npm_info(amdsmi_node_handle node_handle, amdsmi_npm_info_t* info);

/**
 *  @brief Read the staged fields.
 *
 *  @ingroup tagAMPP
 *
 *  Node-wide fields are read only on the primary GPU (oam_id == 0); they are
 *  omitted on any other GPU.
 */
amdsmi_status_t amdsmi_get_ampp_fields(amdsmi_processor_handle processor_handle,
                                       amdsmi_ampp_field_t* fields);

/**
 *  @brief Which tier of statistics to return.
 *
 *  @ingroup tagNicInfo
 */
typedef enum {
  AMDSMI_NIC_STAT_SCOPE_DEFAULT = 0
} amdsmi_nic_stat_scope_t;

/**
 *  @brief A helper without a group tag, so not an API.
 */
amdsmi_status_t amdsmi_internal_helper(void);

/**
 *  @brief Set the memory partition mode.
 *
 *  @ingroup tagGPUMemoryPartition
 */
amdsmi_status_t amdsmi_set_gpu_memory_partition(amdsmi_processor_handle processor_handle,
                                                amdsmi_memory_partition_type_t memory_partition);

/**
 *  @brief Get the memory partition mode.
 *
 *  @ingroup tagGPUMemoryPartition
 */
amdsmi_status_t amdsmi_get_gpu_memory_partition(amdsmi_processor_handle processor_handle,
                                                char *memory_partition, uint32_t len);
"""

# Python test output; test_partition.py adds a label after the API name.
TEST_LOG = [
    "\t### amdsmi_set_gpu_memory_partition(gpu=0, mode=NPS1):",
    "\tAMDSMI API Returned  0, AMDSMI_STATUS_SUCCESS",
    "\t### amdsmi_set_gpu_memory_partition idempotent(gpu=0, mode=NPS1):",
    "\tAMDSMI API Returned  0, AMDSMI_STATUS_SUCCESS",
    "\t### amdsmi_get_gpu_memory_partition(gpu=1):",
    "\tAMDSMI API Returned  2, AMDSMI_STATUS_NOT_SUPPORTED",
    "\t### amdsmi_get_gpu_memory_partition post-idempotent-set(gpu=1):",
    "\tAMDSMI API Returned  2, AMDSMI_STATUS_NOT_SUPPORTED",
]


def declared_functions(header):
    """Every amdsmi_ name called or declared outside comments in *header*."""
    code = re.sub(r"/\*.*?\*/", " ", header, flags=re.DOTALL)
    code = re.sub(r"//[^\n]*", " ", code)
    return set(re.findall(r"\b(amdsmi_\w+)\s*\(", code))


class ApiSummaryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = pathlib.Path(tmp.name)
        # --output_dir set, so the script does not look for the git checkout
        api_summary.args = api_summary.Parse_Command_Line(
            f"--verbose ERROR --output_dir {self.out}"
        )

    def test_header_names_come_from_declarations(self):
        self.assertEqual(
            list(api_summary.ReadAmdsmiHeader(SYNTHETIC_HEADER)),
            [
                "amdsmi_get_ampp_fields",
                "amdsmi_get_gpu_memory_partition",
                "amdsmi_get_npm_info",
                "amdsmi_set_gpu_memory_partition",
            ],
        )

    def test_real_header_matches_its_declarations(self):
        header = HEADER.read_text()
        apis = set(api_summary.ReadAmdsmiHeader(header))
        declared = declared_functions(header)
        self.assertEqual(
            apis,
            declared,
            "APIs are the declarations after an @ingroup doc comment; "
            f"not declared: {sorted(apis - declared)}, "
            f"no @ingroup doc comment: {sorted(declared - apis)}",
        )

    def test_labelled_marker_counts_for_its_api(self):
        api_map, api_support_map = api_summary.ReadTestingInput({"py_func_test": TEST_LOG})
        self.assertEqual(
            api_map["py_func_test"],
            {"amdsmi_set_gpu_memory_partition": 2, "amdsmi_get_gpu_memory_partition": 2},
        )
        self.assertEqual(
            api_support_map,
            {"amdsmi_set_gpu_memory_partition": 2, "amdsmi_get_gpu_memory_partition": 0},
        )

    def test_support_follows_the_status_after_each_marker(self):
        log = [
            # NOT_SUPPORTED first, SUCCESS later: supported from the SUCCESS on
            "\t### amdsmi_get_npm_info(node=0):",
            "\tAMDSMI API Returned  2, AMDSMI_STATUS_NOT_SUPPORTED",
            "\t### amdsmi_get_npm_info(node=1):",
            "\tAMDSMI API Returned  0, AMDSMI_STATUS_SUCCESS",
            # an error that is not "not supported" does not count as supported
            "\t### amdsmi_get_ampp_fields(gpu=0):",
            "\tAMDSMI API Returned  1, AMDSMI_STATUS_INVAL",
            # no status line after the marker: counted as supported
            "\t### amdsmi_get_gpu_memory_partition(gpu=0):",
            "\tmemory_partition: NPS1",
        ]
        _, api_support_map = api_summary.ReadTestingInput({"py_func_test": log})
        self.assertEqual(
            api_support_map,
            {
                "amdsmi_get_npm_info": 1,
                "amdsmi_get_ampp_fields": 0,
                "amdsmi_get_gpu_memory_partition": 1,
            },
        )

    def test_report_lists_each_api_once(self):
        header = self.out / "amdsmi.h"
        header.write_text(SYNTHETIC_HEADER)
        log = self.out / "py_func_test.log"
        log.write_text("\n".join(TEST_LOG))
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            rc = api_summary.Main(str(header), {"py_func_test": str(log)})
        support = (self.out / "_api_summary_support.txt").read_text()

        self.assertEqual(rc, 0)
        self.assertEqual(errors.getvalue(), "")
        self.assertIn("APIs Supported: 1\n\tamdsmi_set_gpu_memory_partition()\n", support)
        self.assertIn("APIs Not Supported: 1\n\tamdsmi_get_gpu_memory_partition()\n", support)


if __name__ == "__main__":
    unittest.main()
