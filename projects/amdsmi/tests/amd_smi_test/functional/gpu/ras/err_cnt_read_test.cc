// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "err_cnt_read.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>

#include "amd_smi/amdsmi.h"
#include "test_common.h"

TestErrCntRead::TestErrCntRead() : TestBase() {
  set_title("AMDSMI Error Count Read Test");
  set_description(
      "The Error Count Read tests verifies that error counts"
      " can be read properly.");
}

TestErrCntRead::~TestErrCntRead(void) {}

void TestErrCntRead::SetUp(void) {
  TestBase::SetUp();

  return;
}

void TestErrCntRead::DisplayTestInfo(void) { TestBase::DisplayTestInfo(); }

void TestErrCntRead::DisplayResults(void) const {
  TestBase::DisplayResults();
  return;
}

void TestErrCntRead::Close() {
  // This will close handles opened within amdsmitst utility calls and call
  // amdsmi_shut_down(), so it should be done after other hsa cleanup
  TestBase::Close();
}

void TestErrCntRead::Run(void) {
  amdsmi_status_t err;
  amdsmi_error_count_t ec;
  amdsmi_error_count_t total_ec;
  uint64_t enabled_mask;
  amdsmi_ras_err_state_t err_state;

  TestBase::Run();
  PRINT_VERBOSITY();
  if (setup_failed_) {
    IF_VERB(STANDARD) { std::cout << "** SetUp Failed for this test. Skipping.**" << std::endl; }
    return;
  }

  for (uint32_t x = 0; x < num_iterations(); ++x) {
    for (uint32_t i = 0; i < num_monitor_devs(); ++i) {
      PrintDeviceHeader(processor_handles_[i]);

      // An invalid block is rejected before any support check, so this holds on every GPU.
      for (const uint64_t value : {uint64_t{0},
                                   static_cast<uint64_t>(AMDSMI_GPU_BLOCK_UMC) |
                                       static_cast<uint64_t>(AMDSMI_GPU_BLOCK_SDMA),
                                   static_cast<uint64_t>(AMDSMI_GPU_BLOCK_LAST) << 1,
                                   static_cast<uint64_t>(AMDSMI_GPU_BLOCK_RESERVED)}) {
        const auto block = static_cast<amdsmi_gpu_block_t>(value);
        std::ostringstream block_hex;
        block_hex << "0x" << std::hex << value;
        const std::string args = "gpu=" + std::to_string(i) + ", block=" + block_hex.str();

        DISPLAY_AMDSMI_API("amdsmi_get_gpu_ecc_status", args, VERB(STANDARD));
        err = amdsmi_get_gpu_ecc_status(processor_handles_[i], block, &err_state);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_INVAL);
        ASSERT_EQ(err, AMDSMI_STATUS_INVAL);

        DISPLAY_AMDSMI_API("amdsmi_get_gpu_ras_block_features_enabled", args, VERB(STANDARD));
        err = amdsmi_get_gpu_ras_block_features_enabled(processor_handles_[i], block, &err_state);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_INVAL);
        ASSERT_EQ(err, AMDSMI_STATUS_INVAL);
      }

      DISPLAY_AMDSMI_API("amdsmi_get_gpu_total_ecc_count", "gpu=" + std::to_string(i),
                         VERB(STANDARD));
      err = amdsmi_get_gpu_total_ecc_count(processor_handles_[i], &total_ec);
      DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_SUCCESS);
      if (err == AMDSMI_STATUS_NOT_SUPPORTED) {
        IF_VERB(STANDARD) { std::cout << "\t**Total ECC counts: N/A" << std::endl; }
      } else {
        CHK_ERR_ASRT(err)
        IF_VERB(STANDARD) {
          std::cout << "\t**Total ECC counts: " << std::endl;
          std::cout << "\t\tCorrectable errors: " << total_ec.correctable_count << std::endl;
          std::cout << "\t\tUncorrectable errors: " << total_ec.uncorrectable_count << std::endl;
          std::cout << "\t\tDeferred errors: " << total_ec.deferred_count << std::endl;
        }
      }
      // Verify api support checking functionality is working
      DISPLAY_AMDSMI_API("amdsmi_get_gpu_total_ecc_count(nullptr check)",
                         "gpu=" + std::to_string(i), VERB(STANDARD));
      err = amdsmi_get_gpu_total_ecc_count(processor_handles_[i], nullptr);
      DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_INVAL);
      ASSERT_EQ(err, AMDSMI_STATUS_INVAL);

      DISPLAY_AMDSMI_API("amdsmi_get_gpu_ecc_enabled", "gpu=" + std::to_string(i), VERB(STANDARD));
      err = amdsmi_get_gpu_ecc_enabled(processor_handles_[i], &enabled_mask);
      DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_SUCCESS);
      if (err == AMDSMI_STATUS_NOT_SUPPORTED) {
        // Verify api support checking functionality is working
        DISPLAY_AMDSMI_API("amdsmi_get_gpu_ecc_enabled", "gpu=" + std::to_string(i),
                           VERB(STANDARD));
        err = amdsmi_get_gpu_ecc_enabled(processor_handles_[i], nullptr);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_INVAL);
        ASSERT_EQ(err, AMDSMI_STATUS_NOT_SUPPORTED);
        continue;
      } else {
        CHK_ERR_ASRT(err)

        // Verify api support checking functionality is working
        DISPLAY_AMDSMI_API("amdsmi_get_gpu_ecc_enabled", "gpu=" + std::to_string(i),
                           VERB(STANDARD));
        err = amdsmi_get_gpu_ecc_enabled(processor_handles_[i], nullptr);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_INVAL);
        ASSERT_EQ(err, AMDSMI_STATUS_INVAL);

        IF_VERB(STANDARD) {
          std::cout << "Block Error Mask: 0x" << std::hex << enabled_mask << std::dec << std::endl;
          std::string enabled_names;
          uint32_t enabled_count = 0;
          for (uint64_t b = AMDSMI_GPU_BLOCK_FIRST; b <= AMDSMI_GPU_BLOCK_LAST; b = b * 2) {
            if (enabled_mask & b) {
              if (enabled_count++ > 0) {
                enabled_names += ", ";
              }
              enabled_names += GetBlockNameStr(static_cast<amdsmi_gpu_block_t>(b));
            }
          }
          std::cout << "Enabled blocks: (" << enabled_count << ")" << (enabled_count > 0 ? " " : "")
                    << enabled_names << std::endl;
        }
      }

      for (uint64_t b = AMDSMI_GPU_BLOCK_FIRST; b <= AMDSMI_GPU_BLOCK_LAST; b = b * 2) {
        DISPLAY_AMDSMI_API("amdsmi_get_gpu_ecc_status",
                           "gpu=" + std::to_string(i) +
                               ", block=" + GetBlockNameStr(static_cast<amdsmi_gpu_block_t>(b)),
                           VERB(STANDARD));
        err = amdsmi_get_gpu_ecc_status(processor_handles_[i], static_cast<amdsmi_gpu_block_t>(b),
                                        &err_state);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_SUCCESS);
        CHK_ERR_ASRT(err)
        IF_VERB(STANDARD) {
          std::cout << "\t**Error Count status for "
                    << GetBlockNameStr(static_cast<amdsmi_gpu_block_t>(b))
                    << " block: " << GetErrStateNameStr(err_state) << std::endl;
        }
        // Verify api support checking functionality is working
        DISPLAY_AMDSMI_API("amdsmi_get_gpu_ecc_status",
                           "gpu=" + std::to_string(i) +
                               ", block=" + GetBlockNameStr(static_cast<amdsmi_gpu_block_t>(b)),
                           VERB(STANDARD));
        err = amdsmi_get_gpu_ecc_status(processor_handles_[i], static_cast<amdsmi_gpu_block_t>(b),
                                        nullptr);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_INVAL);
        ASSERT_EQ(err, AMDSMI_STATUS_INVAL);

        DISPLAY_AMDSMI_API("amdsmi_get_gpu_ras_block_features_enabled",
                           "gpu=" + std::to_string(i) +
                               ", block=" + GetBlockNameStr(static_cast<amdsmi_gpu_block_t>(b)),
                           VERB(STANDARD));
        err = amdsmi_get_gpu_ras_block_features_enabled(
            processor_handles_[i], static_cast<amdsmi_gpu_block_t>(b), &err_state);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_SUCCESS);
        ASSERT_TRUE(err == AMDSMI_STATUS_SUCCESS || err == AMDSMI_STATUS_NOT_SUPPORTED);

        DISPLAY_AMDSMI_API("amdsmi_get_gpu_ecc_count",
                           "gpu=" + std::to_string(i) +
                               ", block=" + GetBlockNameStr(static_cast<amdsmi_gpu_block_t>(b)),
                           VERB(STANDARD));
        err = amdsmi_get_gpu_ecc_count(processor_handles_[i], static_cast<amdsmi_gpu_block_t>(b),
                                       &ec);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_SUCCESS);

        if (err == AMDSMI_STATUS_NOT_SUPPORTED) {
          IF_VERB(STANDARD) {
            std::cout << "\t**Error Count for "
                      << GetBlockNameStr(static_cast<amdsmi_gpu_block_t>(b))
                      << ": Not supported for this device or error accessing file" << std::endl;
          }
          // Verify api support checking functionality is working
          DISPLAY_AMDSMI_API("amdsmi_get_gpu_ecc_count",
                             "gpu=" + std::to_string(i) +
                                 ", block=" + GetBlockNameStr(static_cast<amdsmi_gpu_block_t>(b)),
                             VERB(STANDARD));
          err = amdsmi_get_gpu_ecc_count(processor_handles_[i], static_cast<amdsmi_gpu_block_t>(b),
                                         nullptr);
          DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_INVAL);
          ASSERT_TRUE(err == AMDSMI_STATUS_NOT_SUPPORTED);

        } else {
          CHK_ERR_ASRT(err)
          IF_VERB(STANDARD) {
            std::cout << "\t**Error counts for "
                      << GetBlockNameStr(static_cast<amdsmi_gpu_block_t>(b))
                      << " block: " << std::endl;
            std::cout << "\t\tCorrectable errors: " << ec.correctable_count << std::endl;
            std::cout << "\t\tUncorrectable errors: " << ec.uncorrectable_count << std::endl;
          }
          // Verify api support checking functionality is working
          DISPLAY_AMDSMI_API("amdsmi_get_gpu_ecc_count",
                             "gpu=" + std::to_string(i) +
                                 ", block=" + GetBlockNameStr(static_cast<amdsmi_gpu_block_t>(b)),
                             VERB(STANDARD));
          err = amdsmi_get_gpu_ecc_count(processor_handles_[i], static_cast<amdsmi_gpu_block_t>(b),
                                         nullptr);
          DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_INVAL);
          ASSERT_EQ(err, AMDSMI_STATUS_INVAL);
        }
      }
    }
  }
}
