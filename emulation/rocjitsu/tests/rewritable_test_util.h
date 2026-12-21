// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file rewritable_test_util.h
/// @brief A CodeObjectPatcher that may grow `.text`, for tests whose code object should satisfy
///        every ElfAssumption, and checks for code objects that break one.

#pragma once

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/patch/code_object_patcher.h"
#include "rocjitsu/code/patch/text_edit_error.h"

#include <gtest/gtest.h>

#include <optional>

namespace rocjitsu::test_support {

/// @brief A patcher built from @p object verified as a RewritableCodeObject. When @p object breaks
/// an ElfAssumption, the test fails here and the returned patcher refuses to grow `.text`.
inline CodeObjectPatcher rewritable_patcher(const AmdGpuCodeObject &object) {
  ElfAssumption broken = ElfAssumption::OneExecutableText;
  const FailureOr<RewritableCodeObject> rewritable = RewritableCodeObject::verify(object, broken);
  if (rewritable.failed()) {
    ADD_FAILURE() << "test code object breaks an ELF assumption: "
                  << elf_assumption_message(broken);
    return CodeObjectPatcher(object);
  }
  return CodeObjectPatcher(rewritable.value());
}

/// @brief The first ElfAssumption @p object breaks, or nullopt when it satisfies every one.
inline std::optional<ElfAssumption> broken_elf_assumption(const AmdGpuCodeObject &object) {
  ElfAssumption broken = ElfAssumption::OneExecutableText;
  if (RewritableCodeObject::verify(object, broken).succeeded()) {
    return std::nullopt;
  }
  return broken;
}

/// @brief Expects @p error to be the Instrumentor's refusal of an object that breaks
/// @p assumption.
inline void expect_elf_assumption_refusal(const std::optional<TextEditError> &error,
                                          ElfAssumption assumption) {
  ASSERT_TRUE(error.has_value());
  EXPECT_EQ(error->code, assumption == ElfAssumption::ContainsCode
                             ? TextEditErrorCode::NothingToRewrite
                             : TextEditErrorCode::InvalidImage);
  EXPECT_EQ(error->message, elf_assumption_message(assumption));
}

} // namespace rocjitsu::test_support
