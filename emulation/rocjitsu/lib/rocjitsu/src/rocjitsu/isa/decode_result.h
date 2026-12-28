// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/result.h"
#include "util/diagnostic.h"

#include <cstdint>
#include <memory>

namespace rocjitsu {

class Instruction;

using DecodeResult = FailureOr<std::unique_ptr<Instruction>>;
using DecodeErrorEmitter = util::DiagnosticEmitter;

DecodeResult invalid_instruction_opcode(uint32_t opcode, const DecodeErrorEmitter &emit_error);

} // namespace rocjitsu
