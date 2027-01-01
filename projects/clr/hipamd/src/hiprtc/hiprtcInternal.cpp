/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hiprtcInternal.hpp"

#include <algorithm>
#include <fstream>
#include <streambuf>
#include <vector>

#include <sys/stat.h>

#include "vdi_common.hpp"
#include "rocclr/utils/flags.hpp"

#include "../hip_comgr_helper.hpp"

namespace hiprtc {

namespace {
void crashWithMessage(std::string message) {
#ifdef HIPRTC_USE_EXCEPTIONS
  throw std::runtime_error(message);
#else
  guarantee(false, message.c_str());
#endif
}

bool isProfileRuntimeOption(const std::string& option) {
  auto isExactOrJoined = [&option](const char* spelling) {
    return option == spelling || option.rfind(std::string(spelling) + "=", 0) == 0;
  };
  return isExactOrJoined("-fprofile-generate") || isExactOrJoined("-fcs-profile-generate") ||
         isExactOrJoined("-fprofile-instr-generate") ||
         isExactOrJoined("-fprofile-generate-cold-function-coverage") ||
         option == "-fcreate-profile" || option == "-noprofilelib";
}

// The program name is only a label, but COMGR uses the name of the source data as a file name
// under its temporary directory, and the compiler derives the names of its temporary and output
// files from it. Keep path separators out of the name, so that a name such as "../../file" or
// "/abs/file" cannot make COMGR write the source outside of that directory. "." and ".." are
// directories, and a name close to the limit of a file name (255 bytes) makes the compilation
// fail or drop its output. Keep the end of a long name, where the file extension is.
std::string toSourceFileName(std::string name) {
  constexpr size_t kMaxLength = 128;
  std::replace_if(
      name.begin(), name.end(), [](char c) { return c == '/' || c == '\\'; }, '_');
  if (name == "." || name == "..") {
    name.assign(name.size(), '_');
  } else if (name.size() > kMaxLength) {
    name.erase(0, name.size() - kMaxLength);
  }
  return name;
}
}  // namespace

// RTC Compile Program Member Functions
RTCCompileProgram::RTCCompileProgram(std::string name_) : hip::RTCProgram(name_), fgpu_rdc_(false) {
  if ((compile_input_.Create() != AMD_COMGR_STATUS_SUCCESS) ||
      (link_input_.Create() != AMD_COMGR_STATUS_SUCCESS)) {
    crashWithMessage("Failed to allocate internal hiprtc structure");
  }
  // Add internal header
  if (!addBuiltinHeader()) {
    crashWithMessage("Unable to add internal header");
  }

  // Add compile options
  const std::string hipVerOpt{"--hip-version=" + std::to_string(HIP_VERSION_MAJOR) + '.' +
                              std::to_string(HIP_VERSION_MINOR) + '.' +
                              std::to_string(HIP_VERSION_PATCH)};
  const std::string hipVerMajor{"-DHIP_VERSION_MAJOR=" + std::to_string(HIP_VERSION_MAJOR)};
  const std::string hipVerMinor{"-DHIP_VERSION_MINOR=" + std::to_string(HIP_VERSION_MINOR)};
  const std::string hipVerPatch{"-DHIP_VERSION_PATCH=" + std::to_string(HIP_VERSION_PATCH)};

  compile_options_.reserve(20);  // count of options below
  compile_options_.push_back("-O3");

  if (!(GPU_ENABLE_WGP_MODE)) {
    compile_options_.push_back("-mcumode");
  }

  compile_options_.push_back(hipVerOpt);
  compile_options_.push_back(hipVerMajor);
  compile_options_.push_back(hipVerMinor);
  compile_options_.push_back(hipVerPatch);
  compile_options_.push_back("-Wno-gnu-line-marker");
  compile_options_.push_back("-Wno-missing-prototypes");
#ifdef _WIN32
  compile_options_.push_back("-target");
  compile_options_.push_back("x86_64-pc-windows-msvc");
  compile_options_.push_back("-fms-extensions");
  compile_options_.push_back("-fms-compatibility");
#endif
#if DEVICE_ADDRESS_SANITIZER
  compile_options_.push_back("-fsanitize=address");
#endif
  AppendCompileOptions();
}

bool RTCCompileProgram::addSource(const std::string& source, const std::string& name) {
  if (source.size() == 0 || name.size() == 0) {
    LogError("Error in hiprtc: source or name is of size 0 in addSource");
    return false;
  }
  source_code_ += source;
  source_name_ = toSourceFileName(name);
  return true;
}

// addSource_impl is a different function because we need to add source when we track mangled
// objects
bool RTCCompileProgram::addSource_impl() {
  // Compiling the program again must not add its source a second time.
  amd_comgr_status_t status =
      amd::Comgr::data_set_remove(compile_input_.get(), AMD_COMGR_DATA_KIND_SOURCE);
  if (status != AMD_COMGR_STATUS_SUCCESS) {
    LogPrintfError("Error in hiprtc: unable to remove the previous source, status: %d", status);
    return false;
  }
  std::string_view vsource(source_code_.data(), source_code_.size());
  if (!hip::helpers::addCodeObjData(compile_input_, vsource, source_name_,
                                    AMD_COMGR_DATA_KIND_SOURCE)) {
    return false;
  }
  return true;
}

bool RTCCompileProgram::addHeader(const std::string& source, const std::string& name) {
  if (source.size() == 0 || name.size() == 0) {
    LogError("Error in hiprtc: source or name is of size 0 in addHeader");
    return false;
  }
  std::string_view vsource(source.data(), source.size());
  if (!hip::helpers::addCodeObjData(compile_input_, vsource, name, AMD_COMGR_DATA_KIND_INCLUDE)) {
    return false;
  }
  return true;
}

bool RTCCompileProgram::addBuiltinHeader() {
  std::string_view source(__hipRTC_header, __hipRTC_header_size);
  std::string name{"hiprtc_runtime.h"};
  if (!hip::helpers::addCodeObjData(compile_input_, source, name, AMD_COMGR_DATA_KIND_INCLUDE)) {
    return false;
  }
  return true;
}

bool RTCCompileProgram::findExeOptions(const std::vector<std::string>& options,
                                       std::vector<std::string>& exe_options) {
  for (size_t i = 0; i < options.size(); ++i) {
    // -mllvm options passed by the app such as "-mllvm" "-amdgpu-early-inline-all=true"
    if (options[i] == "-mllvm") {
      if (options.size() == (i + 1)) {
        LogInfo(
            "-mllvm option passed by the app, it comes as a pair but there is no option after "
            "this");
        return false;
      }
      exe_options.push_back(options[i]);
      exe_options.push_back(options[i + 1]);
    }
    // Options like -Rpass=inline
    if (options[i].find("-Rpass=") == 0) {
      exe_options.push_back(options[i]);
    }
  }
  return true;
}

bool RTCCompileProgram::transformOptions(std::vector<std::string>& compile_options) {
  auto getValueOf = [](const std::string& option) {
    std::string res;
    auto f = std::find(option.begin(), option.end(), '=');
    if (f != option.end()) res = std::string(f + 1, option.end());
    return res;
  };

  for (auto& i : compile_options) {
    if (i == "-hip-pch") {
      LogInfo(
          "-hip-pch is deprecated option, has no impact on execution of new hiprtc programs, it "
          "can be removed");
      i.clear();
      continue;
    }
    // Some rtc samples use --gpu-architecture
    if (i.rfind("--gpu-architecture=", 0) == 0) {
      LogInfo("--gpu-architecture is nvcc option, transforming it to --offload-arch option");
      auto val = getValueOf(i);
      i = "--offload-arch=" + val;
      continue;
    }
  }

  // Removed consumed options
  compile_options.erase(
      std::remove(compile_options.begin(), compile_options.end(), std::string("")),
      compile_options.end());
  
  ir_kind_ = AMD_COMGR_DATA_KIND_BC;

  if (auto res = std::find_if(
          compile_options.begin(), compile_options.end(),
          [](const std::string& str) { return str.find("--offload-arch=") != std::string::npos; });
      res != compile_options.end()) {
    auto isaName = getValueOf(*res);
    isa_ = "amdgcn-amd-amdhsa--" + isaName;
    // check if spirv output is requested
    if (isaName == "amdgcnspirv") {
      isa_ = "spirv64-amd-amdhsa-unknown-" + isaName;
      ir_kind_ = AMD_COMGR_DATA_KIND_SPIRV;
    }
    settings_.offloadArchProvided = true;
    return true;
  }
  // App has not provided the gpu archiecture, need to find it
  return findIsa();
}

bool RTCCompileProgram::compile(const std::vector<std::string>& options, bool fgpu_rdc) {
  if (!addSource_impl()) {
    LogError("Error in hiprtc: unable to add source code");
    return false;
  }

  fgpu_rdc_ = fgpu_rdc;


  // Append compile options
  std::vector<std::string> compileOpts(compile_options_);
  compileOpts.reserve(compile_options_.size() + options.size() + 2);
  compileOpts.insert(compileOpts.end(), options.begin(), options.end());

  if (!transformOptions(compileOpts)) {
    LogError("Error in hiprtc: unable to transform options");
    return false;
  }
  
  if (ir_kind_ == AMD_COMGR_DATA_KIND_SPIRV && fgpu_rdc_) {
    LogError("Error in hiprtc: SPIRV output is not supported with fgpu-rdc");
    return false;
  }

  if (ir_kind_ == AMD_COMGR_DATA_KIND_SPIRV || fgpu_rdc_) {
    // Generate SPIRV or Bitcode binary
    if (!hip::helpers::compileToIR(compile_input_, isa_, compileOpts, build_log_,
                                   ir_, ir_kind_)) {
      LogError("Error in hiprtc: unable to compile source to SPIRV or Bitcode binary");
      return false;
    }
  } else {
    LogInfo("Using the new path of comgr");
    std::vector<std::string> linkOpts(link_options_);
    // Profile generation needs the device runtime at the final COMGR link.
    for (const auto& option : compileOpts) {
      if (isProfileRuntimeOption(option)) {
        linkOpts.push_back(option);
      }
    }
    if (!hip::helpers::compileToExecutable(compile_input_, isa_, compileOpts, linkOpts, build_log_,
                                           executable_)) {
      LogError("Failing to compile to realloc");
      return false;
    }
  }

  if (!mangled_names_.empty()) {
    if (ir_kind_ == AMD_COMGR_DATA_KIND_SPIRV) {
      // COMGR's name-expression map does not accept raw SPIRV.
      LogError("Error in hiprtc: name expressions are not supported with SPIRV output");
      return false;
    }
    auto& compile_step_output = fgpu_rdc_ ? ir_ : executable_;
    if (!hip::helpers::fillMangledNames(compile_step_output, mangled_names_, fgpu_rdc_)) {
      LogError("Error in hiprtc: unable to fill mangled names");
      return false;
    }
  }

  return true;
}


void RTCCompileProgram::stripNamedExpression(std::string& strippedName) {
  if (strippedName.back() == ')') {
    strippedName.pop_back();
    strippedName.erase(0, strippedName.find('('));
  }
  if (strippedName.front() == '&') {
    strippedName.erase(0, 1);
  }
}

bool RTCCompileProgram::trackMangledName(std::string& name) {
  std::scoped_lock lock(lock_);

  if (name.size() == 0) return false;

  std::string strippedName = name;
  stripNamedExpression(strippedName);

  mangled_names_.insert(std::pair<std::string, std::string>(strippedName, ""));

  std::string gcn_expr = "__amdgcn_name_expr_";
  std::string size = std::to_string(mangled_names_.size());
  const auto var1{"\n static __device__ const void* " + gcn_expr + size + "[]= {\"" + strippedName +
                  "\", (void*)&" + strippedName + "};"};
  const auto var2{"\n static auto __amdgcn_name_expr_stub_" + size + " = " + gcn_expr + size +
                  ";\n"};
  const auto code{var1 + var2};

  source_code_ += code;
  return true;
}

bool RTCCompileProgram::getMangledName(const char* name_expression, const char** loweredName) {
  std::string strippedName = name_expression;
  stripNamedExpression(strippedName);

  if (auto dres = mangled_names_.find(strippedName); dres != mangled_names_.end()) {
    if (dres->second.size() != 0) {
      *loweredName = dres->second.c_str();
      return true;
    } else
      return false;
  }
  return false;
}

bool RTCCompileProgram::GetBitcode(char* bitcode) {
  if (ir_.size() <= 0 || ir_kind_ == AMD_COMGR_DATA_KIND_UNDEF) {
    return false;
  }

  std::copy(ir_.begin(), ir_.end(), bitcode);
  return true;
}

bool RTCCompileProgram::GetBitcodeSize(size_t* bitcode_size) {
  if (ir_.size() <= 0 || ir_kind_ == AMD_COMGR_DATA_KIND_UNDEF) {
    return false;
  }

  *bitcode_size = ir_.size();
  return true;
}
}  // namespace hiprtc
