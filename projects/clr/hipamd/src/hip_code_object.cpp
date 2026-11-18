/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hip_code_object.hpp"
#include "amd_hsa_elf.hpp"

#include <cstring>

#include <hip/driver_types.h>
#include "hip/hip_runtime_api.h"
#include "hip/hip_runtime.h"
#include "hip_internal.hpp"
#include "platform/program.hpp"
#include <elf/elf.hpp>
#include "comgrctx.hpp"
#include "hip_comgr_helper.hpp"
#include "hip_platform.hpp"

namespace hip {
hipError_t ihipFree(void* ptr);

namespace {
hipError_t writeManagedVarPointer(amd::Memory& pointer_symbol, void* managed_allocation,
                                  const std::string& name, int device_id) {
  const amd::Device& device = *g_devices.at(device_id)->devices()[0];
  if (!device.writeDeviceGlobal(pointer_symbol, 0, pointer_symbol.getSize(), &managed_allocation)) {
    LogPrintfError("Failed to write the device pointer of managed var %s on device %d",
                   name.c_str(), device_id);
    return hipErrorRuntimeMemory;
  }
  return hipSuccess;
}
}  // namespace

hipError_t DynCO::loadCodeObject(const char* fname, const void* image, bool init_global_vars,
                                 std::vector<char>* image_storage) {
  std::scoped_lock lock(dclock_);

  // Number of devices = 1 in dynamic code object
  fb_info_ = new FatBinaryInfo(fname, image);
  std::vector<hip::Device*> devices = {g_devices[device_id_]};
  IHIP_RETURN_ONFAIL(fb_info_->ExtractFatBinaryUsingCOMGR(devices, image_storage));

  device::Program* dev_program = nullptr;
  if (amd::Program* program = fb_info_->GetProgram(device_id_); program != nullptr) {
    dev_program = program->getDeviceProgram(*g_devices[device_id_]->devices()[0]);
  }
  if (dev_program != nullptr) {
    dev_program->enableCodeObjSymbolCache();
  }
  MAKE_SCOPE_GUARD(symbol_cache_guard, [dev_program]() {
    if (dev_program != nullptr) dev_program->releaseCodeObjSymbolCache();
  });

  // No Lazy loading for DynCO
  IHIP_RETURN_ONFAIL(fb_info_->BuildProgram(device_id_));

  module_ = fb_info_->Module(device_id_);

  if (init_global_vars) {
    // Primary library/module loads own global and managed-variable state.
    IHIP_RETURN_ONFAIL(populateDynGlobalVars());
  }

  // Define Global functions
  IHIP_RETURN_ONFAIL(populateDynGlobalFuncs());

  return hipSuccess;
}

hipError_t DynCO::bindManagedVarsFrom(DynCO& primary) {
  std::vector<std::pair<Var*, void*>> managed_vars;
  {
    std::scoped_lock lock(primary.dclock_);
    for (const auto& [_, primary_var] : primary.vars_) {
      if (primary_var->GetVarKind() == Var::DVK_Managed) {
        managed_vars.emplace_back(primary_var, primary_var->GetManagedVarPtr());
      }
    }
  }
  if (managed_vars.empty()) {
    return hipSuccess;
  }

  managed_var_primary_ = &primary;
  for (const auto& [primary_var, managed_allocation] : managed_vars) {
    amd::Memory* pointer_symbol = nullptr;
    {
      std::scoped_lock lock(primary.dclock_);
      IHIP_RETURN_ONFAIL(primary_var->GetDeviceVar(&pointer_symbol, device_id_, module_));
    }
    if (pointer_symbol == nullptr) {
      LogPrintfError("Managed var %s has no device symbol on device %d",
                     primary_var->GetName().c_str(), device_id_);
      return hipErrorInvalidSymbol;
    }

    IHIP_RETURN_ONFAIL(writeManagedVarPointer(*pointer_symbol, managed_allocation,
                                              primary_var->GetName(), device_id_));
  }
  return hipSuccess;
}

void DynCO::releaseManagedVarViews() {
  if (managed_var_primary_ == nullptr) {
    return;
  }

  std::scoped_lock lock(managed_var_primary_->dclock_);
  for (const auto& [_, primary_var] : managed_var_primary_->vars_) {
    if (primary_var->GetVarKind() == Var::DVK_Managed) {
      primary_var->releaseDeviceVar(device_id_);
    }
  }
  managed_var_primary_ = nullptr;
}

// Dynamic Code Object
DynCO::~DynCO() {
  // Release primary Var views of this module before destroying their backing storage.
  releaseManagedVarViews();
  std::scoped_lock lock(dclock_);

  for (auto& elem : vars_) {
    if (elem.second->GetVarKind() == Var::DVK_Managed) {
      [[maybe_unused]] hipError_t err = ihipFree(elem.second->GetManagedVarPtr());
      assert(err == hipSuccess && "Failed to free managed variable pointer");
    }

    delete elem.second;
  }
  vars_.clear();

  for (auto& elem : functions_) {
    delete elem.second;
  }
  functions_.clear();

  delete fb_info_;
}

hipError_t DynCO::GetDeviceVar(amd::Memory** mem, const std::string& var_name) {
  std::scoped_lock lock(dclock_);

  auto it = vars_.find(var_name);
  if (it == vars_.end()) {
    LogPrintfError("Cannot find the Var: %s ", var_name.c_str());
    return hipErrorNotFound;
  }

  return it->second->GetDeviceVar(mem, device_id_, module_);
}

hip::Var* DynCO::getVar(const std::string& var_name) {
  std::scoped_lock lock(dclock_);
  auto it = vars_.find(var_name);
  return (it != vars_.end()) ? it->second : nullptr;
}

hipError_t DynCO::GetGlobal(const std::string& name, void** dptr, size_t* bytes) {
  std::scoped_lock lock(dclock_);
  if (dptr != nullptr) {
    *dptr = nullptr;
  }
  IHIP_RETURN_ONFAIL(getManagedVarPointer(name, dptr, bytes));
  if ((dptr != nullptr && *dptr == nullptr) || (bytes != nullptr && *bytes == 0)) {
    amd::Memory* mem = nullptr;
    IHIP_RETURN_ONFAIL(GetDeviceVar(&mem, name));
    if (dptr != nullptr) {
      *dptr = memDevPtr(mem);
    }
    if (bytes != nullptr) {
      *bytes = mem->getSize();
    }
  }
  return hipSuccess;
}

hipError_t DynCO::GetManaged(const std::string& name, void** dptr, size_t* bytes) {
  std::scoped_lock lock(dclock_);
  auto it = vars_.find(name);
  if (it == vars_.end() || it->second->GetVarKind() != Var::DVK_Managed) {
    return hipErrorNotFound;
  }
  if (dptr != nullptr) {
    *dptr = it->second->GetManagedVarPtr();
  }
  if (bytes != nullptr) {
    *bytes = it->second->GetSize();
  }
  return hipSuccess;
}

std::vector<std::string> DynCO::getFunctionNames() {
  std::scoped_lock lock(dclock_);
  std::vector<std::string> names;
  names.reserve(functions_.size());
  for (const auto& kv : functions_) {
    names.push_back(kv.first);
  }
  return names;
}

hipError_t DynCO::getDynFunc(hipFunction_t* hfunc, const std::string& func_name) {
  std::scoped_lock lock(dclock_);

  if (hfunc == nullptr) {
    return hipErrorInvalidValue;
  }

  auto it = functions_.find(func_name);
  if (it == functions_.end()) {
    LogPrintfInfo("Cannot find the function: %s", func_name.c_str());
    return hipErrorNotFound;
  }

  /* See if this could be solved */
  return it->second->GetDynFunc(hfunc, module_, device_id_);
}

hipError_t DynCO::getFuncCount(unsigned int* count) {
  std::scoped_lock lock(dclock_);
  if (count == nullptr) {
    return hipErrorInvalidValue;
  }
  *count = functions_.size();
  return hipSuccess;
}

hipError_t DynCO::enumerateFunctions(hipFunction_t* functions, unsigned int numFunctions) {
  std::scoped_lock lock(dclock_);

  assert(functions != nullptr);
  unsigned int count = 0;
  for (const auto& kv : functions_) {
    if (count >= numFunctions) {
      break;
    }
    hipFunction_t hfunc = nullptr;
    auto ret = kv.second->GetDynFunc(&hfunc, module_, device_id_);
    if (ret != hipSuccess) {
      return ret;
    }
    functions[count++] = hfunc;
  }
  return hipSuccess;
}

hipError_t DynCO::initDynManagedVars(const std::string& managedVar) {
  std::scoped_lock lock(dclock_);
  amd::Memory* initializer = nullptr;
  void* managed_allocation = nullptr;
  hipError_t status = hipSuccess;
  // The ".managed" symbol holds the variable's initial bytes and full size.
  status = GetDeviceVar(&initializer, managedVar + ".managed");
  if (status != hipSuccess) {
    ClPrint(amd::LOG_ERROR, amd::LOG_API, "Status %d, failed to get .managed device variable:%s",
            status, managedVar.c_str());
    return status;
  }
  // Allocate managed memory for these symbols
  status = ihipMallocManaged(&managed_allocation, initializer->getSize(), 0,
                             /*use_host_ptr=*/false, ManagedMemOwner::kModuleVariable);
  guarantee(status == hipSuccess, "Status %d, failed to allocate managed memory", status);

  // update as manager variable and set managed memory pointer and size
  auto it = vars_.find(managedVar);
  it->second->SetManagedVarInfo(managed_allocation, initializer->getSize());

  // copy initial value to the managed variable to the managed memory allocated
  hip::Stream* stream = hip::getNullStream();
  if (stream != nullptr) {
    status = ihipMemcpy(managed_allocation, reinterpret_cast<address>(memDevPtr(initializer)),
                        initializer->getSize(), hipMemcpyDeviceToDevice, *stream);
    if (status != hipSuccess) {
      ClPrint(amd::LOG_ERROR, amd::LOG_API, "Status %d, failed to copy managed initializer:%s",
              status, managedVar.c_str());
      return status;
    }
  } else {
    ClPrint(amd::LOG_ERROR, amd::LOG_API, "Host Queue is NULL");
    return hipErrorInvalidResourceHandle;
  }

  // The managed variable's device symbol stores the address of the managed allocation.
  amd::Memory* pointer_symbol = nullptr;
  status = GetDeviceVar(&pointer_symbol, managedVar);
  if (status != hipSuccess) {
    ClPrint(amd::LOG_ERROR, amd::LOG_API, "Status %d, failed to get managed device variable:%s",
            status, managedVar.c_str());
    return status;
  }
  return writeManagedVarPointer(*pointer_symbol, managed_allocation, managedVar, device_id_);
}

hipError_t DynCO::populateDynGlobalVars() {
  std::scoped_lock lock(dclock_);
  hipError_t err = hipSuccess;
  std::vector<std::string> var_names;
  std::string managedVarExt = ".managed";
  // For Dynamic Modules there is only one hipFatBinaryDevInfo_
  device::Program* dev_program =
      fb_info_->GetProgram(device_id_)->getDeviceProgram(*g_devices[device_id_]->devices()[0]);

  if (!dev_program->getGlobalVarFromCodeObj(&var_names)) {
    LogPrintfError("Could not get Global vars from Code Obj for Module: 0x%x", module_);
    return hipErrorSharedObjectSymbolNotFound;
  }

  for (auto& elem : var_names) {
    vars_.insert(
        std::make_pair(elem, new Var(elem, Var::DeviceVarKind::DVK_Variable, 0, nullptr)));
  }

  for (auto& elem : var_names) {
    if (elem.find(managedVarExt) != std::string::npos) {
      std::string managedVar = elem;
      managedVar.erase(managedVar.length() - managedVarExt.length(), managedVarExt.length());
      err = initDynManagedVars(managedVar);
    }
  }
  return err;
}

hipError_t DynCO::populateDynGlobalFuncs() {
  std::scoped_lock lock(dclock_);

  std::vector<std::string> func_names;
  device::Program* dev_program =
      fb_info_->GetProgram(device_id_)->getDeviceProgram(*g_devices[device_id_]->devices()[0]);

  // Get all the global func names from COMGR
  if (!dev_program->getGlobalFuncFromCodeObj(&func_names)) {
    LogPrintfError("Could not get Global Funcs from Code Obj for Module: 0x%x", module_);
    return hipErrorSharedObjectSymbolNotFound;
  }

  // COMGR returns every AMD_COMGR_SYMBOL_TYPE_FUNC entry in the ELF, which
  // includes C++ ABI helpers like __cxa_deleted_virtual that have no HSA
  // kernel symbol. Filter to user-callable kernels — anything else would
  // SIGABRT inside Function::BuildKernel's findSymbol guarantee when later
  // resolved via hipLibraryEnumerateKernels / hipLibraryGetKernel.
  amd::Program* amd_program = as_amd(reinterpret_cast<cl_program>(module_));
  for (auto& elem : func_names) {
    if (amd_program == nullptr || amd_program->findSymbol(elem.c_str()) == nullptr) continue;
    // if symbols are init/fini, we trim them out
    // These are ASAN specific symbols and we do not bubble them up to the user
    // This means something like count of kernels in code object remains the same.
#if DEVICE_ADDRESS_SANITIZER
    if (elem == "amdgcn.device.init" || elem == "amdgcn.device.fini") {
      continue;
    }
#endif
    functions_.insert(std::make_pair(elem, new Function(elem)));
  }

  return hipSuccess;
}

// Static Code Object
StatCO::StatCO(const PlatformState& owner) : owner_(owner) {}

StatCO::~StatCO() {
  std::scoped_lock lock(sclock_);

  for (auto& elem : functions_) {
    delete elem.second;
  }
  functions_.clear();

  for (auto& elem : vars_) {
    delete elem.second;
  }
  vars_.clear();
}

hipError_t StatCO::DigestFatBinary(const void* data, FatBinaryInfo*& programs) {
  std::scoped_lock lock(sclock_);

  if (programs != nullptr) {
    return hipSuccess;
  }

  // Fat binary wrapper structure (matches hip_platform.cpp definition)
  // Defined locally to keep kpack integration as implementation detail
  struct __CudaFatBinaryWrapper {
    unsigned int magic;
    unsigned int version;
    void* binary;
    void* dummy1;  // reserved1: bundle index for multi-TU binaries
  };

  // Check if this is a kpack'd binary (HIPK magic)
  const auto* wrapper = reinterpret_cast<const __CudaFatBinaryWrapper*>(data);
  if (wrapper->magic == symbols::kHipkMagic && wrapper->version == 1) {
    // Discover binary path from the wrapper address using existing CLR utility
    std::string binary_path;
    size_t file_offset = 0;
    if (!amd::Os::FindFileNameFromAddress(data, &binary_path, &file_offset)) {
      LogError("Failed to discover binary path for kpack loading");
      return hipErrorNoBinaryForGpu;
    }

    // Get bundle index from wrapper->dummy1 (reserved1 field)
    // For multi-TU binaries, this identifies which bundle this wrapper corresponds to
    uint64_t bundle_index = reinterpret_cast<uintptr_t>(wrapper->dummy1);

    // wrapper->binary points to msgpack metadata
    // ExtractKpackBinary will error if ROCM_KPACK_ENABLED=OFF
    FatBinaryInfo* fatBinaryInfo = new FatBinaryInfo(
        FatBinaryInfo::KpackParams{wrapper->binary, std::move(binary_path), bundle_index});
    hipError_t err = fatBinaryInfo->ExtractKpackBinary(g_devices);
    programs = fatBinaryInfo;
    return err;
  }

  // Create a new fat binary object and extract the fat binary for all devices.
  FatBinaryInfo* fatBinaryInfo = new FatBinaryInfo(nullptr, data);
  hipError_t err = fatBinaryInfo->ExtractFatBinaryUsingCOMGR(g_devices);
  programs = fatBinaryInfo;
  return err;
}

FatBinaryInfo** StatCO::AddFatBinary(const void* data, bool& success) {
  std::scoped_lock lock(sclock_);
  module_to_hostModule_.insert(std::make_pair(&modules_[data], data));

  if (!owner_.IsInitialized()) {
    success = true;
    return &modules_[data];
  }

  hipError_t err = DigestFatBinary(data, modules_[data]);

  success = (err == hipSuccess);
  return &modules_[data];
}

FatBinaryInfo** StatCO::AddKpackBinary(const void* hipk_metadata, const void* wrapper_addr,
                                       bool& success) {
  std::scoped_lock lock(sclock_);

  // Use wrapper_addr as the key (same as data pointer for normal path)
  // This allows DigestFatBinary to access the wrapper and detect HIPK magic
  module_to_hostModule_.insert(std::make_pair(&modules_[wrapper_addr], wrapper_addr));

  if (!owner_.IsInitialized()) {
    // Deferred loading: modules_[wrapper_addr] is nullptr, DigestFatBinary will handle it later
    success = true;
    return &modules_[wrapper_addr];
  }

  // Immediate loading: call DigestFatBinary which handles kpack detection
  hipError_t err = DigestFatBinary(wrapper_addr, modules_[wrapper_addr]);
  success = (err == hipSuccess);
  return &modules_[wrapper_addr];
}

hipError_t StatCO::RemoveFatBinary(FatBinaryInfo** module) {
  std::scoped_lock lock(sclock_);

  auto hostVarsIter = module_to_hostVars_.find(module);
  if (hostVarsIter != module_to_hostVars_.end()) {
    for (auto& hostVar : hostVarsIter->second) {
      auto varIter = vars_.find(hostVar);
      if (varIter == vars_.end()) {
        LogPrintfError("RemoveFatBinary: Unable to find module 0x%x hostVar 0x%x", module, hostVar);
      } else {
        delete varIter->second;
        vars_.erase(varIter);
      }
    }
    module_to_hostVars_.erase(hostVarsIter);
  }

  auto managedVarsIter = managedVars_.find(module);
  if (managedVarsIter != managedVars_.end()) {
    for (auto& managedVar : managedVarsIter->second) {
      [[maybe_unused]] hipError_t err = hipSuccess;
      if (managedVar->IsManagedVarMapped()) {
        err = ihipFree(*(static_cast<void**>(managedVar->GetManagedVarPtr())));
      } else {
        void** pointer = static_cast<void**>(managedVar->GetManagedVarPtr());
        amd::Os::releaseMemory(*pointer, managedVar->GetSize());
      }
      assert(err == hipSuccess);
      delete managedVar;
    }
    managedVars_.erase(managedVarsIter);
  }

  auto hostFuncsIter = module_to_hostFunctions_.find(module);
  if (hostFuncsIter != module_to_hostFunctions_.end()) {
    for (auto& hostFunc : hostFuncsIter->second) {
      auto funcIter = functions_.find(hostFunc);
      if (funcIter == functions_.end()) {
        LogPrintfError("RemoveFatBinary: Unable to find module 0x%x hostFunc 0x%x", module,
                       hostFunc);
      } else {
        delete funcIter->second;
        functions_.erase(funcIter);
      }
    }
    module_to_hostFunctions_.erase(hostFuncsIter);
  }

  auto hostModuleIter = module_to_hostModule_.find(module);
  if (hostModuleIter != module_to_hostModule_.end()) {
    auto hostModule = hostModuleIter->second;
    auto moduleIter = modules_.find(hostModule);
    if (moduleIter != modules_.end()) {
      delete moduleIter->second;
      modules_.erase(moduleIter);
    } else {
      LogPrintfError("RemoveFatBinary: Unable to find module 0x%x via hostModule 0x%x", module,
                     hostModule);
    }
    module_to_hostModule_.erase(hostModuleIter);
  }

  return hipSuccess;
}

// =================================================================================================
void StatCO::RemoveAllFatBinaries() {
  std::scoped_lock lock(sclock_);

  // Clear mapping tables that associate modules with host-side constructs
  module_to_hostModule_.clear();
  module_to_hostFunctions_.clear();
  module_to_hostVars_.clear();

  // Delete all registered variables and clear the container
  for (auto const& [_, var] : vars_) {
    delete var;
  }
  vars_.clear();

  // Clean up managed variables - these require special handling for memory on each device
  for (auto& [_, managed_vars] : managedVars_) {
    for (auto& managed_var : managed_vars) {
      // Free device-specific allocations across all devices
      for (auto dev : g_devices) {
        amd::Memory* mem = nullptr;
        if (managed_var->GetDeviceVarPtr(&mem, dev->deviceId()) == hipSuccess && mem) {
          // Free device memory (also deletes the device ptr)
          [[maybe_unused]] hipError_t err = ihipFree(memDevPtr(mem));
          assert(err == hipSuccess);
        }
      }

      // Free the managed memory allocation itself
      void** managed_ptr = static_cast<void**>(managed_var->GetManagedVarPtr());
      if (managed_var->IsManagedVarMapped()) {
        [[maybe_unused]] hipError_t err = ihipFree(*managed_ptr);
        assert(err == hipSuccess);
      } else {
        amd::Os::releaseMemory(*managed_ptr, managed_var->GetSize());
      }
      delete managed_var;
    }
  }
  managedVars_.clear();

  // Delete all registered functions and clear the container
  for (auto const& [_, func] : functions_) {
    delete func;
  }
  functions_.clear();

  // Delete all fat binary info objects and clear the modules container
  for (auto const& [_, fb_info] : modules_) {
    delete fb_info;
  }
  modules_.clear();
}

hipError_t StatCO::RegisterFunction(const void* hostFunction, Function* func) {
  std::scoped_lock lock(sclock_);

  if (functions_.find(hostFunction) != functions_.end()) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_API,
             "hostFunctionPtr: 0x%x already exists", hostFunction);
    delete func;
  } else {
    functions_.insert(std::make_pair(hostFunction, func));
    module_to_hostFunctions_[func->ModuleInfo()].push_back(hostFunction);
  }

  return hipSuccess;
}

const char* StatCO::GetFuncName(const void* hostFunction) {
  std::scoped_lock lock(sclock_);

  const auto it = functions_.find(hostFunction);
  if (it == functions_.end()) {
    return nullptr;
  }
  return it->second->GetName().c_str();
}

hipError_t StatCO::GetFunc(hipFunction_t* hfunc, const void* hostFunction, int deviceId) {
  const auto it = functions_.find(hostFunction);
  if (it == functions_.end()) {
    return hipErrorInvalidSymbol;
  }

  // Lazy load
  FatBinaryInfo** module = it->second->ModuleInfo();
  if (module == nullptr) {
    return hipErrorInvalidDeviceFunction;
  }

  // Only take sclock_ when the module has not been loaded yet. Once loaded the
  // fast path avoids the lock entirely.
  if (*(module) == nullptr) {
    std::scoped_lock lock(sclock_);
    if (*(module) == nullptr) {
     IHIP_RETURN_ONFAIL(DigestFatBinary(module_to_hostModule_[module], *module));
    }
  }

  return it->second->GetStatFunc(hfunc, deviceId);
}

hipError_t StatCO::GetFuncAttr(hipFuncAttributes* func_attr, const void* hostFunction,
                               int deviceId) {
  std::scoped_lock lock(sclock_);

  const auto it = functions_.find(hostFunction);
  if (it == functions_.end()) {
    return hipErrorInvalidSymbol;
  }

  // Lazy load
  FatBinaryInfo** module = it->second->ModuleInfo();
  if (*(module) == nullptr) {
    IHIP_RETURN_ONFAIL(DigestFatBinary(module_to_hostModule_[module], *module));
  }

  return it->second->GetStatFuncAttr(func_attr, deviceId);
}

hipError_t StatCO::RegisterGlobalVar(const void* hostVar, Var* var) {
  std::scoped_lock lock(sclock_);

  auto var_it = vars_.find(hostVar);
  if ((var_it != vars_.end()) && (var_it->second->GetName() != var->GetName())) {
    return hipErrorInvalidSymbol;
  }

  vars_.insert(std::make_pair(hostVar, var));
  module_to_hostVars_[var->ModuleInfo()].push_back(hostVar);
  return hipSuccess;
}

hipError_t StatCO::GetGlobalVar(const void* hostVar, int deviceId, hipDeviceptr_t* dev_ptr,
                                size_t* size_ptr) {
  std::scoped_lock lock(sclock_);

  const auto it = vars_.find(hostVar);
  if (it == vars_.end()) {
    // Managed variables are not in vars_; a host reference to one is its managed storage.
    for (const auto& [_, managed_vars] : managedVars_) {
      for (Var* var : managed_vars) {
        if (*static_cast<void**>(var->GetManagedVarPtr()) == hostVar) {
          IHIP_RETURN_ONFAIL(var->EnsureManagedVarIsMapped());
          *dev_ptr = *static_cast<void**>(var->GetManagedVarPtr());
          *size_ptr = var->GetSize();
          return hipSuccess;
        }
      }
    }
    return hipErrorInvalidSymbol;
  }

  // Lazy load
  FatBinaryInfo** module = it->second->ModuleInfo();
  if (*(module) == nullptr) {
    IHIP_RETURN_ONFAIL(DigestFatBinary(module_to_hostModule_[module], *module));
  }

  amd::Memory* mem = nullptr;
  IHIP_RETURN_ONFAIL(it->second->GetStatDeviceVar(&mem, deviceId));

  if (mem == nullptr) {
    // Handle size-0 globals: return null device pointer and size 0.
    *dev_ptr = 0;
    *size_ptr = 0;
    return hipSuccess;
  }
  *dev_ptr = memDevPtr(mem);
  *size_ptr = mem->getSize();
  return hipSuccess;
}

hipError_t StatCO::EnsureAllManagedVarsAreMapped() {
  std::scoped_lock lock(sclock_);
  for (const auto& it : managedVars_) {
    for (const auto& var : it.second) {
      IHIP_RETURN_ONFAIL(var->EnsureManagedVarIsMapped());
    }
  }
  return hipSuccess;
}

hipError_t StatCO::RegisterManagedVar(Var* var) {
  std::scoped_lock lock(sclock_);

  // If this condition is true, it means that this managed variable is being loaded
  // after runtime has been initialized (e.g. through dlopen).
  if (!managedDevPtrWrittenUpTo_.empty()) {
    IHIP_RETURN_ONFAIL(var->EnsureManagedVarIsMapped());
  }

  // No device has been written up to this number yet, so the next launch on each device
  // writes this variable's pointer and skips the ones it already wrote.
  const uint64_t registration = managedVarRegCount_.load(std::memory_order_relaxed) + 1;
  var->SetManagedRegNum(registration);
  managedVarRegCount_.store(registration, std::memory_order_release);

  managedVars_[var->ModuleInfo()].push_back(var);
  return hipSuccess;
}

// ================================================================================================
void StatCO::ResizeForDevices(size_t device_count) {
  std::scoped_lock lock(sclock_);

  managedDevPtrWrittenUpTo_ = std::vector<std::atomic<uint64_t>>(device_count);
  for (auto& written : managedDevPtrWrittenUpTo_) {
    written.store(0, std::memory_order_relaxed);
  }

  for (const auto& it : vars_) {
    it.second->ResizeDVar(device_count);
  }
  for (const auto& it : managedVars_) {
    for (const auto& var : it.second) {
      var->ResizeDVar(device_count);
    }
  }
  for (const auto& it : functions_) {
    it.second->ResizeDFunc(device_count);
  }
}

hipError_t StatCO::InitManagedVarDevicePtr(int deviceId) {
  // Fast lock free path
  if (deviceId >= 0 && static_cast<size_t>(deviceId) < managedDevPtrWrittenUpTo_.size() &&
      managedDevPtrWrittenUpTo_[deviceId].load(std::memory_order_acquire) >=
          managedVarRegCount_.load(std::memory_order_acquire)) {
    return hipSuccess;
  }

  std::scoped_lock lock(sclock_);
  // Re-check under the lock in case another thread initialized this device while we waited.
  const uint64_t registrations = managedVarRegCount_.load(std::memory_order_relaxed);
  const uint64_t written = managedDevPtrWrittenUpTo_[deviceId].load(std::memory_order_relaxed);
  if (written >= registrations) {
    return hipSuccess;
  }

  for (auto& vecIter : managedVars_) {
    for (auto& var : vecIter.second) {
      // Variables registered at or before this point already have their pointer on this
      // device, so a dlopen that adds one does not rewrite the rest.
      if (var->GetManagedRegNum() <= written) {
        continue;
      }

      // Lazy load
      FatBinaryInfo** module = var->ModuleInfo();
      if (*(module) == nullptr) {
        IHIP_RETURN_ONFAIL(DigestFatBinary(module_to_hostModule_[module], *module));
      }

      amd::Memory* pointer_symbol = nullptr;
      IHIP_RETURN_ONFAIL(var->GetStatDeviceVar(&pointer_symbol, deviceId));
      if (pointer_symbol == nullptr) {
        LogPrintfError("Managed var %s has no device symbol on device %d", var->GetName().c_str(),
                       deviceId);
        return hipErrorInvalidSymbol;
      }

      void* managed_allocation = *static_cast<void**>(var->GetManagedVarPtr());
      IHIP_RETURN_ONFAIL(
          writeManagedVarPointer(*pointer_symbol, managed_allocation, var->GetName(), deviceId));
    }
  }

  managedDevPtrWrittenUpTo_[deviceId].store(registrations, std::memory_order_release);
  return hipSuccess;
}

// ================================================================================================
void StatCO::ForEachFatBinaryBlob(void (*cb)(const void*)) const {
  std::scoped_lock lock(sclock_);
  for (const auto& [data, _] : modules_) {
    cb(data);
  }
}

// ================================================================================================
void StatCO::ForEachGlobalVar(void (*cb)(const void*, const char*, size_t,
                                         const void*)) {
  std::scoped_lock lock(sclock_);
  // Resolved here rather than by the caller: this sweep runs from HRR's
  // capture init, which is inside hip::init(), and re-entering the runtime
  // through hipGetSymbolAddress from there deadlocks on the init once-flag.
  // No device is current that early, and GetGlobalVar asserts rather than
  // erroring on a negative device id, so the address is reported as
  // unresolved instead.
  // No device is current this early in init, and GetGlobalVar asserts rather
  // than erroring on a negative id, so fall back to device 0 — which is the
  // device a recording resolves its globals on anyway.
  int device_id = ihipGetDevice();
  if (device_id < 0) device_id = 0;
  const bool resolvable = static_cast<size_t>(device_id) < g_devices.size();
  for (const auto& [host_var, var] : vars_) {
    if (var == nullptr) continue;
    hipDeviceptr_t dev_ptr = nullptr;
    size_t sym_size = 0;
    if (resolvable &&
        GetGlobalVar(host_var, device_id, &dev_ptr, &sym_size) != hipSuccess)
      dev_ptr = nullptr;
    cb(host_var, var->GetName().c_str(), var->GetSize(), dev_ptr);
  }
}
}  // namespace hip
