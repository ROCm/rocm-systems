/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hip_code_object.hpp"
#include "amd_hsa_elf.hpp"

#include <cstring>
#include <string_view>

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
constexpr std::string_view kManagedInitializerSuffix = ".managed";

bool isManagedInitializer(std::string_view name) {
  const size_t suffix_size = kManagedInitializerSuffix.size();
  return name.size() >= suffix_size &&
         name.substr(name.size() - suffix_size) == kManagedInitializerSuffix;
}

bool isInternalKernel([[maybe_unused]] std::string_view name) {
#if DEVICE_ADDRESS_SANITIZER
  return name == "amdgcn.device.init" || name == "amdgcn.device.fini";
#else
  return false;
#endif
}

hipError_t getModuleFunctionNames(FatBinaryInfo& fat_binary, int device,
                                  std::unordered_set<std::string>& function_names) {
  auto* program = fat_binary.GetProgram(device);
  auto* device_program = program->getDeviceProgram(*g_devices[device]->devices()[0]);
  std::vector<std::string> names;
  if (!device_program->getGlobalFuncFromCodeObj(&names)) {
    LogPrintfError("Could not get global functions from module %p", fat_binary.Module(device));
    return hipErrorSharedObjectSymbolNotFound;
  }

  for (const auto& name : names) {
    // Some reported names have no kernel symbol. ASAN runtime kernels are not public functions.
    if (program->findSymbol(name.c_str()) == nullptr || isInternalKernel(name)) {
      continue;
    }
    function_names.insert(name);
  }
  return hipSuccess;
}

hipError_t getModuleVariableNames(FatBinaryInfo& fat_binary, int device,
                                  std::unordered_set<std::string>& variable_names) {
  auto* program = fat_binary.GetProgram(device);
  auto* device_program = program->getDeviceProgram(*g_devices[device]->devices()[0]);
  std::vector<std::string> names;
  if (!device_program->getGlobalVarFromCodeObj(&names)) {
    LogPrintfError("Could not get global variables from module %p", fat_binary.Module(device));
    return hipErrorSharedObjectSymbolNotFound;
  }
  variable_names.insert(names.begin(), names.end());
  return hipSuccess;
}

hipError_t writeManagedVarPointer(amd::Memory& pointer_symbol, void* managed_allocation,
                                  const std::string& name, int device_id) {
  if (pointer_symbol.getSize() != sizeof(managed_allocation)) {
    LogPrintfError("Managed var %s has an invalid pointer slot on device %d", name.c_str(),
                   device_id);
    return hipErrorInvalidSymbol;
  }
  const amd::Device& device = *g_devices.at(device_id)->devices()[0];
  if (!device.writeDeviceGlobal(pointer_symbol, 0, sizeof(managed_allocation),
                                &managed_allocation)) {
    LogPrintfError("Failed to write the device pointer of managed var %s on device %d",
                   name.c_str(), device_id);
    return hipErrorRuntimeMemory;
  }
  return hipSuccess;
}
}  // namespace

hipError_t DynCO::loadCodeObject(int device, const char* fname, const void* image,
                                 std::vector<char>* image_storage) {
  std::scoped_lock lock(dclock_);
  if (device_modules_.find(device) != device_modules_.end()) {
    return hipSuccess;
  }

  const bool first_module = device_modules_.empty();
  auto fat_binary = std::make_unique<FatBinaryInfo>(fname, image);
  std::vector<hip::Device*> devices = {g_devices[device]};
  IHIP_RETURN_ONFAIL(fat_binary->ExtractFatBinaryUsingCOMGR(devices, image_storage));

  device::Program* device_program = nullptr;
  if (amd::Program* program = fat_binary->GetProgram(device); program != nullptr) {
    device_program = program->getDeviceProgram(*g_devices[device]->devices()[0]);
  }
  if (device_program != nullptr) {
    device_program->enableCodeObjSymbolCache();
  }
  MAKE_SCOPE_GUARD(symbol_cache_guard, [device_program]() {
    if (device_program != nullptr) device_program->releaseCodeObjSymbolCache();
  });

  IHIP_RETURN_ONFAIL(fat_binary->BuildProgram(device));
  std::unordered_set<std::string> function_names;
  IHIP_RETURN_ONFAIL(getModuleFunctionNames(*fat_binary, device, function_names));
  std::unordered_set<std::string> variable_names;
  IHIP_RETURN_ONFAIL(getModuleVariableNames(*fat_binary, device, variable_names));

  if (first_module) {
    device_modules_.emplace(device, DeviceModule{std::move(fat_binary), std::move(function_names),
                                                 std::move(variable_names)});
    IHIP_RETURN_ONFAIL(populateDynGlobalVars(device));
    return hipSuccess;
  }

  const hipModule_t module = fat_binary->Module(device);
  const hipError_t status = bindManagedVarsForDevice(device, module, variable_names);
  if (status != hipSuccess) {
    return status;
  }
  auto [module_it, inserted] = device_modules_.emplace(
      device,
      DeviceModule{std::move(fat_binary), std::move(function_names), std::move(variable_names)});
  assert(inserted && "Module is already loaded for this device");
  addModuleVariables(module_it->second.variable_names);
  return hipSuccess;
}

hipError_t DynCO::bindManagedVarsForDevice(int device, hipModule_t module,
                                           const std::unordered_set<std::string>& variable_names) {
  // GetDeviceVar caches pointers owned by this module. Clear them if binding fails because the
  // module will be discarded.
  const auto releaseDeviceVars = [&] {
    for (const auto& [_, var] : vars_) {
      var->releaseDeviceVar(device);
    }
  };

  for (const auto& symbol : variable_names) {
    if (!isManagedInitializer(symbol)) {
      continue;
    }
    const std::string name = symbol.substr(0, symbol.size() - kManagedInitializerSuffix.size());
    const auto var = vars_.find(name);
    const auto initializer_var = vars_.find(symbol);
    if (var == vars_.end() || var->second->GetVarKind() != Var::DVK_Managed ||
        initializer_var == vars_.end()) {
      LogPrintfError("Managed var %s does not match the first module on device %d", name.c_str(),
                     device);
      releaseDeviceVars();
      return hipErrorInvalidSymbol;
    }
    amd::Memory* initializer = nullptr;
    hipError_t status = initializer_var->second->GetDeviceVar(&initializer, device, module);
    if (status != hipSuccess) {
      releaseDeviceVars();
      return status;
    }
    if (initializer == nullptr || initializer->getSize() != var->second->GetSize()) {
      LogPrintfError("Managed var %s has a different size on device %d", name.c_str(), device);
      releaseDeviceVars();
      return hipErrorInvalidSymbol;
    }
    amd::Memory* pointer_symbol = nullptr;
    status = var->second->GetDeviceVar(&pointer_symbol, device, module);
    if (status != hipSuccess) {
      releaseDeviceVars();
      return status;
    }
    if (pointer_symbol == nullptr) {
      LogPrintfError("Managed var %s has no device symbol on device %d", name.c_str(), device);
      releaseDeviceVars();
      return hipErrorInvalidSymbol;
    }

    status = writeManagedVarPointer(*pointer_symbol, var->second->GetManagedVarPtr(), name, device);
    if (status != hipSuccess) {
      releaseDeviceVars();
      return status;
    }
  }
  return hipSuccess;
}

hipModule_t DynCO::getModule(int device) {
  std::scoped_lock lock(dclock_);
  auto it = device_modules_.find(device);
  assert(it != device_modules_.end() && "Module is not loaded for this device");
  return it->second.fat_binary->Module(device);
}

// Dynamic Code Object
DynCO::~DynCO() {
  std::scoped_lock lock(dclock_);

  for (auto& elem : vars_) {
    if (elem.second->GetVarKind() == Var::DVK_Managed) {
      [[maybe_unused]] hipError_t err = ihipFree(elem.second->GetManagedVarPtr());
      assert(err == hipSuccess && "Failed to free managed variable pointer");
    }

    delete elem.second;
  }
  vars_.clear();

  functions_.clear();

  device_modules_.clear();
}

void DynCO::addModuleVariables(const std::unordered_set<std::string>& variable_names) {
  std::scoped_lock lock(dclock_);
  for (const auto& name : variable_names) {
    if (vars_.find(name) != vars_.end()) {
      continue;
    }
    vars_.emplace(name, new Var(name, Var::DVK_Variable, 0, nullptr));
  }
}

hipError_t DynCO::GetDeviceVar(amd::Memory** mem, const std::string& var_name, int device) {
  std::scoped_lock lock(dclock_);

  const auto module = device_modules_.find(device);
  assert(module != device_modules_.end() && "Module is not loaded for this device");
  if (module->second.variable_names.find(var_name) == module->second.variable_names.end()) {
    return hipErrorNotFound;
  }

  const auto var = vars_.find(var_name);
  assert(var != vars_.end() && "Module variable is missing from the shared cache");
  return var->second->GetDeviceVar(mem, device, module->second.fat_binary->Module(device));
}

hip::Var* DynCO::getVar(const std::string& var_name) {
  std::scoped_lock lock(dclock_);
  auto it = vars_.find(var_name);
  return (it != vars_.end()) ? it->second : nullptr;
}

hipError_t DynCO::GetGlobal(const std::string& name, int device, void** dptr, size_t* bytes) {
  std::scoped_lock lock(dclock_);
  if (dptr != nullptr) {
    *dptr = nullptr;
  }
  if (bytes != nullptr) {
    *bytes = 0;
  }
  IHIP_RETURN_ONFAIL(getManagedVarPointer(name, dptr, bytes));
  if ((dptr != nullptr && *dptr == nullptr) || (bytes != nullptr && *bytes == 0)) {
    amd::Memory* mem = nullptr;
    IHIP_RETURN_ONFAIL(GetDeviceVar(&mem, name, device));
    if (mem == nullptr) {
      return hipSuccess;
    }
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
  std::unordered_set<std::string> names;
  for (const auto& [_, module] : device_modules_) {
    names.insert(module.function_names.begin(), module.function_names.end());
  }
  return std::vector<std::string>(names.begin(), names.end());
}

Function& DynCO::getOrCreateFunction(const std::string& name) {
  if (auto it = functions_.find(name); it != functions_.end()) {
    return *it->second;
  }
  return *functions_.emplace(name, std::make_unique<Function>(name)).first->second;
}

hipError_t DynCO::GetFunctionByName(hipFunction_t* function, const std::string& name, int device) {
  std::scoped_lock lock(dclock_);

  if (function == nullptr) {
    return hipErrorInvalidValue;
  }

  const auto module = device_modules_.find(device);
  assert(module != device_modules_.end() && "Module is not loaded for this device");
  if (module->second.function_names.find(name) == module->second.function_names.end()) {
    return hipErrorNotFound;
  }
  Function& dyn_function = getOrCreateFunction(name);
  return dyn_function.GetDynFunc(function, module->second.fat_binary->Module(device), device);
}

amd::Kernel* DynCO::CreateKernelFromLoadedModule(const std::string& name) {
  std::scoped_lock lock(dclock_);
  assert(!device_modules_.empty() && "No module is loaded");
  for (const auto& [device, module] : device_modules_) {
    if (module.function_names.find(name) != module.function_names.end()) {
      auto* program = module.fat_binary->GetProgram(device);
      const auto* symbol = program->findSymbol(name.c_str());
      assert(symbol != nullptr && "Cached function has no kernel symbol");
      return new amd::Kernel(*program, *symbol, name);
    }
  }
  return nullptr;
}

hipError_t DynCO::getFuncCount(unsigned int* count, int device) {
  std::scoped_lock lock(dclock_);
  if (count == nullptr) {
    return hipErrorInvalidValue;
  }
  const auto module = device_modules_.find(device);
  assert(module != device_modules_.end() && "Module is not loaded for this device");
  *count = module->second.function_names.size();
  return hipSuccess;
}

hipError_t DynCO::enumerateFunctions(hipFunction_t* functions, unsigned int numFunctions,
                                     int device) {
  std::scoped_lock lock(dclock_);

  assert(functions != nullptr);
  const auto module = device_modules_.find(device);
  assert(module != device_modules_.end() && "Module is not loaded for this device");
  const hipModule_t module_handle = module->second.fat_binary->Module(device);

  unsigned int count = 0;
  for (const auto& name : module->second.function_names) {
    if (count >= numFunctions) {
      break;
    }
    auto& function = getOrCreateFunction(name);
    IHIP_RETURN_ONFAIL(function.GetDynFunc(&functions[count], module_handle, device));
    ++count;
  }
  return hipSuccess;
}

hipError_t DynCO::initDynManagedVars(const std::string& managedVar, int device) {
  std::scoped_lock lock(dclock_);
  amd::Memory* initializer = nullptr;
  void* managed_allocation = nullptr;
  hipError_t status = hipSuccess;
  // The ".managed" symbol holds the variable's initial bytes and full size.
  status = GetDeviceVar(&initializer, managedVar + ".managed", device);
  if (status != hipSuccess || initializer == nullptr) {
    ClPrint(amd::LOG_ERROR, amd::LOG_API, "Status %d, failed to get .managed device variable:%s",
            status, managedVar.c_str());
    return status != hipSuccess ? status : hipErrorInvalidSymbol;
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
  status = GetDeviceVar(&pointer_symbol, managedVar, device);
  if (status != hipSuccess || pointer_symbol == nullptr) {
    ClPrint(amd::LOG_ERROR, amd::LOG_API, "Status %d, failed to get managed device variable:%s",
            status, managedVar.c_str());
    return status != hipSuccess ? status : hipErrorInvalidSymbol;
  }
  return writeManagedVarPointer(*pointer_symbol, managed_allocation, managedVar, device);
}

hipError_t DynCO::populateDynGlobalVars(int device) {
  std::scoped_lock lock(dclock_);
  const auto module = device_modules_.find(device);
  assert(module != device_modules_.end() && "Module is not loaded for this device");
  const auto& variable_names = module->second.variable_names;
  addModuleVariables(variable_names);

  for (const auto& elem : variable_names) {
    if (isManagedInitializer(elem)) {
      const auto name = elem.substr(0, elem.size() - kManagedInitializerSuffix.size());
      if (vars_.find(name) == vars_.end()) {
        return hipErrorInvalidSymbol;
      }
      IHIP_RETURN_ONFAIL(initDynManagedVars(name, device));
    }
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
