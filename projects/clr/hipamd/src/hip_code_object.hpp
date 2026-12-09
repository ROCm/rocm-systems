/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef HIP_CODE_OBJECT_HPP
#define HIP_CODE_OBJECT_HPP

#include "hip_global.hpp"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "hip/hip_runtime.h"
#include "hip/hip_runtime_api.h"
#include "hip_internal.hpp"
#include "device/device.hpp"
#include "platform/program.hpp"

namespace hip {
namespace symbols {
// In uncompressed mode
constexpr char kOffloadBundleUncompressedMagicStr[] = "__CLANG_OFFLOAD_BUNDLE__";
static constexpr size_t kOffloadBundleUncompressedMagicStrSize =
    sizeof(kOffloadBundleUncompressedMagicStr);

// In compressed mode
constexpr char kOffloadBundleCompressedMagicStr[] = "CCOB";
static constexpr size_t kOffloadBundleCompressedMagicStrSize =
    sizeof(kOffloadBundleCompressedMagicStr);

constexpr char kOffloadKindHip[] = "hip";
constexpr char kOffloadKindHipv4[] = "hipv4";
constexpr char kOffloadKindHcc[] = "hcc";
constexpr char kAmdgcnTargetTriple[] = "amdgcn-amd-amdhsa-";
constexpr char kHipFatBinName[] = "hipfatbin";
constexpr char kHipFatBinName_[] = "hipfatbin-";
constexpr char kOffloadKindHipv4_[] = "hipv4-";  // bundled code objects need the prefix
constexpr char kOffloadHipV4FatBinName_[] = "hipfatbin-hipv4-";

// Fat binary wrapper magic values
constexpr uint32_t kHipfMagic = 0x48495046;  // "HIPF" little-endian (normal fat binary)
constexpr uint32_t kHipkMagic = 0x4B504948;  // "HIPK" little-endian (kpack'd binary)

// Clang Offload bundler description & Header in uncompressed mode.
struct ClangOffloadBundleInfo {
  uint64_t offset;
  uint64_t size;
  uint64_t bundleEntryIdSize;
  const char bundleEntryId[1];
};

struct ClangOffloadBundleUncompressedHeader {
  const char magic[kOffloadBundleUncompressedMagicStrSize - 1];
  uint64_t numOfCodeObjects;
  ClangOffloadBundleInfo desc[1];
};

// Clang Offload bundler description & Header in compressed mode.
struct ClangOffloadBundleCompressedHeader {
  const char magic[kOffloadBundleCompressedMagicStrSize - 1];
  uint16_t versionNumber;
  uint16_t compressionMethod;
  uint32_t totalSize;
  uint32_t uncompressedBinarySize;
  uint64_t Hash;
  const char compressedBinarydesc[1];
};
}  // namespace symbols

// Forward Declaration for friend usage
class PlatformState;

// Code Object base class
class CodeObject {
 public:
  virtual ~CodeObject() {}

 protected:
  CodeObject() {}

 private:
  friend const std::vector<hipModule_t>& modules();
};

// Dynamic Code Object
class DynCO : public CodeObject {
  // Guards Dynamic Code object
  std::recursive_mutex dclock_;

 public:
  DynCO() = default;
  virtual ~DynCO();

  // Load a device module on first use. The first module creates shared symbol and managed state.
  hipError_t loadCodeObject(int device, const char* fname, const void* image = nullptr,
                            std::vector<char>* image_storage = nullptr);
  // Return the handle of a module already loaded on the requested device.
  hipModule_t getModule(int device);

  // Return the named function from the module loaded for device, creating its handle if needed.
  hipError_t GetFunctionByName(hipFunction_t* function, const std::string& name, int device);
  // Create an amd::Kernel for name using a symbol from an already-loaded module.
  amd::Kernel* CreateKernelFromLoadedModule(const std::string& name);
  hipError_t getFuncCount(unsigned int* count, int device);
  hipError_t enumerateFunctions(hipFunction_t* functions, unsigned int numFunctions, int device);
  hipError_t GetDeviceVar(amd::Memory** mem, const std::string& var_name, int device);
  hip::Var* getVar(const std::string& var_name);

  hipError_t getManagedVarPointer(std::string name, void** pointer, size_t* size_ptr) const {
    auto it = vars_.find(name);
    if (it != vars_.end() && it->second->GetVarKind() == Var::DVK_Managed) {
      if (pointer != nullptr) {
        *pointer = it->second->GetManagedVarPtr();
      }
      if (size_ptr != nullptr) {
        *size_ptr = it->second->GetSize();
      }
    }
    return hipSuccess;
  }

  // Return a global's address and size. Managed allocations are shared across devices.
  // Other globals come from the requested device's module. Return hipErrorNotFound if missing.
  hipError_t GetGlobal(const std::string& name, int device, void** dptr, size_t* bytes);

  // Strict managed-only lookup used by hipLibraryGetManaged.
  // hipErrorNotFound if name is missing or not DVK_Managed.
  hipError_t GetManaged(const std::string& name, void** dptr, size_t* bytes);

  // Return the union of function names in the loaded device modules.
  std::vector<std::string> getFunctionNames();

 private:
  struct DeviceModule {
    std::unique_ptr<FatBinaryInfo> fat_binary;
    // Function names exposed by this module; internal runtime symbols are omitted.
    std::unordered_set<std::string> function_names;
    // Object symbols in this module, including managed initializer symbols.
    std::unordered_set<std::string> variable_names;
  };

  // Owns each device module and its symbol inventories.
  std::map<int, DeviceModule> device_modules_;
  // Lazily created functions; each one caches its concrete kernel by device.
  std::unordered_map<std::string, std::unique_ptr<Function>> functions_;
  std::unordered_map<std::string, Var*> vars_;

  Function& getOrCreateFunction(const std::string& name);
  void addModuleVariables(const std::unordered_set<std::string>& variable_names);
  // Populate global variables from a code object at module load.
  hipError_t populateDynGlobalVars(int device);
  hipError_t initDynManagedVars(const std::string& managedVar, int device);
  // Fill the module's managed variable pointer slots with the shared allocation addresses.
  hipError_t bindManagedVarsForDevice(int device, hipModule_t module,
                                      const std::unordered_set<std::string>& variable_names);
};

// Static Code Object
class StatCO : public CodeObject {
 public:
  explicit StatCO(const PlatformState& owner);
  virtual ~StatCO();

  // Add/Remove/Digest Fat Binaries passed to us from "__hipRegisterFatBinary"
  FatBinaryInfo** AddFatBinary(const void* data, bool& success);
  FatBinaryInfo** AddKpackBinary(const void* hipk_metadata, const void* wrapper_addr,
                                 bool& success);
  hipError_t RemoveFatBinary(FatBinaryInfo** module);
  hipError_t DigestFatBinary(const void* data, FatBinaryInfo*& programs);
  void RemoveAllFatBinaries();

  // Register vars/funcs given to use from __hipRegister[Var/Func/ManagedVar]
  hipError_t RegisterFunction(const void* hostFunction, Function* func);
  hipError_t RegisterGlobalVar(const void* hostVar, Var* var);
  hipError_t RegisterManagedVar(Var* var);

  // Retrive Vars/Funcs for a given hostSidePtr(const void*), unless stated otherwise.
  const char* GetFuncName(const void* hostFunction);
  hipError_t GetFunc(hipFunction_t* hfunc, const void* hostFunction, int deviceId);
  hipError_t GetFuncAttr(hipFuncAttributes* func_attr, const void* hostFunction, int deviceId);
  hipError_t GetGlobalVar(const void* hostVar, int deviceId, hipDeviceptr_t* dev_ptr,
                          size_t* size_ptr);

  // Managed variable is a defined symbol in code object
  // pointer to the alocated managed memory has to be copied to the address of symbol
  hipError_t InitManagedVarDevicePtr(int deviceId);

  // Resize device-specific data structures for all registered functions and variables
  void ResizeForDevices(size_t device_count);

  // Back every registered managed variable with a tracked allocation, so its host
  // pointer is resolvable through MemObjMap before any HIP API can observe it.
  hipError_t EnsureAllManagedVarsAreMapped();

  // Iterate all registered fat binary data pointers — for HRR capture post-registration sweep.
  void ForEachFatBinaryBlob(void (*cb)(const void*)) const;

  // Iterate all registered __device__ globals as (host shadow address, symbol
  // name, size, device address) — the same post-registration sweep for HRR,
  // which otherwise never sees __hipRegisterVar because it fires at
  // static-init time. The device address is null if it cannot be resolved yet.
  void ForEachGlobalVar(void (*cb)(const void*, const char*, size_t, const void*));

 private:
  mutable std::recursive_mutex sclock_;    //!< Guards Static Code object
  const PlatformState& owner_;             //!< Reference to owning PlatformState
  //! Populated during __hipRegisterFatBinary
  std::unordered_map<const void*, FatBinaryInfo*> modules_;
  //! Populated during __hipRegisterFuncs
  std::unordered_map<const void*, Function*> functions_;
  std::unordered_map<const void*, Var*> vars_;               //!< Populated during __hipRegisterVars
  //! Populated during __hipRegisterManagedVar
  std::unordered_map<FatBinaryInfo**, std::vector<Var*> > managedVars_;
  //! Reverse mapping of modules to speed up removal
  std::unordered_map<FatBinaryInfo**, const void*> module_to_hostModule_;
  //! Reverse mapping of functions
  std::unordered_map<FatBinaryInfo**, std::vector<const void*> > module_to_hostFunctions_;
  //! Reverse mapping of vars
  std::unordered_map<FatBinaryInfo**, std::vector<const void*> > module_to_hostVars_;
  //! Managed variables registered so far; never decremented, since removing a fat binary
  //! only shrinks managedVars_. Each Var keeps the number it was given.
  std::atomic<uint64_t> managedVarRegCount_{0};
  //! Indexed by device id: the registration number this device's managed-variable pointers
  //! have been written up to. Never grown in place, since std::atomic is neither copyable
  //! nor movable.
  std::vector<std::atomic<uint64_t>> managedDevPtrWrittenUpTo_;
};

};  // namespace hip

#endif /* HIP_CODE_OBJECT_HPP */
