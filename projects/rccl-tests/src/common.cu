
/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2026 Advanced Micro Devices, Inc. All rights reserved.
 * Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "cuda_runtime.h"
#include "rccl_float8.h"
#include <hip/hip_bfloat16.h>
#include "common.h"
#include <algorithm>
#include <cstdio>
#include <type_traits>
#include <limits>
#include <string.h>
#include <ctype.h>
#include <mutex>
#include <condition_variable>
#include <cstdint>
#include <thread>
#include <vector>
#include "cuda.h"
#include <utility>
#include <dlfcn.h>
#include <unistd.h>
//#define DEBUG_PRINT

#include "verifiable.h"
#include "util.h"
#include "gin_sdma_devtime_host.h"
#include "timing_diag.h"

#if defined(NCCL_OS_LINUX)
extern char **environ;
#endif

#if defined(NCCL_OS_LINUX)
#pragma weak ncclCommWindowRegister
#pragma weak ncclCommWindowDeregister
#pragma weak ncclDevCommCreate
#pragma weak ncclDevCommDestroy
#pragma weak ncclCommQueryProperties
#endif

#define DIVUP(x, y) \
    (((x)+(y)-1)/(y))

// ROCM-2696: ncclMemAlloc relies on hipMemRetainAllocationHandle, which had a bug
// in older HIP versions that could cause use-after-free or segfaults due to premature allocation release.
// The ROCm 7.0.2.x backport (HIP_VERSION in [70051831, 70060000)) carries the same hipMemRetainAllocationHandle
// fix, so the guard covers that range as well.
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0) && \
    (HIP_VERSION >= 71260540 || (HIP_VERSION >= 70051831 && HIP_VERSION < 70060000))
#define USE_NCCL_MEM_ALLOC 1
#else
#define USE_NCCL_MEM_ALLOC 0
#endif

int test_ncclVersion = 0; // init'd with ncclGetVersion()
int32_t gpu_block3;
size_t cache_bytes = 192 * 1024 * 1024; // Use 192MB

rcclTestsGetAlgoInfo_t rcclTestsGetAlgoInfo = NULL;
rcclTestsGetProtocolName_t rcclTestsGetProtocolName = NULL;
rcclTestsGetAlgoName_t rcclTestsGetAlgoName= NULL;
rcclTestsGetSymkInfo_t rcclTestsGetSymkInfo = NULL;
rcclTestsGetCollImplInfo_t rcclTestsGetCollImplInfo = NULL;

static void loadRcclSyms() {
  // Resolve optional RCCL symbols from the already-loaded librccl.so.1 (via DT_NEEDED).
  // Avoid dlopen("librccl.so") which can double-load in build trees with non-symlinked libs.
  rcclTestsGetAlgoInfo      = (rcclTestsGetAlgoInfo_t)     dlsym(RTLD_DEFAULT, "rcclGetAlgoInfo");
  rcclTestsGetAlgoName      = (rcclTestsGetAlgoName_t)     dlsym(RTLD_DEFAULT, "rcclGetAlgoName");
  rcclTestsGetProtocolName  = (rcclTestsGetProtocolName_t) dlsym(RTLD_DEFAULT, "rcclGetProtocolName");
  rcclTestsGetSymkInfo      = (rcclTestsGetSymkInfo_t)     dlsym(RTLD_DEFAULT, "rcclSymKGetInfo");
  // Optional (newer librccl). Left NULL on older libs -> reporting falls back.
  rcclTestsGetCollImplInfo  = (rcclTestsGetCollImplInfo_t) dlsym(RTLD_DEFAULT, "rcclGetCollImplInfo");
}

// RCCL_FLOAT8 support
bool rccl_float8_useFnuz = false;
bool IsArchMatch(char const* arch, char const* target) {
  // helper function to reduce clutter in code elsewhere.  Returns true on match.
  return (strncmp(arch, target, strlen(target)) == 0);
}

#if NCCL_MAJOR >= 2
  ncclDataType_t test_types[ncclNumTypes] = {
    ncclInt8, ncclUint8, ncclInt32, ncclUint32, ncclInt64, ncclUint64, ncclHalf, ncclFloat, ncclDouble
  #if HAVE_BF16
    , ncclBfloat16
  #endif
  #if HAVE_FP8
    , ncclFloat8e4m3, ncclFloat8e5m2
  #endif
  };
  const char *test_typenames[ncclNumTypes] = {
    "int8", "uint8", "int32", "uint32", "int64", "uint64", "half", "float", "double"
  #if HAVE_BF16
    , "bfloat16"
  #endif
  #if HAVE_FP8
    , "fp8_e4m3", "fp8_e5m2"
  #endif
  };
  int test_typenum = -1;

  const char *test_opnames[] = {"sum", "prod", "max", "min", "avg", "mulsum"};
  ncclRedOp_t test_ops[] = {ncclSum, ncclProd, ncclMax, ncclMin
  #if NCCL_VERSION_CODE >= NCCL_VERSION(2,10,0)
    , ncclAvg
  #endif
  #if NCCL_VERSION_CODE >= NCCL_VERSION(2,11,0)
    , ncclNumOps // stand in for ncclRedOpCreatePreMulSum() created on-demand
  #endif
  };
  int test_opnum = -1;
#else
  ncclDataType_t test_types[ncclNumTypes] = {ncclChar, ncclInt, ncclHalf, ncclFloat, ncclDouble, ncclInt64, ncclUint64};
  const char *test_typenames[ncclNumTypes] = {"char", "int", "half", "float", "double", "int64", "uint64"};
  int test_typenum = 7;
  const char *test_opnames[] = {"sum", "prod", "max", "min"};
  ncclRedOp_t test_ops[] = {ncclSum, ncclProd, ncclMax, ncclMin};
  int test_opnum = 4;
#endif

const char *test_memorytypes[nccl_NUM_MTYPES] = {"coarse", "fine", "host", "managed"};

// AMD-only helper. Post-2.31 librccl exports the C++-mangled symbol; pre-sync
// builds do not. Weak so latest tests still link against older RCCL.
#if defined(__GNUC__)
extern int ncclCuMemRuntimeSupported() __attribute__((weak));
#endif

// For libnccl's < 2.13
#if defined(NCCL_OS_LINUX)
extern "C" __attribute__((weak)) char const* ncclGetLastError(ncclComm_t comm) {
  return "";
}
#elif defined(NCCL_OS_WINDOWS)
extern "C" char const* ncclGetLastError(ncclComm_t comm);
#endif

int is_main_proc = 0;
thread_local int is_main_thread = 0;
static const char* programName = nullptr;

// Command line parameter defaults
int nThreads = 1;
int nGpus = 1;
size_t minBytes = 32*1024*1024;
size_t maxBytes = 32*1024*1024;
size_t stepBytes = 1*1024*1024;
size_t stepFactor = 1;
int datacheck = 1;
int warmup_iters = 1;
int iters = 20;
int agg_iters = 1;
static int run_cycles = 1;
static int ncclop = ncclSum;
static int nccltype = ncclFloat;
static int ncclroot = 0;
int parallel_init = 0;
int blocking_coll = 0;
int per_iter_timing = 0;
int per_iter_skip = 0;
// 0=host timer (stock), 1=GPU events, 2=GPU events after an untimed all-reduce lead-in, 3=host timer after the lead-in
int timer_mode = 0;
static int streamnull = 0;
static int timeout = 0;
int cudaGraphLaunches = 0;
static int output_algo_proto_channels = 0;
static int memorytype = 0;
static uint32_t cumask[4];
std::string rccl_output_file;
std::string rccl_output_format;
static int report_cputime = 0;
static int report_timestamps = 0;
int deviceImpl = 0;  // non-static: per-collective device-timing hooks read this to pick the matching timed kernel
int deviceTimingMode = 0;
int devtimeLoop = 10;
int devtimeSkip = 10;
int devtimeLoopMid = 0;
int devtimeLoopLarge = 0;
int devtimeSkipMid = -1;
int devtimeSkipLarge = -1;
int devtimeCheck = 0;
int ginResourceSharingMode = 0;  // CLI: 0=thread (default), 1=CTA, 2=device
int unalign = 0;
int memory_report = 0;

int deviceCtaCount = 16; // Default number of CTAs for device implementation

// Report average iteration time: (0=RANK0,1=AVG,2=MIN,3=MAX)
static int average = 1;
static int numDevices = 1;
static int delay_inout_place = 0;
static int enable_out_of_place = 1;
static int enable_in_place = 1;
static int enable_cache_flush = 0;
static int enable_rotating_tensor = 0;
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
#define LOCAL_REGISTER 1
#define SYMMETRIC_REGISTER 2
static int local_register = 0;
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,27,0)
static int ctaPolicy = -1;
#endif
#endif

enum { kLayoutDefault = 0, kLayoutMultiseg = 1, kLayoutElastic = 2 };
static int bufferLayout = kLayoutDefault;
static int vmmSegments = -1;
static int hostSegments = -1;
static int vmmSegmentsSet = 0;
static int hostSegmentsSet = 0;
static size_t layoutMappedBytes = 0;
static size_t layoutSegBytes = 0;
static int layoutGpuSegs = 0;
static int layoutHostSegs = 0;
static int minCudaArch = 1<<30;

// Test bias
static int test_bias = 0;

// RCCL-tests Reporter class implementation
Reporter::Reporter(std::string fileName, std::string outputFormat) : _outputFormat(outputFormat) {
  if (!fileName.empty()) {
    if (isMainThread()) {
      _out = std::ofstream(fileName, std::ios_base::out);
      _outputValid = true;
    }
  }
}

void Reporter::setParameters(const size_t numCycle, const char* name, const char* typeName, const char* opName) {
  if (!isMainThread() || !_outputValid)
    return;

  _numCycle = numCycle;
  _collectiveName = name;
  _typeName = typeName;
  _opName = opName;
}

void Reporter::addResult(int gpusPerRank, int ranksPerNode, int totalRanks, size_t numBytes, int inPlace, double timeUsec, double algBw, double busBw, int64_t wrongElts) {
  if (!isMainThread() || !_outputValid)
    return;

  std::vector<std::pair<std::string, std::string>> outputValuesKeys;
  std::string wrongEltsStr = (wrongElts == -1) ? "N/A" : std::to_string(wrongElts);
  int nodes = totalRanks / ranksPerNode;

  outputValuesKeys.push_back(makeValueKeyPair(_numCycle, "numCycle"));
  outputValuesKeys.push_back(makeValueKeyPair(_collectiveName, "name"));
#ifdef MPI_SUPPORT
  outputValuesKeys.push_back(makeValueKeyPair(nodes, "nodes"));
  outputValuesKeys.push_back(makeValueKeyPair(totalRanks, "ranks"));
  outputValuesKeys.push_back(makeValueKeyPair(ranksPerNode, "ranksPerNode"));
  outputValuesKeys.push_back(makeValueKeyPair(gpusPerRank, "gpusPerRank"));
#else
  outputValuesKeys.push_back(makeValueKeyPair(gpusPerRank, "gpus"));
#endif
  outputValuesKeys.push_back(makeValueKeyPair(numBytes, "size"));
  outputValuesKeys.push_back(makeValueKeyPair(_typeName, "type"));
  outputValuesKeys.push_back(makeValueKeyPair(_opName, "redop"));
  outputValuesKeys.push_back(makeValueKeyPair(inPlace, "inPlace"));
  outputValuesKeys.push_back(makeValueKeyPair(timeUsec, "time"));
  outputValuesKeys.push_back(makeValueKeyPair(algBw, "algBw"));
  outputValuesKeys.push_back(makeValueKeyPair(busBw, "busBw"));
  outputValuesKeys.push_back(makeValueKeyPair(wrongEltsStr, "wrong"));
  if (bufferLayout != kLayoutDefault) {
    const std::string kind = bufferLayout == kLayoutElastic ? "elastic" : "multiseg";
    outputValuesKeys.push_back(makeValueKeyPair(kind, "bufferLayout"));
    outputValuesKeys.push_back(makeValueKeyPair(layoutGpuSegs, "gpuSegments"));
    outputValuesKeys.push_back(makeValueKeyPair(layoutHostSegs, "hostSegments"));
    outputValuesKeys.push_back(makeValueKeyPair(layoutSegBytes, "segmentBytes"));
    outputValuesKeys.push_back(makeValueKeyPair(layoutMappedBytes, "mappedBytes"));
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
    outputValuesKeys.push_back(makeValueKeyPair(local_register, "localRegister"));
#endif
  }

  _outputData.push_back(outputValuesKeys);
}

void Reporter::writeFile() {
  if (!isMainThread() || !_outputValid)
    return;

  if (_outputFormat == "csv") {
    _out << "numCycle,";
    _out << "collective,";
#ifdef MPI_SUPPORT
    _out << "nodes,ranks,ranksPerNode,gpusPerRank,";
#else
    _out << "gpus,";
#endif
    _out << "size,type,redop,inplace,time,algbw,busbw,#wrong";
    if (bufferLayout != kLayoutDefault) {
      _out << ",bufferLayout,gpuSegments,hostSegments,segmentBytes,mappedBytes";
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
      _out << ",localRegister";
#endif
    }
    _out << "\n";
    for (auto iterEntries = _outputData.begin(); iterEntries != _outputData.end(); ++iterEntries) {
      for (auto iterVals = (*iterEntries).begin(); iterVals != (*iterEntries).end(); ++iterVals) {
	_out << iterVals->first;
	if (std::next(iterVals) != (*iterEntries).end()) {
	  _out << ",";
	}
      }
      _out << std::endl;
    }
  } else { //json
    _out << "[" << std::endl;
    for (auto iterEntries = _outputData.begin(); iterEntries != _outputData.end(); ++iterEntries) {
      for (auto iterVals = (*iterEntries).begin(); iterVals != (*iterEntries).end(); ++iterVals) {
        if (iterVals == (*iterEntries).begin()) {
          _out << "{";
        }
        _out << "\"" << iterVals->second << "\":" << iterVals->first;
        if (std::next(iterVals) != (*iterEntries).end()) {
          _out << ", ";
	}
      }
      if (std::next(iterEntries) != _outputData.end()) {
        _out << "}," << std::endl;
      } else {
	_out << "}" << std::endl;
      }
    }
    _out << "]" << std::endl;
  }
}

bool Reporter::isMainThread() { return is_main_thread == 1; }

#define NUM_BLOCKS 32

#ifndef CHECK_HIP_ERROR
#define CHECK_HIP_ERROR(error)                    \
    if(error != hipSuccess)                       \
    {                                             \
        fprintf(stderr,                           \
                "Hip error: '%s'(%d) at %s:%d\n", \
                hipGetErrorString(error),         \
                error,                            \
                __FILE__,                         \
                __LINE__);                        \
        exit(EXIT_FAILURE);                       \
    }
#endif

extern "C" __global__ void flush_icache()
{
    asm __volatile__("s_icache_inv \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t"
                     "s_nop 0 \n\t" ::
                         :);
}

// NCCL-tests JSON output format
enum output_file_type_t {
  JSON_FILE_OUTPUT,
  UNSPECIFIED_FILE_OUTPUT
};

// Return pointer to extension in `path` if one is found. An extension
// is the last `.` in the `path`, if there is no `/` following the `.`
// and there are characters after `.`.
//
// Therefore: returns 0 if no meaningful extension was found, or returns offset
// into string where extension begins
static const char *getExtension(const char *path) {
  if (path == nullptr) return nullptr;
  int last_dot = -1;
  int last_slash = -1;

  int pos;
  for (pos = 0; path[pos] != '\0'; ++pos) {
    switch (path[pos]) {
    case '.':
      last_dot = pos;
      break;
    case '/':
      last_slash = pos;
      break;
    default:
      break;
    }
  }

  if (last_dot > last_slash && last_dot + 1 != pos) {
    return path + last_dot + 1;
  }

  return nullptr;
}

static output_file_type_t classifyOutputFile(const char *filename) {
  const char *extension = getExtension(filename);
  if (extension != nullptr && ncclTestStrcasecmp(extension, "json") == 0) {
    return JSON_FILE_OUTPUT;
  }

  return UNSPECIFIED_FILE_OUTPUT;
}

static void outputFileInit(output_file_type_t output_file_type,
                           const char *output_file, int argc, char **argv, char **envp) {
  switch (output_file_type) {
  case JSON_FILE_OUTPUT:
    jsonOutputInit(output_file, argc, argv, envp);
    break;
  case UNSPECIFIED_FILE_OUTPUT:
  default:
    break;
  }
}

static void outputFileFinalize(output_file_type_t output_file_type) {
  switch (output_file_type) {
  case JSON_FILE_OUTPUT:
    jsonOutputFinalize();
    break;
  case UNSPECIFIED_FILE_OUTPUT:
  default:
    break;
  }
}

testResult_t initComms(ncclComm_t* comms, int nComms, int firstRank, int nRanks, int* cudaDevs, ncclUniqueId& ncclId) {
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,14,0)
  ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,27,0)
  if (ctaPolicy >= 0)
    config.CTAPolicy = ctaPolicy;
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
  config.nvlinkCentricSched = 1;
#endif
#endif
  if (ncclTestEngine.initCommConfig)
    ncclTestEngine.initCommConfig(&config);
#endif

  NCCLCHECK(ncclGroupStart());
  for (int i=0; i<nComms; i++) {
    int rank = firstRank + i;
    CUDACHECK(cudaSetDevice(cudaDevs[i]));
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,14,0)
    NCCLCHECK(ncclCommInitRankConfig(comms+i, nRanks, ncclId, rank, &config));
#else
    NCCLCHECK(ncclCommInitRank(comms+i, nRanks, ncclId, rank));
#endif
  }
  NCCLCHECK(ncclGroupEnd());
  return testSuccess;
}

// NOTE: We use the binary system, so M=Mebibytes and G=Gibibytes
static double parsesize(const char *value) {
    long long int units;
    double size;
    char size_lit[2];

    int count = sscanf(value, "%lf %1s", &size, size_lit);

    switch (count) {
    case 2:
      switch (size_lit[0]) {
      case 'G':
      case 'g':
        units = 1024*1024*1024;
        break;
      case 'M':
      case 'm':
        units = 1024*1024;
        break;
      case 'K':
      case 'k':
        units = 1024;
        break;
      default:
        return -1.0;
      };
      break;
    case 1:
      units = 1;
      break;
    default:
      return -1.0;
    }

    return size * units;
}

static bool minReqVersion(int rmajor, int rminor, int rpatch)
{
  int version;
  int major, minor, patch, rem;
  ncclGetVersion(&version);

  if (version < 10000) {
    major = version/1000;
    rem   = version%1000;
    minor = rem/100;
    patch = rem%100;
  }
  else {
    major = version/10000;
    rem   = version%10000;
    minor = rem/100;
    patch = rem%100;
  }

  if (major < rmajor)      return false;
  else if (major > rmajor) return true;

  // major == rmajor
  if (minor < rminor)      return false;
  else if (minor > rminor) return true;

  // major == rmajor && minor == rminor
  if (patch < rpatch)      return false;

  return true;
}

testResult_t CheckDelta(void* results, void* expected, size_t count, size_t offset, ncclDataType_t type, ncclRedOp_t op, uint64_t seed, int nranks, int64_t *wrongEltN) {
  CUDACHECK(ncclVerifiableVerify(results, expected, count, (int)type, (int)op, nranks, seed, offset, wrongEltN, cudaStreamDefault));
  CUDACHECK(cudaDeviceSynchronize());
  return testSuccess;
}

testResult_t InitDataReduce(void* data, const size_t count, const size_t offset, ncclDataType_t type, ncclRedOp_t op, uint64_t seed, int nranks) {
  CUDACHECK(ncclVerifiablePrepareExpected(data, count, (int)type, (int)op, nranks, seed, offset, cudaStreamDefault));
  return testSuccess;
}

testResult_t InitDataApplyBias(void* expected, void* bias, const size_t count, const size_t offset, ncclDataType_t type, ncclRedOp_t op) {
  ncclVerifiableApplyBias(expected, bias, count, (int)type, (int)op, offset, cudaStreamDefault);
  return testSuccess;
}

testResult_t InitData(void* data, const size_t count, size_t offset, ncclDataType_t type, ncclRedOp_t op, uint64_t seed, int nranks, int rank) {
  CUDACHECK(ncclVerifiablePrepareInput(data, count, (int)type, (int)op, nranks, rank, seed, offset, cudaStreamDefault));
  return testSuccess;
}

void Barrier(struct threadArgs *args) {
  thread_local int epoch = 0;
  static std::mutex lock[2];
  static std::condition_variable cond[2];
  static int counter[2] = {0, 0};

  std::unique_lock<std::mutex> ul(lock[epoch]);
  if(++counter[epoch] == args->nThreads)
    cond[epoch].notify_all();

  if(args->thread+1 == args->nThreads) {
    while(counter[epoch] != args->nThreads)
      cond[epoch].wait(ul);
    #ifdef MPI_SUPPORT
      MPI_Barrier(MPI_COMM_WORLD);
    #endif
    counter[epoch] = 0;
    cond[epoch].notify_all();
  }
  else {
    while(counter[epoch] != 0)
      cond[epoch].wait(ul);
  }
  ul.unlock();
  epoch ^= 1;
}

// Inter-thread/process barrier+allreduce. The quality of the return value
// for average=0 (which means broadcast from rank=0) is dubious. The returned
// value will actually be the result of process-local broadcast from the local thread=0.
template<typename T>
void Allreduce(struct threadArgs* args, T* value, int average) {
  thread_local int epoch = 0;
  static std::mutex lock[2];
  static std::condition_variable cond[2];
  static T accumulator[2];
  static int counter[2] = {0, 0};

  std::unique_lock<std::mutex> ul(lock[epoch]);
  if(counter[epoch] == 0) {
    if(average != 0 || args->thread == 0) accumulator[epoch] = *value;
  } else {
    switch(average) {
    case /*r0*/ 0: if(args->thread == 0) accumulator[epoch] = *value; break;
    case /*avg*/1: accumulator[epoch] += *value; break;
    case /*min*/2: accumulator[epoch] = std::min<T>(accumulator[epoch], *value); break;
    case /*max*/3: accumulator[epoch] = std::max<T>(accumulator[epoch], *value); break;
    case /*sum*/4: accumulator[epoch] += *value; break;
    }
  }

  if(++counter[epoch] == args->nThreads)
    cond[epoch].notify_all();

  if(args->thread+1 == args->nThreads) {
    while(counter[epoch] != args->nThreads)
      cond[epoch].wait(ul);

    #ifdef MPI_SUPPORT
    if(average != 0) {
      static_assert(std::is_same<T, long long>::value || std::is_same<T, double>::value, "Allreduce<T> only for T in {long long, double}");
      MPI_Datatype ty = std::is_same<T, long long>::value ? MPI_LONG_LONG :
                        std::is_same<T, double>::value ? MPI_DOUBLE :
                        MPI_Datatype();
      MPI_Op op = average == 1 ? MPI_SUM :
                  average == 2 ? MPI_MIN :
                  average == 3 ? MPI_MAX :
                  average == 4 ? MPI_SUM : MPI_Op();
      MPI_Allreduce(MPI_IN_PLACE, (void*)&accumulator[epoch], 1, ty, op, MPI_COMM_WORLD);
    }
    #endif

    if(average == 1) accumulator[epoch] /= args->totalProcs*args->nThreads;
    counter[epoch] = 0;
    cond[epoch].notify_all();
  }
  else {
    while(counter[epoch] != 0)
      cond[epoch].wait(ul);
  }
  ul.unlock();

  *value = accumulator[epoch];
  epoch ^= 1;
}

// Reduce per-thread iteration times to a process-local max, then gather one row
// per MPI process.
void GatherProcessMaxIterTimes(struct threadArgs* args, double* localTimes, int nIters, double* recvBuf) {
  thread_local int epoch = 0;
  static std::mutex lock[2];
  static std::condition_variable cond[2];
  static double* sendBuf[2] = {NULL, NULL};
  static int sendBufIters[2] = {0, 0};
  static double* recvPtr[2];
  static int counter[2] = {0, 0};

  std::unique_lock<std::mutex> ul(lock[epoch]);

  if (sendBufIters[epoch] < nIters) {
    sendBuf[epoch] = (double*)realloc(sendBuf[epoch], nIters * sizeof(double));
    sendBufIters[epoch] = nIters;
  }

  if (counter[epoch] == 0) {
    memcpy(sendBuf[epoch], localTimes, nIters * sizeof(double));
  } else {
    for (int i = 0; i < nIters; i++)
      sendBuf[epoch][i] = std::max(sendBuf[epoch][i], localTimes[i]);
  }

  if (args->thread == 0) {
    recvPtr[epoch] = recvBuf;
  }

  if(++counter[epoch] == args->nThreads)
    cond[epoch].notify_all();

  if(args->thread+1 == args->nThreads) {
    while(counter[epoch] != args->nThreads)
      cond[epoch].wait(ul);

    #ifdef MPI_SUPPORT
    if (args->totalProcs > 1) {
      MPI_Gather(sendBuf[epoch], nIters, MPI_DOUBLE,
                 recvPtr[epoch], nIters, MPI_DOUBLE,
                 0, MPI_COMM_WORLD);
    }
    #else
    if (recvPtr[epoch])
      memcpy(recvPtr[epoch], sendBuf[epoch], nIters * sizeof(double));
    #endif

    memcpy(localTimes, sendBuf[epoch], nIters * sizeof(double));
    counter[epoch] = 0;
    cond[epoch].notify_all();
  }
  else {
    while(counter[epoch] != 0)
      cond[epoch].wait(ul);
    memcpy(localTimes, sendBuf[epoch], nIters * sizeof(double));
  }
  ul.unlock();
  epoch ^= 1;
}

void ReduceProcessMaxIterTimes(double* iterTimes, const double* allProcessTimes,
                               int nProcs, int nIters) {
  for (int i = 0; i < nIters; i++) {
    double maxSec = allProcessTimes[i];
    for (int p = 1; p < nProcs; p++)
      maxSec = std::max(maxSec, allProcessTimes[p * nIters + i]);
    iterTimes[i] = maxSec;
  }
}

// Explicit instantiations so other TUs (e.g. gin_sdma_devtime.h via alltoall.cu)
// can call Allreduce through the common.h declaration.
template void Allreduce<double>(struct threadArgs* args, double* value, int average);
template void Allreduce<long long>(struct threadArgs* args, long long* value, int average);
testResult_t CheckData(struct threadArgs* args, ncclDataType_t type, ncclRedOp_t op, int root, int in_place, int64_t *wrongElts) {
  int nranks = args->nProcs*args->nGpus*args->nThreads;
  size_t count = args->expectedBytes/wordSize(type);

  int64_t *wrongPerGpu = nullptr;
  CUDACHECK(hipHostMalloc((void**)&wrongPerGpu, args->nGpus*sizeof(int64_t), cudaHostAllocMapped));

  for (int i=0; i<args->nGpus; i++) {
    int rank = ((args->proc*args->nThreads + args->thread)*args->nGpus + i);
    CUDACHECK(cudaSetDevice(args->gpus[i]));
    void *data = in_place ? ((void *)((uintptr_t)args->recvbuffs[i] + args->recvInplaceOffset*rank)) : args->recvbuffs[i];

    TESTCHECK(CheckDelta(data, args->expected[i], count, 0, type, op, 0, nranks, wrongPerGpu+i));

#if 1 && defined(DEBUG_PRINT)
    if (args->reportErrors && wrongPerGpu[i] != 0) {
      printf("rank=%d #wrong=%d\n", rank, (int)wrongPerGpu[i]);
      char *expectedHost = (char*)malloc(args->expectedBytes);
      char *dataHost = (char*)malloc(args->expectedBytes);
      int eltsz = wordSize(type);
      cudaMemcpy(expectedHost, args->expected[i], args->expectedBytes, cudaMemcpyDeviceToHost);
      cudaMemcpy(dataHost, data, args->expectedBytes, cudaMemcpyDeviceToHost);

      for(int j=0; j<args->expectedBytes/eltsz; j++) {
        unsigned long long want, got;
        want = 0;
        memcpy(&want, expectedHost + j*eltsz, eltsz);
        got = 0;
        memcpy(&got, dataHost + j*eltsz, eltsz);
        if(want != got) {
          printf(" rank=%d elt[%d]: want=0x%llx got=0x%llx\n", rank, j, want, got);
        }
      }
      free(expectedHost);
      free(dataHost);
    }
#endif
  }

  *wrongElts = 0;
  for (int i=0; i < args->nGpus; i++) *wrongElts += wrongPerGpu[i];
  cudaFreeHost(wrongPerGpu);

  if (args->reportErrors && *wrongElts) args->errors[0]++;
  return testSuccess;
}

testResult_t testStreamSynchronize(int ngpus, cudaStream_t* streams, ncclComm_t* comms) {
  cudaError_t cudaErr;
  int remaining = ngpus;
  int* done = (int*)malloc(sizeof(int)*ngpus);
  memset(done, 0, sizeof(int)*ngpus);
  timer tim;

  while (remaining) {
   int idle = 1;
   for (int i=0; i<ngpus; i++) {
     if (done[i]) continue;

     cudaErr = cudaStreamQuery(streams[i]);
     if (cudaErr == cudaSuccess) {
       done[i] = 1;
       remaining--;
       idle = 0;
       continue;
     }

     if (cudaErr != cudaErrorNotReady) CUDACHECK(cudaErr);

#if NCCL_VERSION_CODE >= NCCL_VERSION(2,4,0)
     if (test_ncclVersion >= NCCL_VERSION(2,4,0) && comms) {
       ncclResult_t ncclAsyncErr;
       NCCLCHECK(ncclCommGetAsyncError(comms[i], &ncclAsyncErr));
       if (ncclAsyncErr != ncclSuccess) {
         // An asynchronous error happened. Stop the operation and destroy
         // the communicator
         for (int i=0; i<ngpus; i++)
           NCCLCHECK(ncclCommAbort(comms[i]));
         // Abort the perf test
         NCCLCHECK(ncclAsyncErr);
       }
     }
     double delta = tim.elapsed();
     if (delta > timeout && timeout > 0) {
       for (int i=0; i<ngpus; i++)
         NCCLCHECK(ncclCommAbort(comms[i]));
       char hostname[1024];
       getHostName(hostname, 1024);
       printf("%s: Test timeout (%ds) %s:%d\n",
           hostname,
           timeout,
           __FILE__,__LINE__);
       free(done);
       return testTimeout;
     }
#endif
   }

   // We might want to let other threads (including NCCL threads) use the CPU.
   if (idle) std::this_thread::yield();
  }
  free(done);
  return testSuccess;
}

// Set by the build's HIP header probes; HIP_VERSION cannot tell stock 7.0.2 from the backport.
#ifndef RCCL_TESTS_HIP_MEM_LOCATION_HOST
#define RCCL_TESTS_HIP_MEM_LOCATION_HOST 0
#endif
#ifndef RCCL_TESTS_HIP_VMM_UNCACHED
#define RCCL_TESTS_HIP_VMM_UNCACHED 0
#endif
#ifndef RCCL_TESTS_HIP_FABRIC_HANDLE
#define RCCL_TESTS_HIP_FABRIC_HANDLE 0
#endif

// FABRIC only when NCCL_MNNVL_ENABLE=1 on a non-gfx9 GPU that supports it, else a POSIX fd.
// Same choice as DefaultDeviceVmmHandleType in rccl's test/common/MultiSegmentVmmHelpers.hpp; change both.
static hipMemAllocationHandleType deviceSegmentHandleType(int dev) {
#if RCCL_TESTS_HIP_FABRIC_HANDLE
  const char* mnnvl = getenv("NCCL_MNNVL_ENABLE");
  hipDeviceProp_t prop = {};
  int fabric = 0;
  if (mnnvl != nullptr && atoi(mnnvl) == 1 && hipGetDeviceProperties(&prop, dev) == hipSuccess &&
      strncmp(prop.gcnArchName, "gfx9", 4) != 0 &&
      hipDeviceGetAttribute(&fabric, hipDeviceAttributeHandleTypeFabricSupported, dev) == hipSuccess && fabric)
    return hipMemHandleTypeFabric;
  (void)hipGetLastError();
#else
  (void)dev;
#endif
  return hipMemHandleTypePosixFileDescriptor;
}

struct VmmRange {
  void* ptr = nullptr;
  hipDeviceptr_t base = 0;
  size_t totalSize = 0;
  int nGpu = 0;
  int nHost = 0;
  std::vector<hipMemGenericAllocationHandle_t> handles;
  std::vector<size_t> segSizes;
};

static std::mutex vmmMu;
static std::vector<VmmRange> vmmRanges;

static void releaseVmmRange(VmmRange& b) {
  size_t off = 0;
  for (size_t i = 0; i < b.handles.size(); i++) {
    const size_t len = i < b.segSizes.size() ? b.segSizes[i] : 0;
    if (b.base != 0 && len != 0) {
      hipDeviceptr_t seg = reinterpret_cast<hipDeviceptr_t>(
          reinterpret_cast<uintptr_t>(b.base) + off);
      (void)hipMemUnmap(seg, len);
    }
    if (b.handles[i] != 0) (void)hipMemRelease(b.handles[i]);
    off += len;
  }
  if (b.base != 0 && b.totalSize != 0) (void)hipMemAddressFree(b.base, b.totalSize);
  b = VmmRange{};
}

static void freeVmmPtr(void* ptr) {
  if (ptr == nullptr) return;
  std::lock_guard<std::mutex> lock(vmmMu);
  for (auto it = vmmRanges.begin(); it != vmmRanges.end(); ++it) {
    if (it->ptr == ptr) {
      releaseVmmRange(*it);
      vmmRanges.erase(it);
      return;
    }
  }
}

static size_t vmmBytes(void* ptr) {
  std::lock_guard<std::mutex> lock(vmmMu);
  for (const auto& r : vmmRanges) {
    if (r.ptr == ptr) return r.totalSize;
  }
  return 0;
}

struct LayoutSlot {
  size_t bytes;
  void* send;
  void* recv;
  void* sendReg;
  void* recvReg;
};

struct LayoutPool {
  ncclComm_t comm;
  std::vector<LayoutSlot> slots;
};

static std::mutex layoutPoolMu;
static std::vector<LayoutPool> layoutPools;

// Copies the slot out under the lock, so a pool erased by another thread is never read here.
static bool findLayoutSlot(void* send, size_t bytes, LayoutSlot* out) {
  if (send == nullptr) return false;
  std::lock_guard<std::mutex> lock(layoutPoolMu);
  for (const auto& pool : layoutPools) {
    bool mine = false;
    for (const auto& slot : pool.slots) {
      if (slot.send == send) { mine = true; break; }
    }
    if (!mine) continue;
    for (const auto& slot : pool.slots) {
      if (slot.bytes == bytes) { *out = slot; return true; }
    }
    return false;
  }
  return false;
}

static void collectSweepSizes(std::vector<size_t>& sizes, size_t minB, size_t maxB, size_t factor, size_t step) {
  auto push = [&](size_t size) {
    if (std::find(sizes.begin(), sizes.end(), size) == sizes.end()) sizes.push_back(size);
  };
  for (size_t size = minB; size <= maxB; ) {
    push(size);
    if (factor > 1) {
      if (size > maxB / factor) break;
      size *= factor;
    } else {
      if (step == 0 || size > maxB - step) break;
      size += step;
    }
  }
  for (size_t size = minB; size <= maxB; ) {
    push(size);
    if (size > maxB / 2) break;
    size *= 2;
  }
  std::sort(sizes.begin(), sizes.end());
}

// Result rows read these globals; only the main thread writes rows, so only it sets them.
static void noteLayoutReport(void* send, void* recv) {
  std::lock_guard<std::mutex> lock(vmmMu);
  const VmmRange* best = nullptr;
  for (const auto& r : vmmRanges) {
    if (r.ptr != send && r.ptr != recv) continue;
    if (best == nullptr || r.totalSize > best->totalSize) best = &r;
  }
  if (best == nullptr) return;
  layoutMappedBytes = best->totalSize;
  layoutSegBytes = best->segSizes.empty() ? 0 : best->segSizes[0];
  layoutGpuSegs = best->nGpu;
  layoutHostSegs = best->nHost;
}

static testResult_t bindLayoutForSize(struct threadArgs* args, size_t size, ncclDataType_t type) {
  if (bufferLayout == kLayoutDefault) return testSuccess;
  const size_t delta = (size_t)unalign * wordSize(type);
  for (int i = 0; i < args->nGpus; i++) {
    void* cur = args->sendbuffs[i];
    LayoutSlot slot = {};
    bool found = findLayoutSlot(cur, size, &slot);
    if (!found && delta != 0) found = findLayoutSlot((char*)cur - delta, size, &slot);
    if (!found) {
      fprintf(stderr, "layout buffer for size %zu is not allocated\n", size);
      return testInternalError;
    }
    args->sendbuffs[i] = (char*)slot.send + delta;
    args->recvbuffs[i] = (char*)slot.recv + delta;
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
    if (args->sendRegHandles) args->sendRegHandles[i] = slot.sendReg;
    if (args->recvRegHandles) args->recvRegHandles[i] = slot.recvReg;
#endif
    if (i == 0 && is_main_thread) noteLayoutReport(slot.send, slot.recv);
  }
  return testSuccess;
}

struct LayoutGeometry {
  int nSeg = 0;
  int nGpu = 0;
  int nHost = 0;
  size_t gran = 0;
  hipMemAllocationProp devProp = {};
  hipMemAllocationProp hostProp = {};
};

static testResult_t getLayoutGeometry(int dev, LayoutGeometry* g) {
  g->nHost = bufferLayout == kLayoutElastic ? hostSegments : 0;
  g->nSeg = vmmSegments;
  g->nGpu = g->nSeg - g->nHost;
  if (g->nGpu < 1 || g->nSeg < 2 || g->nHost < 0) {
    fprintf(stderr, "buffer layout needs at least one GPU segment and two segments total\n");
    return testInvalidUsage;
  }

  hipMemAllocationProp& devProp = g->devProp;
#if RCCL_TESTS_HIP_VMM_UNCACHED && USE_NCCL_MEM_ALLOC
  // Match the default allocation: ncclMemAlloc is uncached, cudaMalloc is cached.
  devProp.type = hipMemAllocationTypeUncached;
#else
  devProp.type = hipMemAllocationTypePinned;
#endif
  devProp.location.type = hipMemLocationTypeDevice;
  devProp.location.id = dev;
  devProp.requestedHandleType = deviceSegmentHandleType(dev);
  devProp.allocFlags.gpuDirectRDMACapable = 1;

  // Minimum rather than recommended granularity, so that small messages already span several segments.
  size_t devGran = 0;
  if (hipMemGetAllocationGranularity(&devGran, &devProp, hipMemAllocationGranularityMinimum) != hipSuccess
      || devGran == 0) {
    fprintf(stderr, "hipMemGetAllocationGranularity failed for device %d\n", dev);
    return testCudaError;
  }
  g->gran = devGran;

#if RCCL_TESTS_HIP_MEM_LOCATION_HOST
  if (g->nHost > 0) {
    hipMemAllocationProp& hostProp = g->hostProp;
    hostProp.type = hipMemAllocationTypePinned;
    hostProp.location.type = hipMemLocationTypeHost;
    hostProp.location.id = 0;
    hostProp.requestedHandleType = hipMemHandleTypePosixFileDescriptor;
    size_t hostGran = 0;
    if (hipMemGetAllocationGranularity(&hostGran, &hostProp, hipMemAllocationGranularityMinimum) != hipSuccess
        || hostGran == 0) {
      fprintf(stderr, "hipMemGetAllocationGranularity failed for host memory\n");
      return testCudaError;
    }
    if (hostGran > g->gran) g->gran = hostGran;
  }
#else
  if (g->nHost > 0) {
    fprintf(stderr, "elastic host segments need a HIP with host VMM (hipMemLocationTypeHost)\n");
    return testNotImplemented;
  }
#endif
  return testSuccess;
}

static size_t layoutSegmentBytes(const LayoutGeometry& g, size_t minBytes) {
  size_t segSize = (minBytes + static_cast<size_t>(g.nSeg) - 1) / static_cast<size_t>(g.nSeg);
  segSize = ((segSize + g.gran - 1) / g.gran) * g.gran;
  return segSize == 0 ? g.gran : segSize;
}

// Where HIP reports the mapped layout segments of one GPU are backed, read back from each handle.
struct LayoutBacking {
  size_t ranges = 0;
  size_t gpuSegs = 0;
  size_t hostSegs = 0;
  bool lastHost = false;
  size_t registered = 0;  // ranges RCCL accepted for registration
};

static testResult_t allocVmmRange(size_t minBytes, void** out, LayoutBacking* backing) {
  int dev = 0;
  CUDACHECK(cudaGetDevice(&dev));
  LayoutGeometry g;
  TESTCHECK(getLayoutGeometry(dev, &g));
  const int nSeg = g.nSeg;
  const int nGpu = g.nGpu;
  const size_t gran = g.gran;
  const size_t segSize = layoutSegmentBytes(g, minBytes);
  const size_t totalSize = segSize * static_cast<size_t>(nSeg);

  hipDeviceptr_t base = 0;
  if (hipMemAddressReserve(&base, totalSize, gran, 0, 0) != hipSuccess) {
    fprintf(stderr, "hipMemAddressReserve failed for %zu bytes\n", totalSize);
    return testCudaError;
  }

  VmmRange range;
  range.base = base;
  range.totalSize = totalSize;
  range.nGpu = nGpu;
  range.nHost = g.nHost;
  range.handles.assign(nSeg, 0);
  range.segSizes.assign(nSeg, segSize);

  hipMemAccessDesc accessDesc = {};
  accessDesc.location.type = hipMemLocationTypeDevice;
  accessDesc.location.id = dev;
  accessDesc.flags = hipMemAccessFlagsProtReadWrite;

  for (int s = 0; s < nSeg; s++) {
    const bool isHost = s >= nGpu;
    hipMemAllocationProp* prop = isHost ? &g.hostProp : &g.devProp;
    hipDeviceptr_t segVa = reinterpret_cast<hipDeviceptr_t>(
        reinterpret_cast<uintptr_t>(base) + static_cast<uintptr_t>(s) * segSize);
    if (hipMemCreate(&range.handles[s], segSize, prop, 0) != hipSuccess ||
        hipMemMap(segVa, segSize, 0, range.handles[s], 0) != hipSuccess) {
      fprintf(stderr, "failed to map %s segment %d/%d (%zu bytes)\n",
              isHost ? "host" : "device", s, nSeg, segSize);
      releaseVmmRange(range);
      return testCudaError;
    }
    hipMemAllocationProp got = {};
    if (hipMemGetAllocationPropertiesFromHandle(&got, range.handles[s]) != hipSuccess) {
      fprintf(stderr, "failed to read back the location of segment %d/%d\n", s, nSeg);
      releaseVmmRange(range);
      return testCudaError;
    }
    backing->lastHost = got.location.type != hipMemLocationTypeDevice;
    if (backing->lastHost) backing->hostSegs++; else backing->gpuSegs++;
  }
  backing->ranges++;
  if (hipMemSetAccess(base, totalSize, &accessDesc, 1) != hipSuccess) {
    fprintf(stderr, "hipMemSetAccess failed\n");
    releaseVmmRange(range);
    return testCudaError;
  }

  range.ptr = reinterpret_cast<void*>(base);
  {
    std::lock_guard<std::mutex> lock(vmmMu);
    vmmRanges.push_back(range);
  }
  *out = range.ptr;
  return testSuccess;
}

// Every sweep size gets its own send and recv range, so the budget must cover their sum, not one maxBytes buffer.
// nodeGpus is the number of GPUs this job drives on this node; their host segments share the node's memory.
static testResult_t checkLayoutPlan(size_t nranks, size_t budget, size_t maxMem, size_t nodeGpus) {
  int dev = 0;
  CUDACHECK(cudaGetDevice(&dev));
  LayoutGeometry g;
  TESTCHECK(getLayoutGeometry(dev, &g));
  std::vector<size_t> sizes;
  collectSweepSizes(sizes, minBytes, maxBytes, stepFactor, stepBytes);
  const size_t pad = 8 * (size_t)unalign;
  const char* kind = bufferLayout == kLayoutElastic ? "elastic" : "multiseg";
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
  const int reg = local_register;
#else
  const int reg = 0;
#endif
  size_t devBytes = 0, hostBytes = 0, mappedBytes = 0, lastMapped = 0, lastSeg = 0, expectBytes = 0;
  for (size_t size : sizes) {
    size_t sendBytes = 0, recvBytes = 0;
    ncclTestEngine.getBuffSize(&sendBytes, &recvBytes, size, nranks);
    if (recvBytes > expectBytes) expectBytes = recvBytes;
    const size_t sendSeg = layoutSegmentBytes(g, sendBytes + pad);
    const size_t recvSeg = layoutSegmentBytes(g, recvBytes + pad);
    devBytes += (sendSeg + recvSeg) * g.nGpu;
    hostBytes += (sendSeg + recvSeg) * g.nHost;
    mappedBytes += (sendSeg + recvSeg) * g.nSeg;
    // Report the larger of the two ranges, as the result rows do (recv for all_gather and gather).
    lastSeg = std::max(sendSeg, recvSeg);
    lastMapped = lastSeg * g.nSeg;
    if (is_main_thread) {
      printf("# buffer_layout %s mapped_bytes %zu gpu_segments %d host_segments %d segment_bytes %zu "
             "local_register %d message_bytes %zu\n",
             kind, lastMapped, g.nGpu, g.nHost, lastSeg, reg, std::max(sendBytes, recvBytes));
    }
  }
  jsonOutputBufferLayout(kind, lastMapped, g.nGpu, g.nHost, lastSeg, reg);
  if (datacheck) devBytes += expectBytes + pad;
  if (test_bias) devBytes += maxBytes + pad;
  if (devBytes > budget) {
    fprintf(stderr, "--buffer_layout needs %zu bytes of GPU memory for %zu sizes, but %zu are available; "
                    "use a larger -f or a smaller -e\n", devBytes, sizes.size(), budget);
    return testInvalidUsage;
  }
  // Host segments are pinned host memory; every GPU of this job on the node maps its own.
  // RCCL_TESTS_LAYOUT_HOST_MEM_BYTES stands in for the node's memory so a test can hit the limit with small buffers.
  const long physPages = sysconf(_SC_PHYS_PAGES), pageBytes = sysconf(_SC_PAGE_SIZE);
  const char* hostMemEnv = getenv("RCCL_TESTS_LAYOUT_HOST_MEM_BYTES");
  const size_t hostMem = hostMemEnv ? strtoull(hostMemEnv, NULL, 0)
                       : physPages > 0 && pageBytes > 0 ? (size_t)physPages * (size_t)pageBytes : 0;
  if (hostMem != 0 && hostBytes != 0 && hostBytes > hostMem / nodeGpus) {
    fprintf(stderr, "--buffer_layout elastic needs %zu bytes of pinned host memory per GPU for %zu sizes "
                    "(%zu GPUs on this node), but the node has %zu; use a larger -f or a smaller -e\n",
            hostBytes, sizes.size(), nodeGpus, hostMem);
    return testInvalidUsage;
  }
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
  // A rank's symmetric windows share one VA space the size of device memory; host segments count too.
  if (local_register == SYMMETRIC_REGISTER && mappedBytes > maxMem) {
    fprintf(stderr, "--buffer_layout with -R 2 maps %zu bytes of windows, more than the %zu-byte symmetric space; "
                    "use a larger -f or a smaller -e\n", mappedBytes, maxMem);
    return testInvalidUsage;
  }
#endif
  return testSuccess;
}

// Layouts require coarse memory, so the expected and bias buffers take the coarse branch of AllocateBuffs.
static testResult_t allocDefaultOne(void** ptr, size_t bytes) {
#if USE_NCCL_MEM_ALLOC
  NCCLCHECK(ncclMemAlloc(ptr, bytes));
#else
  CUDACHECK(cudaMalloc(ptr, bytes));
#endif
  return testSuccess;
}

static testResult_t freeDefaultOne(void* ptr) {
  if (ptr == nullptr) return testSuccess;
#if USE_NCCL_MEM_ALLOC
  NCCLCHECK(ncclMemFree(ptr));
#else
  CUDACHECK(cudaFree(ptr));
#endif
  return testSuccess;
}

#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
static testResult_t registerLayoutBuffers(ncclComm_t comm, void* sendbuf, void* recvbuf, void** sendReg,
                                         void** recvReg, size_t* registered) {
  const size_t sendBytes = vmmBytes(sendbuf);
  const size_t recvBytes = vmmBytes(recvbuf);
  if (sendBytes == 0 || recvBytes == 0) {
    fprintf(stderr, "layout buffer is missing a VMM registration size\n");
    return testInternalError;
  }
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,27,0)
  if (test_ncclVersion >= NCCL_VERSION(2,27,0) && local_register == SYMMETRIC_REGISTER) {
    NCCLCHECK(ncclCommWindowRegister(comm, sendbuf, sendBytes, (ncclWindow_t*)sendReg, NCCL_WIN_COLL_SYMMETRIC));
    NCCLCHECK(ncclCommWindowRegister(comm, recvbuf, recvBytes, (ncclWindow_t*)recvReg, NCCL_WIN_COLL_SYMMETRIC));
    *registered += 2;
    return testSuccess;
  }
#endif
  if (local_register) {
    NCCLCHECK(ncclCommRegister(comm, sendbuf, sendBytes, sendReg));
    NCCLCHECK(ncclCommRegister(comm, recvbuf, recvBytes, recvReg));
    *registered += 2;
  }
  return testSuccess;
}
#endif

static testResult_t allocLayoutGpu(ncclComm_t comm, void** sendbuff, void** recvbuff,
                                   void** expected, void** bias, void** sendReg, void** recvReg, void** biasReg,
                                   int nranks) {
  std::vector<size_t> sizes;
  collectSweepSizes(sizes, minBytes, maxBytes, stepFactor, stepBytes);
  if (sizes.empty()) return testInternalError;

  LayoutPool pool;
  pool.comm = comm;
  // Window registration inside a group writes the handle at ncclGroupEnd, so slots must not move.
  pool.slots.reserve(sizes.size());
  const size_t pad = 8 * (size_t)unalign;
  size_t expectBytes = 0;
  LayoutBacking backing;
  for (size_t size : sizes) {
    size_t sendBytes = 0, recvBytes = 0;
    ncclTestEngine.getBuffSize(&sendBytes, &recvBytes, size, nranks);
    if (recvBytes > expectBytes) expectBytes = recvBytes;
    LayoutSlot slot = {};
    slot.bytes = size;
    TESTCHECK(allocVmmRange(sendBytes + pad, &slot.send, &backing));
    TESTCHECK(allocVmmRange(recvBytes + pad, &slot.recv, &backing));
    CUDACHECK(hipMemset(slot.send, 1, sendBytes + pad));
    CUDACHECK(hipMemset(slot.recv, 1, recvBytes + pad));
    pool.slots.push_back(slot);
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
    if (sendReg && recvReg) {
      LayoutSlot& kept = pool.slots.back();
      TESTCHECK(registerLayoutBuffers(comm, kept.send, kept.recv, &kept.sendReg, &kept.recvReg,
                                      &backing.registered));
    }
#else
    (void)sendReg;
    (void)recvReg;
#endif
  }
  // Main thread only, one line per GPU it allocates, so a large job does not repeat it on every rank.
  if (is_main_thread) {
    printf("# buffer_layout_backing ranges %zu gpu_segments %zu host_segments %zu last_segment %s "
           "registered_ranges %zu\n", backing.ranges, backing.gpuSegs, backing.hostSegs,
           backing.lastHost ? "host" : "device", backing.registered);
  }
  if (datacheck && expected) TESTCHECK(allocDefaultOne(expected, expectBytes + pad));
  if (bias && test_bias) {
    TESTCHECK(allocDefaultOne(bias, maxBytes + pad));
    CUDACHECK(hipMemset(*bias, 1, maxBytes + pad));
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
    if (biasReg && local_register) {
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,27,0)
      if (!(test_ncclVersion >= NCCL_VERSION(2,27,0) && local_register == SYMMETRIC_REGISTER))
#endif
        NCCLCHECK(ncclCommRegister(comm, *bias, maxBytes, biasReg));
    }
#else
    (void)biasReg;
#endif
  }
  *sendbuff = pool.slots.front().send;
  *recvbuff = pool.slots.front().recv;
  // The handles are installed per size by bindLayoutForSize; symmetric ones are only valid after ncclGroupEnd.
  {
    std::lock_guard<std::mutex> lock(layoutPoolMu);
    layoutPools.push_back(std::move(pool));
  }
  return testSuccess;
}

#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
static testResult_t deregisterTestWindows(
    ncclComm_t* comms, void** sendRegHandles, void** recvRegHandles, void** biasRegHandles,
    int count) {
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,27,0)
  const bool symmetric = test_ncclVersion >= NCCL_VERSION(2,27,0) && local_register == SYMMETRIC_REGISTER;
#else
  const bool symmetric = false;
#endif
  if (bufferLayout != kLayoutDefault && local_register && !symmetric) {
    std::vector<std::pair<ncclComm_t, void*>> regs;
    {
      std::lock_guard<std::mutex> lock(layoutPoolMu);
      for (auto& pool : layoutPools) {
        bool mine = false;
        for (int i = 0; i < count; i++) if (comms[i] == pool.comm) mine = true;
        if (!mine) continue;
        for (auto& slot : pool.slots) {
          if (slot.sendReg) regs.emplace_back(pool.comm, slot.sendReg);
          if (slot.recvReg) regs.emplace_back(pool.comm, slot.recvReg);
          slot.sendReg = nullptr;
          slot.recvReg = nullptr;
        }
      }
    }
    for (auto& reg : regs) NCCLCHECK(ncclCommDeregister(reg.first, reg.second));
    for (int i = 0; i < count; i++) {
      sendRegHandles[i] = nullptr;
      recvRegHandles[i] = nullptr;
      if (test_bias && biasRegHandles[i]) {
        NCCLCHECK(ncclCommDeregister(comms[i], biasRegHandles[i]));
        biasRegHandles[i] = nullptr;
      }
    }
    return testSuccess;
  }
  for (int i = 0; i < count; i++) {
    // Symmetric windows are drained by ncclDevrFinalize during comm destroy.
    if (symmetric) continue;
    if (local_register) NCCLCHECK(ncclCommDeregister(comms[i], sendRegHandles[i]));
    if (local_register) NCCLCHECK(ncclCommDeregister(comms[i], recvRegHandles[i]));
    if (local_register && test_bias) NCCLCHECK(ncclCommDeregister(comms[i], biasRegHandles[i]));
  }
  return testSuccess;
}
#endif

// Must mirror the memorytype branches in AllocateBuffs.
static testResult_t freeTestBuffer(void** buff) {
  if (*buff == nullptr) return testSuccess;
  if (memorytype == ncclHost) {
    CUDACHECK(hipHostFree(*buff));
  } else if (memorytype == ncclFine || memorytype == ncclManaged) {
    CUDACHECK(cudaFree(*buff));
  } else {
#if USE_NCCL_MEM_ALLOC
    NCCLCHECK(ncclMemFree(*buff));
#else
    CUDACHECK(cudaFree(*buff));
#endif
  }
  *buff = nullptr;
  return testSuccess;
}

static testResult_t freeTestDeviceBuffers(
    void** sendbuffs, void** recvbuffs, void** bias, void** expected, int count) {
  if (bufferLayout != kLayoutDefault) {
    std::vector<LayoutSlot> doomed;
    {
      std::lock_guard<std::mutex> lock(layoutPoolMu);
      for (int i = 0; i < count; i++) {
        void* key = sendbuffs[i];
        if (key == nullptr) continue;
        for (auto it = layoutPools.begin(); it != layoutPools.end(); ++it) {
          bool hit = false;
          for (const auto& slot : it->slots) if (slot.send == key) hit = true;
          if (!hit) continue;
          doomed.insert(doomed.end(), it->slots.begin(), it->slots.end());
          layoutPools.erase(it);
          break;
        }
      }
    }
    for (auto& slot : doomed) {
      freeVmmPtr(slot.send);
      freeVmmPtr(slot.recv);
    }
    for (int i = 0; i < count; i++) {
      sendbuffs[i] = nullptr;
      recvbuffs[i] = nullptr;
      if (test_bias && bias[i]) {
        TESTCHECK(freeDefaultOne(bias[i]));
        bias[i] = nullptr;
      }
      if (datacheck && expected[i]) {
        TESTCHECK(freeDefaultOne(expected[i]));
        expected[i] = nullptr;
      }
    }
    return testSuccess;
  }
  for (int i = 0; i < count; i++) {
    TESTCHECK(freeTestBuffer(&sendbuffs[i]));
    TESTCHECK(freeTestBuffer(&recvbuffs[i]));
    if (test_bias) TESTCHECK(freeTestBuffer(&bias[i]));
    if (datacheck) TESTCHECK(freeTestBuffer(&expected[i]));
  }
  return testSuccess;
}

static testResult_t destroyTestComms(ncclComm_t* comms, int count) {
  for (int i = 0; i < count; i++) {
    NCCLCHECK(ncclCommDestroy(comms[i]));
  }
  return testSuccess;
}

testResult_t startColl(struct threadArgs* args, ncclDataType_t type, ncclRedOp_t opIndex, int root, int in_place, int iter) {
  size_t count = args->nbytes / wordSize(type);

  // Only the default layout slides. Multiseg and elastic buffers are sized to the message.
  size_t shift = 0;
  if (bufferLayout == kLayoutDefault) {
    if(enable_rotating_tensor) {
      shift = cache_bytes * (iter % 2);
    }
    else {
      size_t totalnbytes = std::max(args->sendBytes, args->expectedBytes);
      size_t steps = totalnbytes ? args->maxbytes / totalnbytes : 1;
      shift = totalnbytes * (iter % steps);
    }
  }

  if (args->nGpus > 1) NCCLCHECK(ncclGroupStart());
  for (int i = 0; i < args->nGpus; i++) {
#ifndef NCCL_MAJOR
    CUDACHECK(cudaSetDevice(args->gpus[i]));
#endif
    int rank = ((args->proc*args->nThreads + args->thread)*args->nGpus + i);
    char* recvBuff = ((char*)args->recvbuffs[i]) + shift;
    char* sendBuff = ((char*)args->sendbuffs[i]) + shift;
    char* bias = test_bias ? ((char*)args->bias[i]) + shift : nullptr;
    ncclRedOp_t op;

    if(opIndex < ncclNumOps) {
      op = opIndex;
    }
    #if NCCL_VERSION_CODE >= NCCL_VERSION(2,11,0)
    else {
      union {
        int8_t i8; uint8_t u8; int32_t i32; uint32_t u32; int64_t i64; uint64_t u64;
        half f16; float f32; double f64;
        #if HAVE_BF16
        hip_bfloat16 bf16;
        #endif
        #if HAVE_FP8
        rccl_float8 fp8_e4m3; rccl_bfloat8 fp8_e5m2;
        #endif
      };
      switch(type) {
      case ncclInt8: i8 = ncclVerifiablePremulScalar<int8_t>(rank); break;
      case ncclUint8: u8 = ncclVerifiablePremulScalar<uint8_t>(rank); break;
      case ncclInt32: i32 = ncclVerifiablePremulScalar<int32_t>(rank); break;
      case ncclUint32: u32 = ncclVerifiablePremulScalar<uint32_t>(rank); break;
      case ncclInt64: i64 = ncclVerifiablePremulScalar<int64_t>(rank); break;
      case ncclUint64: u64 = ncclVerifiablePremulScalar<uint64_t>(rank); break;
      case ncclFloat16: f16 = ncclVerifiablePremulScalar<half>(rank); break;
      case ncclFloat32: f32 = ncclVerifiablePremulScalar<float>(rank); break;
      case ncclFloat64: f64 = ncclVerifiablePremulScalar<double>(rank); break;
      #if HAVE_BF16
      case ncclBfloat16: bf16 = ncclVerifiablePremulScalar<hip_bfloat16>(rank); break;
      #endif
      #if HAVE_FP8
      case ncclFloat8e4m3: fp8_e4m3 = ncclVerifiablePremulScalar<rccl_float8>(rank); break;
      case ncclFloat8e5m2 : fp8_e5m2 = ncclVerifiablePremulScalar<rccl_bfloat8>(rank); break;
      #endif
      default: break; // Just to silence clang
      }
      NCCLCHECK(ncclRedOpCreatePreMulSum(&op, &u64, type, ncclScalarHostImmediate, args->comms[i]));
    }
    #endif

    if(enable_cache_flush > 0 && ((iter % enable_cache_flush) == 0)) {
      hipLaunchKernelGGL(flush_icache, dim3(gpu_block3), dim3(64), 0, args->streams[i]);
    }

    if (deviceImpl == 0) {
      TESTCHECK(args->collTest->runColl(
            (void*)(in_place ? recvBuff : sendBuff), in_place ? args->sendInplaceOffset*rank : 0,
            (void*)recvBuff, in_place ? args->recvInplaceOffset*rank : 0,
            count, type, op, root, args->comms[i], args->streams[i], 0, bias));
    } else {
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
      void* sendwin = args->sendRegHandles[i];
      void* recvwin = args->recvRegHandles[i];
      CUDACHECK(cudaSetDevice(args->gpus[i]));
      TESTCHECK(args->collTest->runColl(
            (void*)(in_place ? recvwin : sendwin), shift + (in_place ? args->sendInplaceOffset*rank : 0),
            (void*)recvwin, shift + (in_place ? args->recvInplaceOffset*rank : 0),
            count, type, op, root, (ncclComm_t)testDevComms(args, i), args->streams[i], deviceImpl, bias));
#endif
    }

    #if NCCL_VERSION_CODE >= NCCL_VERSION(2,11,0)
    if(opIndex >= ncclNumOps) {
      NCCLCHECK(ncclRedOpDestroy(op, args->comms[i]));
    }
    #endif
  }
  if (args->nGpus > 1) NCCLCHECK(ncclGroupEnd());

  if (blocking_coll) {
    // Complete op before returning
    TESTCHECK(testStreamSynchronize(args->nGpus, args->streams, args->comms));
  }
  if (blocking_coll == 1) Barrier(args);
  return testSuccess;
}

testResult_t completeColl(struct threadArgs* args) {
  if (blocking_coll && agg_iters <= 1) return testSuccess;

  TESTCHECK(testStreamSynchronize(args->nGpus, args->streams, args->comms));
  return testSuccess;
}

static int getEventCount(int eventIters) {
  return blocking_coll == 3 ? eventIters*2 : eventIters + 1;
}

testResult_t getElapsedTimes(struct threadArgs* args, int eventIters, int aggIters) {
  args->ms = (float*) malloc(sizeof(float)*args->nGpus*eventIters);
  int pairedEvents = blocking_coll == 3;
  int eventCount = getEventCount(eventIters);
  // Get timings
  for (int i = 0; i < args->nGpus; i++) {
    CUDACHECK(cudaSetDevice(args->gpus[i]));
    for (int j = 0; j < eventIters; j++) {
      int startEvent = pairedEvents ? 2*j : j;
      int stopEvent = pairedEvents ? 2*j + 1 : j + 1;
      CUDACHECK(cudaEventElapsedTime(&args->ms[i*(eventIters) + j], args->events[i*eventCount + startEvent], args->events[i*eventCount + stopEvent]));

      // This elapsed time is for iterations equal to agg_iters.
      // We need to divide by aggIters
      args->ms[i*(eventIters)+j] /= aggIters;
    }
  }
  return testSuccess;
}

testResult_t recordEvents(struct threadArgs* args, int iterations, int iteration, int stopEvent = 0) {
  int pairedEvents = blocking_coll == 3;
  int eventCount = getEventCount(iterations);
  int eventIndex = pairedEvents ? 2*iteration + stopEvent : iteration;
  for(int i = 0; i < args->nGpus; i++) {
    CUDACHECK(cudaSetDevice(args->gpus[i]));
    CUDACHECK(cudaEventRecord(args->events[i*eventCount + eventIndex], args->streams[i]));
  }
  return testSuccess;
}

testResult_t initEvents(struct threadArgs* args, int eventIters) {
  int eventCount = getEventCount(eventIters);
  // Normal timing shares boundary events; z3 uses start/stop pairs to exclude barriers.
  args->events = (cudaEvent_t*) malloc(sizeof(cudaEvent_t)*args->nGpus*eventCount);
  for (int i = 0; i < args->nGpus; i++) {
    CUDACHECK(cudaSetDevice(args->gpus[i]));
    for (int j = 0; j < eventCount; j++) {
      CUDACHECK(cudaEventCreate(&args->events[(i*eventCount + j)]));
    }
  }
  return testSuccess;
}

testResult_t destroyEvents(struct threadArgs* args, int eventIters) {
  int eventCount = getEventCount(eventIters);
  for (int i = 0; i < args->nGpus; i++) {
    for (int j = 0; j < eventCount; j++)
      CUDACHECK(cudaEventDestroy(args->events[i*eventCount+j]));
  }
  free(args->events);
  return testSuccess;
}

// --timer 2/3 lead-in: an untimed 64-float all-reduce on per-thread scratch, released at process exit.
static thread_local std::vector<float*> leadinBufs;
static const size_t leadinCount = 64;

static testResult_t enqueueLeadIn(struct threadArgs* args) {
  if (args->nGpus > 1) NCCLCHECK(ncclGroupStart());
  for (int i = 0; i < args->nGpus; i++) {
    NCCLCHECK(ncclAllReduce(leadinBufs[i], leadinBufs[i], leadinCount, ncclFloat, ncclSum, args->comms[i],
                            args->streams[i]));
  }
  if (args->nGpus > 1) NCCLCHECK(ncclGroupEnd());
  return testSuccess;
}

// Allocates the scratch and runs one untimed lead-in so its connections exist before any measurement.
// Called by every thread of every rank in threadRunTests, before the network counters start.
static testResult_t setupLeadIn(struct threadArgs* args) {
  for (int i = 0; i < args->nGpus; i++) {
    float* b;
    CUDACHECK(cudaSetDevice(args->gpus[i]));
    CUDACHECK(cudaMalloc(&b, leadinCount*sizeof(float)));
    CUDACHECK(cudaMemset(b, 0, leadinCount*sizeof(float)));
    leadinBufs.push_back(b);
  }
  TESTCHECK(enqueueLeadIn(args));
  TESTCHECK(testStreamSynchronize(args->nGpus, args->streams, args->comms));
  return testSuccess;
}

testResult_t BenchTime(struct threadArgs* args, ncclDataType_t type, ncclRedOp_t op, int root, int in_place) {
  size_t count = args->nbytes / wordSize(type);
  if (datacheck) {
    // Initialize sendbuffs, recvbuffs and expected
    TESTCHECK(args->collTest->initData(args, type, op, root, 99, in_place));
  }

  if (warmup_iters) {
    // Sync
    TESTCHECK(startColl(args, type, op, root, in_place, 0));
    TESTCHECK(completeColl(args));
  }

  const bool gpuTimer = timer_mode == 1 || timer_mode == 2;
  const bool leadIn = timer_mode == 2 || timer_mode == 3;
  if (leadIn && (int)leadinBufs.size() != args->nGpus) {
    fprintf(stderr, "--timer %d: lead-in scratch not set up (%zu of %d GPUs)\n", timer_mode, leadinBufs.size(),
            args->nGpus);
    return testInternalError;
  }

  // --timer 1/2: per-GPU events [pre-lead-in, start, stop] on the measured stream, created before the barrier
  std::vector<cudaEvent_t> tEv(gpuTimer ? 3*args->nGpus : 0);
  auto recordTimerEvent = [&](int slot) -> testResult_t {
    for (int i = 0; i < args->nGpus; i++) {
      CUDACHECK(cudaSetDevice(args->gpus[i]));
      CUDACHECK(cudaEventRecord(tEv[3*i+slot], args->streams[i]));
    }
    return testSuccess;
  };
  for (int i = 0; i < (int)tEv.size(); i++) {
    CUDACHECK(cudaSetDevice(args->gpus[i/3]));
    CUDACHECK(cudaEventCreate(&tEv[i]));
  }

  timing_diag::Record drec = {};
  timing_diag::stamp(drec.barEnter);
  Barrier(args);
  timing_diag::stamp(drec.barExit);
  drec.injectNs = timing_diag::inject((args->proc*args->nThreads + args->thread)*args->nGpus);
  timing_diag::stamp(drec.injectEnd);

  // Peers that left the barrier late are waited for here, before the measured interval starts.
  int64_t leadinStart = 0;
  timing_diag::stamp(leadinStart);
  if (leadIn) {
    if (gpuTimer) TESTCHECK(recordTimerEvent(0));
    TESTCHECK(enqueueLeadIn(args));
  }
  // --timer 3: the host timer starts only once the lead-in has completed
  if (timer_mode == 3) TESTCHECK(testStreamSynchronize(args->nGpus, args->streams, args->comms));
  if (gpuTimer) TESTCHECK(recordTimerEvent(1));

  // Device-time-only mode (--device_timing=2): for collectives that provide a
  // device-timing hook, skip the host/graph timed loop entirely and report the
  // in-kernel wall_clock64 measurement as the metric. Warmup and datacheck still
  // run (correctness). Mode 1 keeps the normal timed loop and augments with an
  // extra line; mode 0 is off.
  const int devTimeMode =
      (deviceImpl != 0 && args->collTest->deviceTime != nullptr) ? deviceTimingMode : 0;
  // Device-time-only applies to the out-of-place pass (the reported metric). The
  // in-place pass keeps normal timing so its column stays valid.
  const bool deviceOnly = (devTimeMode == 2) && (in_place == 0);

#if HIP_VERSION >= 50221310
  std::vector<cudaGraph_t> graphs(args->nGpus);
  std::vector<cudaGraphExec_t> graphExec(args->nGpus);
  if (cudaGraphLaunches >= 1 && !deviceOnly) {
    // Begin cuda graph capture
    for (int i=0; i<args->nGpus; i++) {
      // Thread local mdoe is needed for:
      // - Multi-thread mode: where graph capture and instantiation can happen concurrently across threads
      // - P2P pre-connect: when there is no warm-up, P2P pre-connect is done during graph capture.
      //   Since pre-connect calls cudaMalloc, we cannot use global capture mode
      CUDACHECK(cudaStreamBeginCapture(args->streams[i], cudaStreamCaptureModeThreadLocal));
    }
  }
#endif

  int record = per_iter_timing && !deviceOnly;
  if (record) TESTCHECK(initEvents(args, iters));

  // Performance Benchmark
  double collOnlySec = 0;
  int pairedEvents = record && blocking_coll == 3;
  timing_diag::stamp(drec.timerStart);
  timer tim;
  if (!deviceOnly) {
    for (int iter = 0; iter < iters; iter++) {
      double t0 = tim.elapsed();
      if (agg_iters>1) NCCLCHECK(ncclGroupStart());
      if (record) TESTCHECK(recordEvents(args, iters, iter));
      for (int aiter = 0; aiter < agg_iters; aiter++) {
        TESTCHECK(startColl(args, type, op, root, in_place, iter*agg_iters+aiter));
      }
      if (agg_iters>1) NCCLCHECK(ncclGroupEnd());
      if (blocking_coll == 3) {
        TESTCHECK(testStreamSynchronize(args->nGpus, args->streams, args->comms));
        if (pairedEvents) TESTCHECK(recordEvents(args, iters, iter, 1));
        collOnlySec += tim.elapsed() - t0;
        Barrier(args);
      }
    }
  }
  if (record && !pairedEvents) TESTCHECK(recordEvents(args, iters, iters));
  if (gpuTimer) TESTCHECK(recordTimerEvent(2));

#if HIP_VERSION >= 50221310
  if (cudaGraphLaunches >= 1 && !deviceOnly) {
    // HIP (and CUDA) graph limitation: in single-process multi-GPU mode (-g N),
    // graph nodes are associated with the calling thread's current device at
    // capture time, not the stream's device. RCCL internally calls cudaSetDevice()
    // per communicator during ncclGroupEnd, so graph nodes are captured correctly.
    //
    // Two internal IDs control graph execution:
    //   - instantiateDeviceId: recorded from the calling thread's current device
    //     at cudaGraphInstantiate() time.
    //   - launchStreamDeviceId: the device that owns the stream passed to
    //     cudaGraphLaunch().
    //
    // When instantiateDeviceId != launchStreamDeviceId, the runtime takes a
    // fallback (TOPOORDER) path that crashes on HIP (SIGSEGV at 0x1b8) and
    // produces silent data corruption on CUDA.
    //
    // Example with -g 8 (8 GPUs, single process):
    //   ncclGroupEnd -> doLaunches calls cudaSetDevice(7) last during capture.
    //   Without fix:
    //     cudaGraphInstantiate(graph[0]) -> instantiateDeviceId = 7 (wrong)
    //     cudaGraphLaunch(graph[0], stream[0]) -> launchStreamDeviceId = 0
    //     7 != 0 -> fallback path -> SIGSEGV on HIP
    //   With fix:
    //     cudaSetDevice(0); cudaGraphInstantiate(graph[0]) -> instantiateDeviceId = 0
    //     cudaSetDevice(0); cudaGraphLaunch(graph[0], stream[0]) -> launchStreamDeviceId = 0
    //     0 == 0 -> normal path -> OK

    // End cuda graph capture
    for (int i=0; i<args->nGpus; i++) {
#ifdef __HIP_PLATFORM_AMD__
      CUDACHECK(cudaSetDevice(args->gpus[i]));
#endif
      CUDACHECK(cudaStreamEndCapture(args->streams[i], graphs.data()+i));
    }
    // Instantiate cuda graph
    for (int i=0; i<args->nGpus; i++) {
#ifdef __HIP_PLATFORM_AMD__
      CUDACHECK(cudaSetDevice(args->gpus[i]));
#endif
      CUDACHECK(cudaGraphInstantiate(graphExec.data()+i, graphs[i], NULL, NULL, 0));
    }
    // Resync CPU, restart timing, launch cuda graph
    Barrier(args);
    tim.reset();
    for (int l=0; l<cudaGraphLaunches; l++) {
      for (int i=0; i<args->nGpus; i++) {
#ifdef __HIP_PLATFORM_AMD__
        CUDACHECK(cudaSetDevice(args->gpus[i]));
#endif
        CUDACHECK(cudaGraphLaunch(graphExec[i], args->streams[i]));
      }
    }
  }
#endif

  double cputimeSec = blocking_coll == 3 ? collOnlySec : tim.elapsed();
  cputimeSec = rccl_tests_devtime::normalizeElapsedPerIter(cputimeSec, iters, agg_iters);
  timing_diag::stamp(drec.enqueued);
  TESTCHECK(completeColl(args));
  timing_diag::stamp(drec.complete);

  // Exclude per-iteration result processing from the reported time.
  double deltaSec = blocking_coll == 3 ? collOnlySec : tim.elapsed();
  deltaSec = rccl_tests_devtime::normalizeElapsedPerIter(deltaSec, iters, agg_iters);
  deltaSec = rccl_tests_devtime::applyCudaGraphLaunchesScale(deltaSec, cudaGraphLaunches);
  drec.hostPerOpUs = deltaSec*1e6;
  drec.gpuPerOpUs = drec.leadinUs = -1;
  if (timer_mode == 3) drec.leadinUs = (drec.timerStart - leadinStart)*1e-3;
  // completeColl skips the stream sync in blocking mode with a single aggregated iteration.
  if ((gpuTimer || record) && blocking_coll && agg_iters <= 1)
    TESTCHECK(testStreamSynchronize(args->nGpus, args->streams, args->comms));
  if (gpuTimer) {
    // Local per-GPU event time per measured op; slowest local GPU, like the host timer.
    double gpuSec = 0, leadSec = 0;
    for (int i = 0; i < args->nGpus; i++) {
      float ms = 0, lms = 0;
      CUDACHECK(cudaEventElapsedTime(&ms, tEv[3*i+1], tEv[3*i+2]));
      if (timer_mode == 2) CUDACHECK(cudaEventElapsedTime(&lms, tEv[3*i], tEv[3*i+1]));
      gpuSec = std::max(gpuSec, ms*1e-3);
      leadSec = std::max(leadSec, lms*1e-3);
      for (int e = 0; e < 3; e++) CUDACHECK(cudaEventDestroy(tEv[3*i+e]));
    }
    deltaSec = rccl_tests_devtime::normalizeElapsedPerIter(gpuSec, iters, agg_iters);
    drec.gpuPerOpUs = deltaSec*1e6;
    if (timer_mode == 2) drec.leadinUs = leadSec*1e6;
  }

  if (record) {
    TESTCHECK(getElapsedTimes(args, iters, agg_iters));
    TESTCHECK(destroyEvents(args, iters));
  }

  if (!deviceOnly) Allreduce(args, &deltaSec, average);

  bool skipMetricRow = false;

  if (deviceOnly) {
    // The reported metric is the in-kernel wall_clock64 device latency
    // (per iteration, max across ranks), measured by the collective's hook.
    // Note: the datacheck loop below re-inits buffers and re-runs the PRODUCTION
    // kernel via startColl before CheckData, so it validates the production path,
    // not the timed kernel (whose output is overwritten first). By default the
    // *TimedKernel bodies call the same __device__ collective functions as the
    // production kernels, so collective correctness is covered; only the timing-only
    // loop/skip/stamp wrapper around them is not exercised by that datacheck.
    // deviceTime() leaves this negative when the timing hook produced no
    // measurement -- the timed kernel never ran (non-GIN impl, unsupported op/type,
    // count == 0, or loop < 1). Reporting that as the metric would divide by zero in
    // getBw (0.00 us / inf GB/s), and the DEVTIME_CHECK below would validate a stale
    // buffer -- the warmup/production result (false pass), or raw init scratch under
    // -w 0 (false fail) -- for a kernel that never executed. So WARN once and skip
    // the metric for this row rather than emit a bogus metric or a misleading check
    // verdict; datacheck still runs below.
    // -H 1: zero recvbuff first so the check below observes the timed kernel's
    // writes rather than the warmup's identical output already sitting there.
    if (devtimeCheck && datacheck) {
      for (int i = 0; i < args->nGpus; i++) {
        CUDACHECK(cudaSetDevice(args->gpus[i]));
        CUDACHECK(cudaMemset(args->recvbuffs[i], 0, args->expectedBytes));
      }
    }
    double deviceDeltaSec = -1.0;
    TESTCHECK(args->collTest->deviceTime(args, type, op, root, in_place, &deviceDeltaSec));
    if (deviceDeltaSec <= 0.0) {
      if (args->proc == 0 && args->thread == 0) {
        fprintf(stderr, "# WARN --device_timing=2: no in-kernel device-time "
                        "measurement for this size (timed kernel did not run: non-GIN impl, "
                        "unsupported op/type, count==0, or loop<1); skipping row "
                        "(size %ld bytes)\n", args->expectedBytes);
      }
      skipMetricRow = true;
    } else {
      deltaSec = deviceDeltaSec;
      cputimeSec = deviceDeltaSec;

      // Opt-in validation of the TIMED path itself (--devtime_check=1).
      // Reached only when the timed kernel actually ran (deviceDeltaSec > 0 above), so
      // recvbuff holds the timed kernel's output -- not a stale warmup/production
      // buffer. The hook just ran skip+loop back-to-back collectives into recvbuff;
      // each iteration is a full deterministic collective over the unchanged sendbuff,
      // so the final recvbuff equals `expected` from initData. Validate it HERE -- the
      // only point the timed kernel's output is live, before the datacheck loop below
      // re-inits buffers and overwrites it with the production path. Needs datacheck on
      // (that is what populates `expected`). Combines wrong-element counts across
      // threads/ranks so any rank's mismatch fails the run.
      if (devtimeCheck && datacheck) {
        int64_t timedWrong = 0;
        TESTCHECK(CheckData(args, type, op, root, in_place, &timedWrong));
        long long timedWrong1 = timedWrong;
        Allreduce(args, &timedWrong1, /*sum*/4);
        if (timedWrong1) {
          fprintf(stderr, "\nERROR: --devtime_check: timed-kernel output datacheck "
                          "failed with %lld wrong elements (size %ld bytes)\n",
                          timedWrong1, args->expectedBytes);
          return testInternalError;
        }
      }
    }
  }

#if HIP_VERSION >= 50221310
  if (cudaGraphLaunches >= 1 && !deviceOnly) {
    //destroy cuda graph
    for (int i=0; i<args->nGpus; i++) {
#ifdef __HIP_PLATFORM_AMD__
      CUDACHECK(cudaSetDevice(args->gpus[i]));
#endif
      CUDACHECK(cudaGraphExecDestroy(graphExec[i]));
      CUDACHECK(cudaGraphDestroy(graphs[i]));
    }
  }
#endif

  // Host-timed path can also yield zero elapsed (timer resolution, fast
  // collectives, or platform quirks). getBw divides by sec; skip the metric for
  // this row rather than SIGFPE or emit inf GB/s -- same rationale as the
  // --device_timing=2 guard. Datacheck still runs below.
  if (!skipMetricRow && rccl_tests_devtime::shouldSkipBenchTimeRow(deltaSec)) {
    if (args->proc == 0 && args->thread == 0) {
      fprintf(stderr, "# WARN: zero or negative elapsed time (deltaSec=%g); "
                      "skipping row (size %ld bytes)\n", deltaSec, args->expectedBytes);
    }
    skipMetricRow = true;
  }

  double algBw = 0.0, busBw = 0.0;
  if (!skipMetricRow) {
    args->collTest->getBw(count, wordSize(type), deltaSec, &algBw, &busBw, args->nProcs*args->nThreads*args->nGpus);
  } else if (in_place == 0) {
    writeBenchMarkLineNullBody();
  }

  Barrier(args);

  int64_t wrongElts = 0;
  static thread_local int rep = 0;
  rep++;
  for (int c = 0; c < datacheck; c++) {
      // Initialize sendbuffs, recvbuffs and expected
      TESTCHECK(args->collTest->initData(args, type, op, root, rep, in_place));

#if HIP_VERSION >= 50221310
      if (cudaGraphLaunches >= 1) {
        // Begin cuda graph capture for data check
        for (int i=0; i<args->nGpus; i++) {
          CUDACHECK(cudaStreamBeginCapture(args->streams[i], args->nThreads > 1 ? cudaStreamCaptureModeThreadLocal : cudaStreamCaptureModeGlobal));
        }
      }
#endif

      //test validation in single itertion, should ideally be included into the multi-iteration run
      TESTCHECK(startColl(args, type, op, root, in_place, 0));

#if HIP_VERSION >= 50221310
      if (cudaGraphLaunches >= 1) {
        // End cuda graph capture
        for (int i=0; i<args->nGpus; i++) {
#ifdef __HIP_PLATFORM_AMD__
          CUDACHECK(cudaSetDevice(args->gpus[i]));
#endif
          CUDACHECK(cudaStreamEndCapture(args->streams[i], graphs.data()+i));
        }
        // Instantiate cuda graph
        for (int i=0; i<args->nGpus; i++) {
#ifdef __HIP_PLATFORM_AMD__
          CUDACHECK(cudaSetDevice(args->gpus[i]));
#endif
          CUDACHECK(cudaGraphInstantiate(graphExec.data()+i, graphs[i], NULL, NULL, 0));
        }
        // Launch cuda graph
        for (int i=0; i<args->nGpus; i++) {
#ifdef __HIP_PLATFORM_AMD__
          CUDACHECK(cudaSetDevice(args->gpus[i]));
#endif
          CUDACHECK(cudaGraphLaunch(graphExec[i], args->streams[i]));
        }
      }
#endif

      TESTCHECK(completeColl(args));

#if HIP_VERSION >= 50221310
      if (cudaGraphLaunches >= 1) {
        //destroy cuda graph
        for (int i=0; i<args->nGpus; i++) {
#ifdef __HIP_PLATFORM_AMD__
          CUDACHECK(cudaSetDevice(args->gpus[i]));
#endif
          CUDACHECK(cudaGraphExecDestroy(graphExec[i]));
          CUDACHECK(cudaGraphDestroy(graphs[i]));
        }
      }
#endif

      TESTCHECK(CheckData(args, type, op, root, in_place, &wrongElts));

      //aggregate delta from all threads and procs
      long long wrongElts1 = wrongElts;
      //if (wrongElts) fprintf(stderr, "\nERROR: Data corruption : rank %d size %ld wrongElts %ld\n", args->proc, args->expectedBytes, wrongElts);
      Allreduce(args, &wrongElts1, /*sum*/4);
      wrongElts = wrongElts1;
      if (wrongElts) break;
  }

  double timeUsec = 0.0;
  if (!skipMetricRow) {
    // Device-impl kernels (-D != 0, e.g. AllGather/AllToAll GIN-SDMA -D 3) report
    // wall/kernel time in deltaSec; cputimeSec is host-side and misleading there.
    // Suppress the cputime column label for every deviceImpl != 0 collective.
    int useCputimeCol = report_cputime && (deviceImpl == 0);
    timeUsec = (useCputimeCol ? cputimeSec : deltaSec)*1.0E6;
    writeBenchmarkLineBody(timeUsec, algBw, busBw, args->reportErrors, wrongElts, useCputimeCol, report_timestamps, in_place==0);

    auto largestMessageSize = std::max(args->sendBytes, args->expectedBytes);
    if (args->reporter) {
      if (args->reportErrors) {
        args->reporter->addResult((args->nThreads * args->nGpus), args->nProcs, args->totalProcs, largestMessageSize, in_place, timeUsec, algBw, busBw, wrongElts);
      } else {
        args->reporter->addResult((args->nThreads * args->nGpus), args->nProcs, args->totalProcs, largestMessageSize, in_place, timeUsec, algBw, busBw);
      }
    }
  }

  if (timing_diag::enabled()) {
    static thread_local int dcall = 0;
    drec.call = dcall++;
    drec.thread = args->thread;
    drec.gpu = args->gpus[0];
    drec.inPlace = in_place;
    drec.bytes = std::max(args->sendBytes, args->expectedBytes);
    drec.iters = iters*agg_iters;
    drec.timerMode = timer_mode;
    drec.reportedUs = skipMetricRow ? -1 : timeUsec;  // the value printed for this row
    timing_diag::push(drec);
  }

  if (!skipMetricRow && record && args->ms) {
    // Extract max-across-GPUs per iteration (convert ms to seconds)
    double* iterTimes = (double*)calloc(iters, sizeof(double));
    for (int iter = 0; iter < iters; iter++) {
      double maxSec = 0;
      for (int i = 0; i < args->nGpus; i++) {
        double sec = (double)args->ms[i * iters + iter] * 1e-3;
        if (sec > maxSec) maxSec = sec;
      }
      iterTimes[iter] = maxSec;
    }

    double* allProcessTimes = NULL;
    int nProcessRows = args->totalProcs;
    if (nProcessRows > 1) {
      if (is_main_thread)
        allProcessTimes = (double*)malloc(nProcessRows * iters * sizeof(double));
    }
    GatherProcessMaxIterTimes(args, iterTimes, iters, allProcessTimes);
    if (allProcessTimes && nProcessRows > 1)
      ReduceProcessMaxIterTimes(iterTimes, allProcessTimes, nProcessRows, iters);

    if (rccl_tests_devtime::shouldComputeIterStats(iters, per_iter_skip)) {
      const int summaryIters = iters - per_iter_skip;
      struct IterStats stats;
      computeIterStats(iterTimes + per_iter_skip, summaryIters, &stats);
      writePerIterReport(&stats, iterTimes, iters, per_iter_skip, in_place==0, allProcessTimes, nProcessRows);
    }

    if (in_place && report_timestamps) writeTimestamp();

    free(allProcessTimes);
    free(iterTimes);
    free(args->ms);
  }

  if (!skipMetricRow) {
    args->bw[0] += busBw;
    args->bw_count[0]++;
  }

  // Mode 1 (augment): print an extra device-only line alongside the normal
  // graph/hipEvent numbers above. Mode 2 already reported device time as THE
  // metric before getBw, so no extra line here.
  if (in_place == 0 && devTimeMode == 1) {
    TESTCHECK(args->collTest->deviceTime(args, type, op, root, in_place, nullptr));
  }
  return testSuccess;
}

void setupArgs(size_t size, ncclDataType_t type, struct threadArgs* args) {
  int nranks = args->nProcs*args->nGpus*args->nThreads;
  size_t count, sendCount, recvCount, paramCount, sendInplaceOffset, recvInplaceOffset;

  count = size / wordSize(type);
  args->collTest->getCollByteCount(&sendCount, &recvCount, &paramCount, &sendInplaceOffset, &recvInplaceOffset, (size_t)count, wordSize(type), (size_t)nranks);

  args->nbytes = paramCount * wordSize(type);
  args->sendBytes = sendCount * wordSize(type);
  args->expectedBytes = recvCount * wordSize(type);
  args->sendInplaceOffset = sendInplaceOffset * wordSize(type);
  args->recvInplaceOffset = recvInplaceOffset * wordSize(type);
}

testResult_t TimeTest(struct threadArgs* args, ncclDataType_t type, const char* typeName, ncclRedOp_t op, const char* opName, int root) {
  // Sync to avoid first-call timeout
  Barrier(args);

  // Add forced misalignment
  for (int i = 0; i < args->nGpus; i++) {
    args->sendbuffs[i] = (char*)args->sendbuffs[i] + unalign * wordSize(type);
    args->recvbuffs[i] = (char*)args->recvbuffs[i] + unalign * wordSize(type);
  }

  // Warm-up for all sizes (using a stepfactor of 2)
  for (size_t size = args->minbytes; size <= args->maxbytes; size = size * 2) {
    setupArgs(size, type, args);
    TESTCHECK(bindLayoutForSize(args, size, type));
#if HIP_VERSION >= 50221310
    std::vector<cudaGraph_t> graphs(args->nGpus);
    std::vector<cudaGraphExec_t> graphExec(args->nGpus);
    if (cudaGraphLaunches >= 1) {
      // Begin cuda graph capture
      for (int i=0; i<args->nGpus; i++) {
        // Thread local mode is needed for:
        // - Multi-thread mode: where graph capture and instantiation can happen concurrently across threads
        // - P2P pre-connect: when there is no warm-up, P2P pre-connect is done during graph capture.
        //   Since pre-connect calls cudaMalloc, we cannot use global capture mode
        CUDACHECK(cudaStreamBeginCapture(args->streams[i], cudaStreamCaptureModeThreadLocal));
      }
    }
#endif
    for (int iter = 0; iter < warmup_iters; iter++) {
      TESTCHECK(startColl(args, type, op, root, 0, iter));
    }

#if HIP_VERSION >= 50221310
    if (cudaGraphLaunches >= 1) {
      // End cuda graph capture
      for (int i=0; i<args->nGpus; i++) {
#ifdef __HIP_PLATFORM_AMD__
        CUDACHECK(cudaSetDevice(args->gpus[i]));
#endif
        CUDACHECK(cudaStreamEndCapture(args->streams[i], graphs.data()+i));
      }
      // Instantiate cuda graph
      for (int i=0; i<args->nGpus; i++) {
#ifdef __HIP_PLATFORM_AMD__
        CUDACHECK(cudaSetDevice(args->gpus[i]));
#endif
        CUDACHECK(cudaGraphInstantiate(graphExec.data()+i, graphs[i], NULL, NULL, 0));
      }
      // Resync CPU, restart timing, launch cuda graph
      Barrier(args);
      for (int l=0; l<cudaGraphLaunches; l++) {
        for (int i=0; i<args->nGpus; i++) {
#ifdef __HIP_PLATFORM_AMD__
          CUDACHECK(cudaSetDevice(args->gpus[i]));
#endif
          CUDACHECK(cudaGraphLaunch(graphExec[i], args->streams[i]));
        }
      }
    }
#endif

    TESTCHECK(completeColl(args));

#if HIP_VERSION >= 50221310
    if (cudaGraphLaunches >= 1) {
      //destroy cuda graph
      for (int i=0; i<args->nGpus; i++) {
#ifdef __HIP_PLATFORM_AMD__
        CUDACHECK(cudaSetDevice(args->gpus[i]));
#endif
        CUDACHECK(cudaGraphExecDestroy(graphExec[i]));
        CUDACHECK(cudaGraphDestroy(graphs[i]));
      }
    }
#endif
  }

  // Benchmark
  long repeat = run_cycles;
  size_t iter = 0;

  do {
    if (run_cycles > 1) PRINT("# Testing %lu cycle.\n", iter+1);
    if (args->reporter) {
      args->reporter->setParameters(iter, args->collTest->name, typeName, opName);
    }
    for (size_t size = args->minbytes; size<=args->maxbytes; size = ((args->stepfactor > 1) ? size*args->stepfactor : size+args->stepbytes)) {
      setupArgs(size, type, args);
      TESTCHECK(bindLayoutForSize(args, size, type));
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
      args->devtimeAugmentLine[0] = '\0';
#endif
      writeBenchmarkLinePreamble(std::max(args->sendBytes, args->expectedBytes), args->nbytes / wordSize(type), typeName, opName, root);
      if (enable_out_of_place) {
        TESTCHECK(BenchTime(args, type, op, root, 0));
        usleep(delay_inout_place);
      }
      if (enable_in_place) {
        // In-place uses the recv allocation as the single buffer. Reduce-scatter's
        // input is the send size, so that pass has to run on the send allocation.
        const bool inplaceUsesSend = bufferLayout != kLayoutDefault && args->sendBytes > args->expectedBytes;
        std::vector<void*> savedRecv;
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
        std::vector<void*> savedRecvReg;
#endif
        if (inplaceUsesSend) {
          savedRecv.resize(args->nGpus);
          for (int i = 0; i < args->nGpus; i++) {
            savedRecv[i] = args->recvbuffs[i];
            args->recvbuffs[i] = args->sendbuffs[i];
          }
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
          // The device path passes the window, not the raw pointer.
          if (args->recvRegHandles && args->sendRegHandles) {
            savedRecvReg.resize(args->nGpus);
            for (int i = 0; i < args->nGpus; i++) {
              savedRecvReg[i] = args->recvRegHandles[i];
              args->recvRegHandles[i] = args->sendRegHandles[i];
            }
          }
#endif
        }
        TESTCHECK(BenchTime(args, type, op, root, 1));
        if (inplaceUsesSend) {
          for (int i = 0; i < args->nGpus; i++) args->recvbuffs[i] = savedRecv[i];
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
          for (int i = 0; i < (int)savedRecvReg.size(); i++) args->recvRegHandles[i] = savedRecvReg[i];
#endif
        }
      }
      if(output_algo_proto_channels) {
        if (deviceImpl != 0) {
          // -D != 0 launches the test's own device kernel (e.g. GIN-SDMA) and
          // never calls the host collective, so the getCollImplInfo/
          // getAlgoProtoChannels reporters below describe a dispatch that did
          // not run. When the collective wires getDeviceImplInfo it fills both
          // columns for this message size: algo = T-<movement pattern> (T-DIRECT/
          // T-SAG/T-RING; the "T-" prefix marks a rccl-Test device kernel and the
          // -D value is in the command line), proto = transport (GIN/LSA/LL/...).
          // The neutral default (T-DEV / DEV) stands for collectives without a
          // tiered device kernel.
          char devAlgo[16];
          snprintf(devAlgo, sizeof(devAlgo), "%s", "T-DEV");
          char devProto[16];
          snprintf(devProto, sizeof(devProto), "DEV");
          if (args->collTest->getDeviceImplInfo) {
            const int nRanks = args->nProcs * args->nThreads * args->nGpus;
            int lsaSize = nRanks;
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
            if (args->devComms) lsaSize = (int)args->devComms[0].lsaSize;
#endif
            TESTCHECK(args->collTest->getDeviceImplInfo(deviceImpl, args->nbytes / wordSize(type), type,
                                                        nRanks, lsaSize, devAlgo, devProto));
          }
          PRINT("  %8s  %8s  %10s", devAlgo, devProto, "N/A");
        } else if(args->collTest->getAlgoProtoChannels) {
          int algo, proto, nchannels;
          const char* algoName = NULL;
          const char* protoName = NULL;
          bool haveInfo = false;
          // Preferred reporter: reports the backend actually dispatched (CE / DDA /
          // symmetric / kernel), op/buffer/graph aware. It already covers the
          // symmetric case for every symmetric-capable collective, so getSymkInfo
          // is only a fallback for older librccl that lacks this symbol.
          if (rcclTestsGetCollImplInfo && args->collTest->getCollImplInfo) {
            int graphCapturing = (cudaGraphLaunches >= 1) ? 1 : 0;
            if (args->collTest->getCollImplInfo(args->comms[0], args->nbytes / wordSize(type), type, op,
                                                args->sendbuffs[0], args->recvbuffs[0], graphCapturing,
                                                &algo, &proto, &nchannels) == testSuccess) {
              haveInfo = true;
            }
          }
          // Fallback symk reporter for older librccl without rcclGetCollImplInfo.
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
          if (!haveInfo && test_ncclVersion >= NCCL_VERSION(2,28,0) && local_register == SYMMETRIC_REGISTER && ctaPolicy != NCCL_CTA_POLICY_ZERO && rcclTestsGetSymkInfo) {
            if (args->collTest->getSymkInfo) {
              TESTCHECK(args->collTest->getSymkInfo(args->comms[0], args->nbytes / wordSize(type), type, op, &algo, &proto, &nchannels));
              haveInfo = true;
            }
          }
#endif
          if (!haveInfo) {
            TESTCHECK(args->collTest->getAlgoProtoChannels(args->comms[0], args->nbytes / wordSize(type), type, &algo, &proto, &nchannels));
          }
          if (rcclTestsGetAlgoName && rcclTestsGetProtocolName) {
            NCCLCHECK(rcclTestsGetAlgoName(algo, &algoName));
            NCCLCHECK(rcclTestsGetProtocolName(proto, &protoName));
            PRINT("  %8s  %8s  %10d", algoName, protoName, nchannels);
          } else {
            PRINT("  %8s  %8s  %10s", "N/A", "N/A", "N/A");
          }
        } else {
          PRINT("  %8s  %8s  %10s","N/A", "N/A", "N/A");
        }
      }
      writeBenchmarkLineTerminator(iters, "");
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,7)
      if (args->devtimeAugmentLine[0] != '\0') {
        PRINT("%s", args->devtimeAugmentLine);
        args->devtimeAugmentLine[0] = '\0';
      }
#endif
    }
    --repeat;
    ++iter;
  } while(repeat != 0);

  // Revert forced misalignment
  for (int i = 0; i < args->nGpus; i++) {
    args->sendbuffs[i] = (char*)args->sendbuffs[i] - unalign * wordSize(type);
    args->recvbuffs[i] = (char*)args->recvbuffs[i] - unalign * wordSize(type);
  }
  return testSuccess;
}

static void getGPUMemoryInfo(int64_t* ptotalGpuMem, int64_t* pfreeGpuMem) {
  size_t freeGpuMem, totalGpuMem = 0;
  cudaMemGetInfo(&freeGpuMem, &totalGpuMem);
  if (ptotalGpuMem != nullptr) *ptotalGpuMem = totalGpuMem;
  if (pfreeGpuMem != nullptr) *pfreeGpuMem = freeGpuMem;
}

// ============================================================
// Network Counter Collection – thin wrappers around collector.h API.
// The full implementation lives in collector.cu / collector.h
// ============================================================

static bool DiscoverRdmaNics(NetworkCounterContext& ctx) {
  std::vector<std::string> ib_hca = NetCounterParseIbHcaList();
  if (!ib_hca.empty()) {
    for (const auto& ib : ib_hca) {
      ctx.ib_names.push_back(ib);
      ctx.nic_names.push_back(NetCounterFindNicForIbDevice(ib));
    }
    return true;
  }
  const char* hca = getenv("NCCL_IB_HCA");
  if (hca && hca[0] != '\0') {
    fprintf(stderr, "# Warning: NCCL_IB_HCA=%s selects no IB device, disabling net counter collection\n", hca);
    return false;
  }
  std::vector<std::string> all_nics;
  NetCounterGetNetworkInterfaces(all_nics);
  for (const auto& nic : all_nics) {
    std::string ib = NetCounterFindIbDeviceForNic(nic);
    if (ib.empty()) continue;
    ctx.nic_names.push_back(nic);
    ctx.ib_names.push_back(ib);
  }
  if (ctx.nic_names.empty()) {
    fprintf(stderr,
            "# Warning: no RDMA-capable NICs found, disabling net counter collection\n");
    return false;
  }
  return true;
}

// Use the most common NIC type's table (a tie goes to the first NCCL_IB_HCA
// device). Discovered devices of another known type (e.g. a frontend NIC) are
// skipped; an explicit NCCL_IB_HCA list is kept.
static NicType SelectNicType(NetworkCounterContext& ctx, bool& mixed, std::vector<std::string>& skipped) {
  std::vector<NicType> types;
  for (const auto& ib : ctx.ib_names) { types.push_back(NetCounterDetectNicType(ib)); }
  const char* hca = getenv("NCCL_IB_HCA");
  bool explicit_list = hca && hca[0] != '\0';
  NicType nic_type = NetCounterDominantNicType(types, mixed, explicit_list);
  std::vector<bool> keep = NetCounterKeepDevices(types, nic_type, explicit_list);
  std::vector<std::string> nics, ibs;
  for (size_t i = 0; i < types.size(); i++) {
    if (!keep[i]) {
      skipped.push_back(ctx.ib_names[i] + "(" + NicTypeStr(types[i]) + ")");
      continue;
    }
    nics.push_back(ctx.nic_names[i]);
    ibs.push_back(ctx.ib_names[i]);
  }
  if (!skipped.empty()) { mixed = false; }
  ctx.nic_names = nics;
  ctx.ib_names = ibs;
  return nic_type;
}

NetworkCounterContext NetCounterCollectBefore(struct threadArgs* args) {
  NetworkCounterContext ctx;
  ctx.enabled = NetCounterIsEnabled();
  if (!ctx.enabled) { return ctx; }

  // Only localRank 0, thread 0 collects for the entire node.
  bool is_node_lead = (args->localRank == 0 && args->thread == 0);
  if (!is_node_lead) {
    ctx.enabled = false;
    return ctx;
  }

  ctx.nGpus = args->nGpus;
  ctx.nranks = args->nProcs * args->nThreads * args->nGpus;
  ctx.base_rank = args->proc * args->nThreads * args->nGpus;

  if (!DiscoverRdmaNics(ctx)) {
    ctx.enabled = false;
    return ctx;
  }

  bool mixed = false;
  std::vector<std::string> skipped;
  NicType nic_type = SelectNicType(ctx, mixed, skipped);
  ctx.selected_counters = NetCounterGetCounterList(nic_type);

  size_t ndevs = ctx.nic_names.size();
  ctx.snapshots_before.resize(ndevs);
  for (size_t i = 0; i < ndevs; i++) {
    ctx.snapshots_before[i] =
        NetCounterCollectSnapshot(ctx.nic_names[i], ctx.ib_names[i],
                                  ctx.selected_counters);
  }

  char hostname[256] = {0};
  gethostname(hostname, sizeof(hostname));
  printf("# Network counter collection enabled (RCCL_TESTS_NET_COUNTER_ENABLE=1)\n");
  const char* ib_hca_env = getenv("NCCL_IB_HCA");
  if (ib_hca_env && strlen(ib_hca_env) > 0) {
    printf("# Device list from NCCL_IB_HCA\n");
  }
  printf("# Node %s: lead rank %d collecting %zu device(s):",
         hostname, ctx.base_rank, ndevs);
  for (size_t i = 0; i < ndevs; i++) {
    if (!ctx.ib_names[i].empty()) {
      printf(" %s(%s)", ctx.ib_names[i].c_str(), ctx.nic_names[i].c_str());
    } else {
      printf(" %s", ctx.nic_names[i].c_str());
    }
  }
  printf("\n");
  printf("# NIC type: %s\n", mixed ? "MIXED" : NicTypeStr(nic_type));
  if (!skipped.empty()) {
    printf("# Skipped (other NIC type):");
    for (const auto& s : skipped) { printf(" %s", s.c_str()); }
    printf("\n");
  }
  printf("# Counters (%zu):", ctx.selected_counters.size());
  for (const auto& d : ctx.selected_counters) { printf(" %s", d.name.c_str()); }
  printf("\n");
  fflush(stdout);

  return ctx;
}

void NetCounterCollectAfterAndPrint(struct threadArgs* args,
                                    const NetworkCounterContext& ctx) {
  if (!ctx.enabled) { return; }

  size_t ndevs = ctx.nic_names.size();
  std::vector<NetworkCounterSnapshot> after(ndevs);
  for (size_t i = 0; i < ndevs; i++) {
    after[i] = NetCounterCollectSnapshot(ctx.nic_names[i], ctx.ib_names[i],
                                         ctx.selected_counters);
  }

  NetCounterPrintTable(ctx.nic_names, ctx.snapshots_before, after,
                       ctx.base_rank, ctx.selected_counters);
}

// ============================================================

#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
/* Create the DevComms the selected device implementation asks for: comm i gets
 * devComms[i*testMaxDevComms + k] for requirement k. *nDevComms is 0 when the
 * implementation skipped on this communicator. */
static testResult_t createTestDevComms(ncclComm_t* comms, int nComms, ncclDevComm* devComms, int* nDevComms) {
  ncclDevCommRequirements reqs[testMaxDevComms];
  int nReqs = 1;
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,29,0)
  if (test_ncclVersion < NCCL_VERSION(2,29,0)) {
    fprintf(stderr,
      "Incompatible NCCL versions. nccl-tests was compiled with NCCL %d, but is running with NCCL %d. "
      "The %d Device API is not compatible with versions before 2.29.\n",
      NCCL_VERSION_CODE, test_ncclVersion, NCCL_VERSION_CODE);
    return testInvalidUsage;
  }
  for (int k = 0; k < testMaxDevComms; k++) reqs[k] = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  testResult_t multi = testNotImplemented;
  if (ncclTestEngine.getMultiDevCommRequirements) {
    multi = ncclTestEngine.getMultiDevCommRequirements(deviceImpl, reqs, &nReqs, comms[0]);
    if (multi != testSuccess && multi != testNotImplemented) return multi;
    if (multi == testSuccess && (nReqs < 0 || nReqs > testMaxDevComms)) return testInternalError;
  }
  if (multi == testNotImplemented) {
    nReqs = 1;
    reqs[0] = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    if (!ncclTestEngine.getDevCommRequirements) {
      fprintf(stderr, "Device implementation %d is not supported by this test\n", deviceImpl);
      return testNotImplemented;
    }
    TESTCHECK(ncclTestEngine.getDevCommRequirements(deviceImpl, &reqs[0], comms[0]));
  }
#else
  if (test_ncclVersion >= NCCL_VERSION(2,29,0)) {
    fprintf(stderr, "Incompatible NCCL versions. nccl-tests was compiled with NCCL 2.28, but is running with NCCL %d. "
      "The 2.28 Device API is not compatible with later versions.\n", test_ncclVersion);
    return testInvalidUsage;
  }
  reqs[0] = {};
  if (!ncclTestEngine.getDevCommRequirements ||
      !ncclTestEngine.getDevCommRequirements(deviceImpl, &reqs[0])) {
    fprintf(stderr, "Device implementation %d is not supported by this test\n", deviceImpl);
    return testNotImplemented;
  }
#endif

  for (int k = 0; k < nReqs; k++) {
    NCCLCHECK(ncclGroupStart());
    for (int i = 0; i < nComms; i++) {
      NCCLCHECK(ncclDevCommCreate(comms[i], &reqs[k], devComms + i*testMaxDevComms + k));
    }
    NCCLCHECK(ncclGroupEnd());
  }
  *nDevComms = nReqs;
  return testSuccess;
}

static testResult_t destroyTestDevComms(ncclComm_t* comms, int nComms, ncclDevComm* devComms, int nDevComms) {
  for (int i = 0; i < nComms; i++) {
    for (int k = nDevComms - 1; k >= 0; k--) {
      NCCLCHECK(ncclDevCommDestroy(comms[i], devComms + i*testMaxDevComms + k));
    }
  }
  return testSuccess;
}
#endif

testResult_t threadRunTests(struct threadArgs* args) {
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
  if (deviceImpl && args->nDevComms == 0) return testSuccess;
#endif
  //  capture the free memory before
  int64_t* totalGpuFreeMem = (int64_t*)calloc(args->nGpus*2, sizeof(int64_t));
  for (int g = 0; g < args->nGpus; ++g) {
    CUDACHECK(cudaSetDevice(args->gpus[g]));
    getGPUMemoryInfo(nullptr, &totalGpuFreeMem[g]);
  }
  // Inside the -M window: the lead-in's connections are shared with the tested collective, so excluding them
  // would hide part of its footprint. Before the network counters, so setup traffic is not counted.
  if ((timer_mode == 2 || timer_mode == 3) && leadinBufs.empty()) TESTCHECK(setupLeadIn(args));

  // Set device to the first of our GPUs. If we don't do that, some operations
  // will be done on the current GPU (by default : 0) and if the GPUs are in
  // exclusive mode those operations will fail.
  CUDACHECK(cudaSetDevice(args->gpus[0]));
  NetworkCounterContext netCtx = NetCounterCollectBefore(args);
  TESTCHECK(ncclTestEngine.runTest(args, ncclroot, (ncclDataType_t)nccltype, test_typenames[nccltype], (ncclRedOp_t)ncclop, test_opnames[ncclop]));
  NetCounterCollectAfterAndPrint(args, netCtx);

  // Capture the memory used by the GPUs
  for (int g = 0; g < args->nGpus; ++g) {
    CUDACHECK(cudaSetDevice(args->gpus[g]));
    getGPUMemoryInfo(nullptr, &totalGpuFreeMem[g + args->nGpus]);
    *args->devMemUsed = std::max(*args->devMemUsed, totalGpuFreeMem[g] - totalGpuFreeMem[g + args->nGpus]);
  }
  free(totalGpuFreeMem);
  // Release the lead-in scratch before the comms are destroyed.
  for (int i = 0; i < (int)leadinBufs.size(); i++) {
    CUDACHECK(cudaSetDevice(args->gpus[i]));
    CUDACHECK(cudaFree(leadinBufs[i]));
  }
  leadinBufs.clear();
  return testSuccess;
}

testResult_t threadInit(struct threadArgs* args) {
  int nranks =  args->nProcs*args->nThreads*args->nGpus;

  //set main thread again
  is_main_thread = (is_main_proc && args->thread == 0) ? 1 : 0;

  jsonIdentifyWriter(is_main_thread);

  // Capture GPU memory before initializing the NCCL communicators
  int64_t* initFreeGpuMem = (int64_t*)calloc(args->nGpus*3, sizeof(int64_t));
  for (int g = 0; g < args->nGpus; ++g) {
    CUDACHECK(cudaSetDevice(args->gpus[g]));
    getGPUMemoryInfo(nullptr, &initFreeGpuMem[g]);
  }

  int firstRank = args->proc*args->nThreads*args->nGpus + args->thread*args->nGpus;
  TESTCHECK(initComms(args->comms, args->nGpus, firstRank, nranks, args->gpus, args->ncclId));

  /* Allocate buffers for each GPU (parallel_init: each thread allocates its own) */
  size_t sendBytes, recvBytes;
  ncclTestEngine.getBuffSize(&sendBytes, &recvBytes, (size_t)args->maxbytes, (size_t)nranks);
  NCCLCHECK(ncclGroupStart());
  for (int i = 0; i < args->nGpus; i++) {
    CUDACHECK(cudaSetDevice(args->gpus[i]));
    if (bufferLayout != kLayoutDefault) {
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
      void** sendReg = &args->sendRegHandles[i];
      void** recvReg = &args->recvRegHandles[i];
      void** biasReg = &args->biasRegHandles[i];
#else
      void** sendReg = nullptr;
      void** recvReg = nullptr;
      void** biasReg = nullptr;
#endif
      TESTCHECK(allocLayoutGpu(args->comms[i],
                               args->sendbuffs + i, args->recvbuffs + i, args->expected + i,
                               test_bias ? args->bias + i : NULL, sendReg, recvReg, biasReg, nranks));
    } else {
      TESTCHECK(AllocateBuffs(args->sendbuffs + i, sendBytes, args->recvbuffs + i, recvBytes, args->expected + i,
                              (size_t)args->maxbytes, test_bias ? args->bias + i : NULL));
    }
  }
  NCCLCHECK(ncclGroupEnd());

  // Capture the memory used by the GPUs after initializing the NCCL communicators
  for (int g = 0; g < args->nGpus; ++g) {
    CUDACHECK(cudaSetDevice(args->gpus[g]));
    getGPUMemoryInfo(nullptr, &initFreeGpuMem[g + args->nGpus]);
    *args->initGpuMem = std::max(*args->initGpuMem, initFreeGpuMem[g] - initFreeGpuMem[g + args->nGpus]);
  }

#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
  if (bufferLayout == kLayoutDefault) {
  NCCLCHECK(ncclGroupStart());
  for (int i=0; i<args->nGpus; i++) {
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,27,0)
    if (test_ncclVersion >= NCCL_VERSION(2,27,0) && (local_register == SYMMETRIC_REGISTER)) {
      NCCLCHECK(ncclCommWindowRegister(args->comms[i], args->sendbuffs[i], args->maxbytes, (ncclWindow_t*)&args->sendRegHandles[i], NCCL_WIN_COLL_SYMMETRIC));
      NCCLCHECK(ncclCommWindowRegister(args->comms[i], args->recvbuffs[i], args->maxbytes, (ncclWindow_t*)&args->recvRegHandles[i], NCCL_WIN_COLL_SYMMETRIC));
    } else
#endif
    {
      if (local_register) NCCLCHECK(ncclCommRegister(args->comms[i], args->sendbuffs[i], args->maxbytes, &args->sendRegHandles[i]));
      if (local_register) NCCLCHECK(ncclCommRegister(args->comms[i], args->recvbuffs[i], args->maxbytes, &args->recvRegHandles[i]));
      if (local_register && test_bias) NCCLCHECK(ncclCommRegister(args->comms[i], args->bias[i], args->maxbytes, &args->biasRegHandles[i]));
    }
  }
  NCCLCHECK(ncclGroupEnd());
  }
#endif
  // Capture memory used by test buffers
  for (int g = 0; g < args->nGpus; ++g) {
    CUDACHECK(cudaSetDevice(args->gpus[g]));
    getGPUMemoryInfo(nullptr, &initFreeGpuMem[g + args->nGpus*2]);
    *args->bufferMemory = std::max(*args->bufferMemory, initFreeGpuMem[g + args->nGpus] - initFreeGpuMem[g + args->nGpus*2]);
  }
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
  /* Create device communicators based on test-specific requirements */
  args->nDevComms = 0;
  if (deviceImpl) {
    TESTCHECK(createTestDevComms(args->comms, args->nGpus, args->devComms, &args->nDevComms));
  }
  // Capture memory used by test buffers
  int64_t deviceCommMaxMem = 0;
  for (int g = 0; g < args->nGpus; ++g) {
    CUDACHECK(cudaSetDevice(args->gpus[g]));
    int64_t freeGpuMem;
    getGPUMemoryInfo(nullptr, &freeGpuMem);
    deviceCommMaxMem = std::max(deviceCommMaxMem, initFreeGpuMem[g + args->nGpus*2] - freeGpuMem);
  }
  *args->initGpuMem += deviceCommMaxMem;
#endif
  free(initFreeGpuMem);

  TESTCHECK(threadRunTests(args));

  // Symmetric GIN teardown: stream sync, devCommDestroy, then comm destroy
  // (ncclDevrFinalize drains windows), then ncclMemFree. Skip explicit
  // SYMMETRIC_REGISTER window deregister — it races cuMemAddressFree on MI455.
  TESTCHECK(testStreamSynchronize(args->nGpus, args->streams, args->comms));
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
  if (deviceImpl) {
    TESTCHECK(destroyTestDevComms(args->comms, args->nGpus, args->devComms, args->nDevComms));
  }
#endif
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
  TESTCHECK(deregisterTestWindows(args->comms, args->sendRegHandles, args->recvRegHandles,
                                  args->biasRegHandles, args->nGpus));
#endif
  TESTCHECK(destroyTestComms(args->comms, args->nGpus));
  TESTCHECK(freeTestDeviceBuffers(args->sendbuffs, args->recvbuffs, args->bias, args->expected,
                                  args->nGpus));

  return testSuccess;
}

static void threadLauncher(struct testThread* thread) {
  thread->ret = thread->func(&thread->args);
}
testResult_t threadLaunch(struct testThread* thread) {
  thread->thread = std::thread(threadLauncher, thread);
  return testSuccess;
}

testResult_t AllocateBuffs(void **sendbuff, size_t sendBytes, void **recvbuff, size_t recvBytes, void **expected, size_t nbytes, void **bias) {
  // Layout buffers are allocated per size by allocLayoutGpu.
  if (bufferLayout != kLayoutDefault) return testInvalidUsage;
  nbytes += 8*unalign; // pad with size of max datatype in case all datatypes selected; applies to all memory_type branches
  if(enable_rotating_tensor) {
    recvBytes = recvBytes + cache_bytes;
    nbytes = nbytes + cache_bytes;
  }
  if (memorytype == ncclFine) {
    if(HIP_VERSION >= 50700000) {
      CUDACHECK(hipExtMallocWithFlags(sendbuff, nbytes, hipDeviceMallocUncached));
      CUDACHECK(hipExtMallocWithFlags(recvbuff, nbytes, hipDeviceMallocUncached));
      if (bias) CUDACHECK(hipExtMallocWithFlags(bias, nbytes, hipDeviceMallocUncached));
      if (datacheck) CUDACHECK(hipExtMallocWithFlags(expected, recvBytes, hipDeviceMallocUncached));
    }
    else {
      CUDACHECK(hipExtMallocWithFlags(sendbuff, nbytes, hipDeviceMallocFinegrained));
      CUDACHECK(hipExtMallocWithFlags(recvbuff, nbytes, hipDeviceMallocFinegrained));
      if (bias) CUDACHECK(hipExtMallocWithFlags(bias, nbytes, hipDeviceMallocFinegrained));
      if (datacheck) CUDACHECK(hipExtMallocWithFlags(expected, recvBytes, hipDeviceMallocFinegrained));
    }
  }
  else if (memorytype == ncclHost) {
    CUDACHECK(hipHostMalloc(sendbuff, nbytes));
    CUDACHECK(hipHostMalloc(recvbuff, nbytes));
    if (bias) CUDACHECK(hipHostMalloc(bias, nbytes));
    if (datacheck) CUDACHECK(hipHostMalloc(expected, recvBytes));
  }
  else if (memorytype == ncclManaged) {
    CUDACHECK(cudaMallocManaged(sendbuff, nbytes));
    CUDACHECK(cudaMallocManaged(recvbuff, nbytes));
    if (bias) CUDACHECK(cudaMallocManaged(bias, nbytes));
    if (datacheck) CUDACHECK(cudaMallocManaged(expected, recvBytes));
#if 0
    CUDACHECK(cudaMemset(*sendbuff, 0, nbytes));
    CUDACHECK(cudaMemset(*recvbuff, 0, nbytes));
    if (datacheck) CUDACHECK(cudaMemset(*expected, 0, recvBytes));
#endif
  }
  else {
#if USE_NCCL_MEM_ALLOC
    NCCLCHECK(ncclMemAlloc(sendbuff, nbytes));
    NCCLCHECK(ncclMemAlloc(recvbuff, nbytes));
    if (bias) NCCLCHECK(ncclMemAlloc(bias, nbytes));
    if (datacheck) NCCLCHECK(ncclMemAlloc(expected, recvBytes));
#else
    CUDACHECK(cudaMalloc(sendbuff, nbytes));
    CUDACHECK(cudaMalloc(recvbuff, nbytes));
    if (bias) CUDACHECK(cudaMalloc(bias, nbytes));
    if (datacheck) CUDACHECK(cudaMalloc(expected, recvBytes));
#endif
  }
  // Zero payloads run faster on some hardware, so no timed buffer may stay zero:
  // recvbuff is the in-place source and initData fills only the first rotation slot.
  // Zero data runs faster, so fill every rotation slot: recvbuff is the
  // in-place source and initData fills only the first slot.
  CUDACHECK(hipMemset(*sendbuff, 1, nbytes));
  CUDACHECK(hipMemset(*recvbuff, 2, nbytes));
  if (bias) CUDACHECK(hipMemset(*bias, 1, nbytes));
  if (datacheck) CUDACHECK(hipMemset(*expected, 1, recvBytes));
  return testSuccess;
}

testResult_t run(); // Main function

#ifdef MPI_SUPPORT
// The first GPU run() will give this process, from the local rank the launcher exports,
// or -1 when no launcher variable is set. Launcher-specific names come before
// SLURM_LOCALID, which is also set (to 0) in the batch step that runs mpirun.
static int launcherFirstDevice() {
  if (numDevices <= 0) return -1;
  const char* device = getenv("NCCL_TESTS_DEVICE");
  if (device) return atoi(device) % numDevices;
  for (const char* name : {"OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID", "PALS_LOCAL_RANKID", "SLURM_LOCALID"}) {
    const char* v = getenv(name);
    if (v && v[0]) return (atoi(v) * nThreads * nGpus) % numDevices;
  }
  return -1;
}
#endif

int main(int argc, char* argv[], char **envp) {
  // Make sure everyline is flushed so that we see the progress of the test
  ncclTestSetlinebuf(stdout);
  const char* slash = strrchr(argv[0], '/');
  const char* backslash = strrchr(argv[0], '\\');
  const char* sep = nullptr;
  if (slash && backslash) {
    sep = slash > backslash ? slash : backslash;
  } else if (slash) {
    sep = slash;
  } else {
    sep = backslash;
  }
  programName = sep ? sep + 1 : argv[0];

  #if NCCL_VERSION_CODE >= NCCL_VERSION(2,4,0)
    ncclGetVersion(&test_ncclVersion);
  #else
    test_ncclVersion = NCCL_VERSION_CODE;
  #endif
  //printf("# nccl-tests version %s NCCL_VERSION_CODE=%d ncclGetVersion=%d\n", NCCL_TESTS_VERSION, NCCL_VERSION_CODE, test_ncclVersion);
  #if NCCL_VERSION_CODE >= NCCL_VERSION(2,0,0)
    test_opnum = 4;
    test_typenum = 9;
    if (NCCL_VERSION_CODE >= NCCL_VERSION(2,10,0) && test_ncclVersion >= NCCL_VERSION(2,10,0)) {
      test_opnum++; // ncclAvg
    }
    if (NCCL_VERSION_CODE >= NCCL_VERSION(2,11,0) && test_ncclVersion >= NCCL_VERSION(2,11,0)) {
      test_opnum++; // PreMulSum
    }
    #if defined(RCCL_BFLOAT16)
    if (NCCL_VERSION_CODE >= NCCL_VERSION(2,10,0) && test_ncclVersion >= NCCL_VERSION(2,10,0)) {
      test_typenum++; // bfloat16
    }
    #endif
    #if defined(RCCL_FLOAT8)
    if (NCCL_VERSION_CODE >= NCCL_VERSION(2,10,0) && test_ncclVersion >= NCCL_VERSION(2,10,0)) {
      test_typenum += 2; // fp8 e4m3,e5m2
    }
    #endif
  #endif
  loadRcclSyms();
  // Parse args
  double parsed;
  int longindex;
  char *output_file = nullptr;

  static struct option longopts[] = {
    {"nthreads", required_argument, 0, 't'},
    {"ngpus", required_argument, 0, 'g'},
    {"minbytes", required_argument, 0, 'b'},
    {"maxbytes", required_argument, 0, 'e'},
    {"stepbytes", required_argument, 0, 'i'},
    {"stepfactor", required_argument, 0, 'f'},
    {"iters", required_argument, 0, 'n'},
    {"agg_iters", required_argument, 0, 'm'},
    {"warmup_iters", required_argument, 0, 'w'},
    {"run_cycles", required_argument, 0, 'N'},
    {"parallel_init", required_argument, 0, 'p'},
    {"check", required_argument, 0, 'c'},
    {"op", required_argument, 0, 'o'},
    {"datatype", required_argument, 0, 'd'},
    {"root", required_argument, 0, 'r'},
    {"blocking", required_argument, 0, 'z'},
    {"stream_null", required_argument, 0, 'y'},
    {"timeout", required_argument, 0, 'T'},
    {"cudagraph", required_argument, 0, 'G'},
    {"report_cputime", required_argument, 0, 'C'},
    {"report_timestamps", required_argument, 0, 'S'},
    {"output_file", required_argument, 0, 'J'},
    {"average", required_argument, 0, 'a'},
    {"local_register", required_argument, 0, 'R'},
    {"cta_policy", required_argument, 0, 'x'},
    {"device_implementation", required_argument, 0, 'D'},
    {"device_cta_count", required_argument, 0, 'V'},
    {"memory", required_argument, 0, 'M'},
    {"memory_report", required_argument, 0, 'M'},                   // Backward-compatible RCCL alias
    {"unalign", required_argument, 0, 'u'},
    {"memory_type", required_argument, 0, 'Y'},                     //RCCL
    {"cumask", required_argument, 0, 'U'},                          //RCCL
    {"out_of_place", required_argument, 0, 'O'},                    //RCCL
    {"delay_inout_place", required_argument, 0, 'q'},               //RCCL
    {"cache_flush", required_argument, 0, 'F'},                     //RCCL
    {"rotating_tensor", required_argument, 0, 'E'},                 //RCCL
    {"rccl_output_format", required_argument, 0, 'Z'},              //RCCL
    {"rccl_output_file", required_argument, 0, 'X'},                //RCCL (output file for Reporter class)
    {"output_algo_proto_channels", required_argument, 0, 'A'},      //RCCL (changed from M)
    {"per_iter_timing", required_argument, 0, 'I'},
    {"per_iter_skip", required_argument, 0, 'K'},
    {"device_timing", required_argument, 0, 'B'},
    {"devtime_loop", required_argument, 0, 'L'},
    {"devtime_skip", required_argument, 0, 'P'},
    {"devtime_loop_mid", required_argument, 0, 'W'},
    {"devtime_loop_large", required_argument, 0, 'Q'},
    {"devtime_skip_mid", required_argument, 0, 'j'},
    {"devtime_skip_large", required_argument, 0, 'k'},
    {"devtime_check", required_argument, 0, 'H'},
    {"gin_resource_sharing", required_argument, 0, 1000},
    {"buffer_layout", required_argument, 0, 256},
    {"nsegments", required_argument, 0, 257},
    {"host_segments", required_argument, 0, 258},
    {"timer", required_argument, 0, 1001},
    {"help", no_argument, 0, 'h'},
    {}
  };

  while(1) {
    int c;
    c = getopt_long(argc, argv, "t:g:b:e:i:f:n:m:w:N:p:I:K:c:o:d:r:z:y:T:hG:C:a:R:x:D:V:J:S:M:u:Y:U:O:q:F:E:Z:X:A:B:L:P:W:Q:H:j:k:", longopts, &longindex);

    if (c == -1)
      break;

    switch(c) {
      case 't':
        nThreads = strtol(optarg, NULL, 0);
        break;
      case 'g':
        nGpus = strtol(optarg, NULL, 0);
        break;
      case 'b':
        parsed = parsesize(optarg);
        if (parsed < 0) {
          fprintf(stderr, "invalid size specified for 'minbytes'\n");
          return -1;
        }
        minBytes = (size_t)parsed;
        break;
      case 'e':
        parsed = parsesize(optarg);
        if (parsed < 0) {
          fprintf(stderr, "invalid size specified for 'maxbytes'\n");
          return -1;
        }
        maxBytes = (size_t)parsed;
        break;
      case 'i':
        parsed = parsesize(optarg);
        if (parsed < 0) {
          fprintf(stderr, "invalid size specified for 'stepBytes'\n");
          return -1;
        }
        stepBytes = (size_t)parsed;
        break;
      case 'f':
        stepFactor = strtol(optarg, NULL, 0);
        break;
      case 'n':
        iters = (int)strtol(optarg, NULL, 0);
        break;
      case 'm':
#if NCCL_MAJOR > 2 || (NCCL_MAJOR >= 2 && NCCL_MINOR >= 2)
        agg_iters = (int)strtol(optarg, NULL, 0);
#else
        fprintf(stderr, "Option -m not supported before NCCL 2.2. Ignoring\n");
#endif
        break;
      case 'w':
        warmup_iters = (int)strtol(optarg, NULL, 0);
        break;
      case 'N':
        run_cycles = (int)strtol(optarg, NULL, 0);
        break;
      case 'p':
        parallel_init = (int)strtol(optarg, NULL, 0);
        break;
      case 'c':
        datacheck = (int)strtol(optarg, NULL, 0);
        break;
      case 'o':
        ncclop = ncclstringtoop(optarg);
        break;
      case 'd':
        nccltype = ncclstringtotype(optarg);
        break;
      case 'r':
        ncclroot = ncclstringtoroot(optarg);
        break;
      case 'z':
        blocking_coll = strtol(optarg, NULL, 0);
        break;
      case 'y':
        streamnull = strtol(optarg, NULL, 0);
        break;
      case 'T':
        timeout = strtol(optarg, NULL, 0);
        break;
      case 'G':
#if (NCCL_MAJOR > 2 || (NCCL_MAJOR >= 2 && NCCL_MINOR >= 9)) && HIP_VERSION >= 50221310
        cudaGraphLaunches = strtol(optarg, NULL, 0);
#else
        printf("Option -G (HIP graph) not supported before NCCL 2.9 + ROCm 5.2 Ignoring\n");
#endif
        break;
      case 'C':
        report_cputime = strtol(optarg, NULL, 0);
        break;
      case 'J':
        output_file = strdup(optarg);
        break;
      case 'S':
        report_timestamps = strtol(optarg, NULL, 0);
        break;
      case 'a':
        average = (int)strtol(optarg, NULL, 0);
        break;
      case 'R':
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
        local_register = (int)strtol(optarg, NULL, 0);
        if (local_register == SYMMETRIC_REGISTER && test_ncclVersion < NCCL_VERSION(2,27,0)) {
          printf("Option -R 2 (symmetric) is not supported before NCCL 2.27. Defaulting to local registration\n");
          local_register = LOCAL_REGISTER;
        }
#else
        printf("Option -R (register) is not supported before NCCL 2.19. Ignoring\n");
#endif
        break;
      case 'Y':
        memorytype = ncclstringtomtype(optarg);
        break;
      case 'U':
        {
          int nmasks = 0;
          char *mask = strtok(optarg, ",");
          while (mask != NULL && nmasks < 4) {
            cumask[nmasks++] = strtol(mask, NULL, 16);
            mask = strtok(NULL, ",");
          };
        }
	break;
      case 'O':
        enable_out_of_place = strtol(optarg, NULL, 0);
        enable_in_place = enable_out_of_place ? 0 : 1;
        break;
      case 'q':
        delay_inout_place = (int)strtol(optarg, NULL, 10);
      	break;
      case 'F':
        enable_cache_flush = strtol(optarg, NULL, 0);
        if (enable_cache_flush > 0) {
          hipDeviceProp_t deviceProps;
          CHECK_HIP_ERROR(hipGetDeviceProperties(&deviceProps, 0));
          gpu_block3 = deviceProps.multiProcessorCount * 60;
        }
        break;
      case 'E':
        enable_rotating_tensor = strtol(optarg, NULL, 0);
        break;
      case 'Z':
        rccl_output_format = optarg;
        break;
      case 'X':
        rccl_output_file = optarg;
        break;
      case 'A':
        output_algo_proto_channels = strtol(optarg, NULL, 0);
        break;
      case 'M':
        memory_report = (int)strtol(optarg, NULL, 0);
        break;
      case 'I':
        per_iter_timing = (int)strtol(optarg, NULL, 0);
        break;
      case 'K':
        per_iter_skip = (int)strtol(optarg, NULL, 0);
        break;
      case 'x':
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,27,0)
        ctaPolicy = (int)strtol(optarg, NULL, 0);
        if (ctaPolicy > 1 && test_ncclVersion < NCCL_VERSION(2,28,0)) {
          printf("Option -x (cta_policy) %d is not supported before NCCL 2.28. Ignoring\n", ctaPolicy);
          ctaPolicy = -1;
        }
#else
        printf("Option -x (cta_policy) is not supported before NCCL 2.27. Ignoring\n");
#endif
        break;
      case 'D':
        if (test_ncclVersion >= NCCL_VERSION(2,28,0)) {
          deviceImpl = (int)strtol(optarg, NULL, 0);
        } else {
          fprintf(stderr, "Option -D (device implementation) requires NCCL >= 2.28.0\n");
          return -1;
        }
        break;
      case 'V':
        if (test_ncclVersion >= NCCL_VERSION(2,28,0)) {
          deviceCtaCount = (int)strtol(optarg, NULL, 0);
          if (deviceCtaCount <= 0 || deviceCtaCount > 128) {
            fprintf(stderr, "device_cta_count (-V) must be positive and less than 128, got %d. "
                    "Using default value 16.\n", deviceCtaCount);
            deviceCtaCount = 16;
          }
        } else {
          fprintf(stderr, "Option -V (device CTA count) requires NCCL >= 2.28.0\n");
          return -1;
        }
        break;
      case 'B':
        deviceTimingMode = (int)strtol(optarg, NULL, 0);
        if (deviceTimingMode < 0 || deviceTimingMode > 2) {
          fprintf(stderr, "device_timing (-B) must be 0 (off), 1 (augment), or 2 (device-only), got %d\n",
                  deviceTimingMode);
          return -1;
        }
        break;
      case 1000:
        ginResourceSharingMode = (int)strtol(optarg, NULL, 0);
        if (ginResourceSharingMode < 0 || ginResourceSharingMode > 2) {
          fprintf(stderr, "gin_resource_sharing must be 0 (thread), 1 (CTA), or 2 (device), got %d\n",
                  ginResourceSharingMode);
          return -1;
        }
        break;
      case 1001: {
        char* end = nullptr;
        long t = strtol(optarg, &end, 0);
        if (end == optarg || *end || t < 0 || t > 3) {
          fprintf(stderr, "timer must be 0 (host, default), 1 (GPU events), 2 (GPU events + all-reduce lead-in) or "
                          "3 (host + all-reduce lead-in), got '%s'\n", optarg);
          return -1;
        }
        timer_mode = (int)t;
        break;
      }
      case 'L':
        devtimeLoop = (int)strtol(optarg, NULL, 0);
        break;
      case 'P':
        devtimeSkip = (int)strtol(optarg, NULL, 0);
        break;
      case 'W':
        devtimeLoopMid = (int)strtol(optarg, NULL, 0);
        break;
      case 'Q':
        devtimeLoopLarge = (int)strtol(optarg, NULL, 0);
        break;
      case 'j':
        devtimeSkipMid = (int)strtol(optarg, NULL, 0);
        break;
      case 'k':
        devtimeSkipLarge = (int)strtol(optarg, NULL, 0);
        break;
      case 'H':
        devtimeCheck = (int)strtol(optarg, NULL, 0);
        break;
      case 'u':
        unalign = (int)strtol(optarg, NULL, 0);
        break;
      case 256:
        if (strcmp(optarg, "default") == 0) bufferLayout = kLayoutDefault;
        else if (strcmp(optarg, "multiseg") == 0) bufferLayout = kLayoutMultiseg;
        else if (strcmp(optarg, "elastic") == 0) bufferLayout = kLayoutElastic;
        else {
          fprintf(stderr, "invalid --buffer_layout '%s' (default, multiseg, elastic)\n", optarg);
          return -1;
        }
        break;
      case 257:
        vmmSegments = (int)strtol(optarg, NULL, 0);
        vmmSegmentsSet = 1;
        break;
      case 258:
        hostSegments = (int)strtol(optarg, NULL, 0);
        hostSegmentsSet = 1;
        break;
      case 'h':
      default:
        if (c != 'h') printf("invalid option '%c'\n", c);
        printf("USAGE: %s \n\t"
            "[-t,--nthreads <num threads>] \n\t"
            "[-g,--ngpus <gpus per thread>] \n\t"
            "[-b,--minbytes <min size in bytes>] \n\t"
            "[-e,--maxbytes <max size in bytes>] \n\t"
            "[-i,--stepbytes <increment size>] \n\t"
            "[-f,--stepfactor <increment factor>] \n\t"
            "[-n,--iters <iteration count>] \n\t"
            "[-m,--agg_iters <aggregated iteration count>] \n\t"
            "[-w,--warmup_iters <warmup iteration count>] \n\t"
            "[-N,--run_cycles <cycle count> run & print each cycle (default: 1; 0=infinite)] \n\t"
            "[-p,--parallel_init <0/1>] \n\t"
            "[-c,--check <check iteration count>] \n\t"
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,11,0)
            "[-o,--op <sum/prod/min/max/avg/mulsum/all>] \n\t"
#elif NCCL_VERSION_CODE >= NCCL_VERSION(2,10,0)
            "[-o,--op <sum/prod/min/max/avg/all>] \n\t"
#else
            "[-o,--op <sum/prod/min/max/all>] \n\t"
#endif
            "[-d,--datatype <nccltype/all>] \n\t"
            "[-r,--root <root/all>] \n\t"
            "[-z,--blocking <0/1/2/3> 1=barrier after each inner iter (-m), 2=no barrier, 3=wait and barrier after each outer iter (-n)] \n\t"
            "[-y,--stream_null <0/1>] \n\t"
            "[-T,--timeout <time in seconds>] \n\t"
            "[-G,--cudagraph <num graph launches>] \n\t"
            "[-C,--report_cputime <0/1>] \n\t"
            "[-S,--report_timestamps <0/1> report timestamps (default 0)] \n\t"
            "[-J,--output_file <file> write output to filepath, if accessible. Infer type from suffix (only json supported presently.)] \n\t"
            "[-a,--average <0/1/2/3> report average iteration time <0=RANK0/1=AVG/2=MIN/3=MAX>] \n\t"
            "[-R,--local_register <0/1/2> enable local (1) or symmetric (2) buffer registration on send/recv buffers (default: disable (0))] \n\t"
            "[-x,--cta_policy <0/1/2> set CTA policy (NCCL_CTA_POLICY_DEFAULT (0), NCCL_CTA_POLICY_EFFICIENCY (1), NCCL_CTA_POLICY_ZERO (2)) (default: do not set)] \n\t"
            "[-D,--device_implementation <implementation number> enable device implementation (default: 0, use NCCL implementation; requires -R 2 if > 0)] \n\t"
            "[-V,--device_cta_count <number> set number of CTAs for device implementation (default: 16)] \n\t"
            "[-M,--memory <0/1> enable memory usage report (default: 0)] \n\t"
            "[-u,--unalign <index of first element> Misalign source and destination buffers (default: 0)] \n\t"
            "[-Y,--memory_type <coarse/fine/host/managed>] \n\t"                                                    //RCCL
            "[-U,--cumask <d0,d1,d2,d3>] \n\t"                                                                      //RCCL
            "[-O,--out_of_place <0/1>] \n\t"                                                                        //RCCL
            "[-q,--delay_inout_place <delay between out-of-place and in-place in microseconds>] \n\t"               //RCCL
            "[-F,--cache_flush <number of iterations between instruction cache flush>] \n\t"                        //RCCL
            "[-E,--rotating_tensor <0/1>] \n\t"                                                                     //RCCL
            "[-Z,--rccl_output_format <output format <csv|json>] \n\t"                                              //RCCL
            "[-X,--rccl_output_file <file> RCCL Reporter output file for csv/json (used with -Z)] \n\t"             //RCCL
            "[-A,--output_algo_proto_channels <0/1> enable algorithm/protocol/channels output (default: 0)] \n\t"   //RCCL
            "[-I,--per_iter_timing <0/1> per-iteration HIP event timing\n\t"
            "    (best with -z 0, -z 2, or -z 3; with -z 1 includes barrier wait;\n\t"
            "    i_p99 uses nearest-rank percentile and may equal i_max\n\t"
            "    with <100 samples) (default: 0)] \n\t"
            "[-K,--per_iter_skip <count> exclude leading samples from -I summary stats (default: 0)] \n\t"
            "[--timer <0/1/2/3> 0=host timer, 1=GPU events around the measured batch,\n\t"
            "    2=GPU events after an untimed small all-reduce lead-in on the same stream,\n\t"
            "    3=host timer after that lead-in completes (recommended: excludes barrier exit skew)\n\t"
            "    (with -z 1, 1 and 2 include the per-iteration barrier wait) (default: 0)] \n\t"
            "[-B,--device_timing <0/1/2> in-kernel device timing: 0=off, 1=augment (extra line), 2=device-only metric (default: 0)] \n\t"
            "[-L,--devtime_loop <count> timed-kernel loop iterations (default: 10)] \n\t"
            "[-P,--devtime_skip <count> timed-kernel warmup skip iterations (default: 10)] \n\t"
            "[-W,--devtime_loop_mid <count> loop at per-peer >= 8 MiB (0=use -L; default: 0)] \n\t"
            "[-Q,--devtime_loop_large <count> loop at per-peer >= 64 MiB (0=use tier below; default: 0)] \n\t"
            "[-j,--devtime_skip_mid <count> skip at mid tier (-1=min(-P,2); default: -1)] \n\t"
            "[-k,--devtime_skip_large <count> skip at large tier (-1=min(-P,1); default: -1)] \n\t"
            "[-H,--devtime_check <0/1> validate timed-kernel output before datacheck (default: 0)] \n\t"
            "[--gin_resource_sharing <0/1/2> GIN tester ncclGin resource-sharing mode: 0=thread (exclusive-QP, drops SQ lock), 1=CTA, 2=device (default: 0). all_gather ignores this and stays GPU-locked (multi-CTA poster); alltoall -D 5 applies it to the network DevComm only] \n\t"
            "[--buffer_layout <default/multiseg/elastic> send/recv layout (default: default)] \n\t"
            "[--nsegments <count> segments for multiseg/elastic (default: 2)] \n\t"
            "[--host_segments <count> trailing host segments for elastic (default: 1)] \n\t"
            "[-h,--help]\n",
          programName);
        return 0;
    }
  }

  if (bufferLayout == kLayoutDefault) {
    if (vmmSegmentsSet || hostSegmentsSet) {
      fprintf(stderr, "--nsegments and --host_segments require --buffer_layout multiseg or elastic\n");
      return -1;
    }
  } else {
    if (memorytype != ncclCoarse) {
      fprintf(stderr, "--buffer_layout requires the default coarse memory type\n");
      return -1;
    }
    if (enable_rotating_tensor) {
      fprintf(stderr, "--buffer_layout does not support -E; layout buffers are sized to each message\n");
      return -1;
    }
    if (!vmmSegmentsSet) vmmSegments = 2;
    if (vmmSegments < 2) {
      fprintf(stderr, "--nsegments must be at least 2\n");
      return -1;
    }
    if (bufferLayout == kLayoutMultiseg) {
      if (hostSegmentsSet && hostSegments != 0) {
        fprintf(stderr, "--host_segments is only valid with --buffer_layout elastic\n");
        return -1;
      }
      hostSegments = 0;
    } else {
      if (!hostSegmentsSet) hostSegments = 1;
      if (hostSegments < 1 || hostSegments >= vmmSegments) {
        fprintf(stderr, "elastic --host_segments must be at least 1 and less than --nsegments\n");
        return -1;
      }
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
      if (local_register == LOCAL_REGISTER) {
        fprintf(stderr, "elastic layout does not support -R 1; ncclCommRegister skips a buffer that has "
                        "host-backed segments. Use -R 0 or -R 2\n");
        return -1;
      }
#endif
    }
  }

#if NCCL_VERSION_CODE >= NCCL_VERSION(2,27,0)
  if (output_algo_proto_channels) {
    const bool haveSymk = (rcclTestsGetSymkInfo != NULL);
    const bool haveAlgo = (rcclTestsGetAlgoInfo != NULL && rcclTestsGetAlgoName != NULL && rcclTestsGetProtocolName != NULL);
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
    if (!haveAlgo && !(local_register == SYMMETRIC_REGISTER && haveSymk)) {
      output_algo_proto_channels = 0;
    }
#else
    (void)haveSymk;
    if (!haveAlgo) output_algo_proto_channels = 0;
#endif
  }
#elif NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
  if (output_algo_proto_channels) {
    if (rcclTestsGetAlgoInfo == NULL || rcclTestsGetAlgoName == NULL || rcclTestsGetProtocolName == NULL)
      output_algo_proto_channels = 0;
  }
#endif

  CUDACHECK(cudaGetDeviceCount(&numDevices));
#ifndef MPI_SUPPORT
  if (nGpus > numDevices)
  {
      fprintf(stderr, "[ERROR] The number of requested GPUs (%d) is greater than the number of GPUs available (%d)\n", nGpus, numDevices);
      return testNcclError;
  }
#endif
  if (minBytes > maxBytes) {
    fprintf(stderr, "invalid sizes for 'minbytes' and 'maxbytes': %llu > %llu\n",
           (unsigned long long)minBytes,
           (unsigned long long)maxBytes);
    return -1;
  }
  if (!rccl_output_format.empty()) {
    if (!(rccl_output_format == "csv" || rccl_output_format == "json")) {
      std::cerr << "Invalid --rccl_output_format: " << rccl_output_format << "\n";
      return -1;
    }
  }
  if (deviceImpl > 0 && (local_register != SYMMETRIC_REGISTER)) {
    fprintf(stderr, "device implementation (-D > 0) requires enabling symmetric memory registration (-R 2)\n");
    return -1;
  }
  if (per_iter_timing != 0 && per_iter_timing != 1) {
    fprintf(stderr, "per-iteration timing (-I) only supports 0=off or 1=on. Disabling.\n");
    per_iter_timing = 0;
  }
  if (per_iter_timing && cudaGraphLaunches >= 1) {
    fprintf(stderr, "per-iteration timing (-I) is incompatible with HIP graph mode (-G). Disabling.\n");
    per_iter_timing = 0;
  }
  if (blocking_coll == 3 && cudaGraphLaunches >= 1) {
    fprintf(stderr, "blocking mode (-z 3) is incompatible with HIP graph mode (-G). Disabling.\n");
    blocking_coll = 0;
  }
  if (per_iter_skip < 0 || per_iter_skip >= iters) {
    fprintf(stderr, "per-iteration skip (-K) must be between 0 and %d. Disabling.\n", iters - 1);
    per_iter_skip = 0;
  }
  if (timer_mode && (cudaGraphLaunches >= 1 || blocking_coll == 3 || per_iter_timing || deviceImpl)) {
    fprintf(stderr, "--timer 1/2/3 is incompatible with -G, -z 3, -I and -D. Using the host timer.\n");
    timer_mode = 0;
  }
  if ((timer_mode == 1 || timer_mode == 2) && report_cputime) {
    fprintf(stderr, "--timer 1/2 report GPU time, but -C 1 prints host CPU time. Using the host timer.\n");
    timer_mode = 0;
  }
  if (per_iter_skip && !per_iter_timing) {
    fprintf(stderr, "per-iteration skip (-K) requires per-iteration timing (-I 1). Disabling.\n");
    per_iter_skip = 0;
  }

#ifdef MPI_SUPPORT
  // Open MPI's ROCm support creates HIP queues on the current device in MPI_Init. Left on
  // device 0, every rank's queues land there; on 8x MI350X, adding the device API's SDMA
  // queues oversubscribed device 0, which then stalled for about 1 ms every few ms.
  const int firstDevice = launcherFirstDevice();
  if (firstDevice >= 0) CUDACHECK(cudaSetDevice(firstDevice));
  MPI_Init(&argc, &argv);
#endif

  const output_file_type_t output_file_type = classifyOutputFile(output_file);
  char **output_envp = envp;
#if defined(NCCL_OS_LINUX)
  output_envp = environ;
#endif
  outputFileInit(output_file_type, output_file, argc, argv, output_envp);

  if(output_file) {
    free(output_file);
    output_file = nullptr;
  }

  testResult_t result = run();

  outputFileFinalize(output_file_type);

  TESTCHECK(result);

  return 0;
}

#ifdef MPI_SUPPORT
// parse int for base 2/10/16, will ignore first whitespaces
static bool parseInt(char *s, int *num) {
  char *p = NULL;
  if (!s || !num)
    return false;
  while (*s && isspace(*s)) ++s;
  if (!*s) return false;

  if (ncclTestStrncasecmp(s, "0b", 2) == 0)
    *num = (int)strtoul(s + 2, &p, 2);
  else
    *num = (int)strtoul(s, &p, 0);

  if (p == s)
    return false;
  return true;
}
#endif

testResult_t run() {
  int totalProcs = 1, proc = 0, ncclProcs = 1, ncclProc = 0, color = 0;
  int localRank = 0;
  int localSize = 0;
  char hostname[1024];
  getHostName(hostname, 1024);

  hipDeviceProp_t devProp;
  CUDACHECK(hipGetDeviceProperties(&devProp, 0));
  if (IsArchMatch(devProp.gcnArchName, "gfx942")) {
    PRINT("On gfx942 architecture, using FNUZ FP8 types");
    rccl_float8_useFnuz = true;
  }

#ifdef MPI_SUPPORT
  MPI_Comm_size(MPI_COMM_WORLD, &totalProcs);
  MPI_Comm_rank(MPI_COMM_WORLD, &proc);
  std::vector<uint64_t> hostHashs(totalProcs);
  hostHashs[proc] = getHostHash(hostname);
  MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, hostHashs.data(), sizeof(uint64_t), MPI_BYTE, MPI_COMM_WORLD);
  for (int p=0; p<totalProcs; p++) {
    if (p == proc) break;
    if (hostHashs[p] == hostHashs[proc]) localRank++;
  }

  char *splitMaskEnv = NULL;
  if ((splitMaskEnv = getenv("NCCL_TESTS_SPLIT_MASK"))) {
    color = proc & strtoul(splitMaskEnv, NULL, 16);
  } else if ((splitMaskEnv = getenv("NCCL_TESTS_SPLIT"))) {
    if (
      (ncclTestStrncasecmp(splitMaskEnv, "AND", strlen("AND")) == 0 && parseInt(splitMaskEnv + strlen("AND"), &color)) ||
      (ncclTestStrncasecmp(splitMaskEnv, "&", strlen("&")) == 0 && parseInt(splitMaskEnv + strlen("&"), &color))
    )
        color = proc & color;
    if (
      (ncclTestStrncasecmp(splitMaskEnv, "OR", strlen("OR")) == 0 && parseInt(splitMaskEnv + strlen("OR"), &color)) ||
      (ncclTestStrncasecmp(splitMaskEnv, "|", strlen("|")) == 0 && parseInt(splitMaskEnv + strlen("|"), &color))
    )
        color = proc | color;
    if (
      (ncclTestStrncasecmp(splitMaskEnv, "MOD", strlen("MOD")) == 0 && parseInt(splitMaskEnv + strlen("MOD"), &color)) ||
      (ncclTestStrncasecmp(splitMaskEnv, "%", strlen("%")) == 0 && parseInt(splitMaskEnv + strlen("%"), &color))
    )
        color = proc % color;
    if (
      (ncclTestStrncasecmp(splitMaskEnv, "DIV", strlen("DIV")) == 0 && parseInt(splitMaskEnv + strlen("DIV"), &color)) ||
      (ncclTestStrncasecmp(splitMaskEnv, "/", strlen("/")) == 0 && parseInt(splitMaskEnv + strlen("/"), &color))
    )
        color = proc / color;
  }

  MPI_Comm mpi_comm;
  MPI_Comm_split(MPI_COMM_WORLD, color, proc, &mpi_comm);
  MPI_Comm_size(mpi_comm, &ncclProcs);
  MPI_Comm_rank(mpi_comm, &ncclProc);

  for (int p=0; p<totalProcs; p++) {
    if (hostHashs[p] == hostHashs[proc]) localSize++;
  }
  if (nGpus * localSize > numDevices && numDevices != 1)
  {
      fprintf(stderr, "[ERROR] The number of requested GPUs (%d) is greater than the number of GPUs available (%d) on node (%s)\n", nGpus*localSize, numDevices, hostname);
      return testNcclError;
  }
#endif
  timing_diag::init(proc, totalProcs, localRank, /*allowed=*/cudaGraphLaunches == 0,
                    /*commRanks=*/ncclProcs*nThreads*nGpus);
  timing_diag::begin();
  is_main_thread = is_main_proc = (proc == 0) ? 1 : 0;

  jsonIdentifyWriter(is_main_thread);

  size_t maxMem = ~0;
  testResult_t report_result = writeDeviceReport(&maxMem, localRank, proc, totalProcs, color, hostname, programName);
  if(report_result != testSuccess) {
    return report_result;
  }

  // Reserve 1GiB of memory for each 16GiB installed, but limit to a max of 4GiB
  const size_t GB = (1ULL << 30);
  size_t reserveMem =  std::min(DIVUP(maxMem, 16*GB) * 1*GB, 4*GB);
  // If the program is all_reduce_bias, enable bias
  if (strcmp(programName, "all_reduce_bias_perf") == 0) test_bias = 1;
  // We need sendbuff, recvbuff, expected (when datacheck enabled), bias (when bias enabled), plus 1G for the rest.
  size_t memMaxBytes = (maxMem - reserveMem - 1*GB) / (datacheck ? (test_bias ? 4 : 3) : (test_bias ? 3 : 2));
  if (maxBytes > memMaxBytes) {
    maxBytes = memMaxBytes;
    if (minBytes > maxBytes) minBytes = maxBytes;
    if (proc == 0) printf("#\n# Reducing maxBytes to %ld due to memory limitation\n", maxBytes);
  }

  const char* tlsPsk = getenv(NCCL_TESTS_TLS_PSK_ENV);
  if (tlsPsk) {
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,32,0)
    typedef ncclResult_t (*ncclSetEncryption_t)(const ncclEncryptionConfig_t*);
#ifdef RCCL_TESTS_STATIC_RCCL
    ncclSetEncryption_t setEncryption = ncclSetEncryption;
#else
    // Looked up at run time: a direct reference would keep the binary from loading against
    // an older librccl when it is linked with -z now or run with LD_BIND_NOW.
    ncclSetEncryption_t setEncryption = (ncclSetEncryption_t) dlsym(RTLD_DEFAULT, "ncclSetEncryption");
    if (setEncryption == NULL) {
      fprintf(stderr, NCCL_TESTS_TLS_PSK_ENV " is set, but the RCCL library (%d) has no ncclSetEncryption; 2.32 or newer is required.\n",
        test_ncclVersion);
      return testInvalidUsage;
    }
#endif
    ncclEncryptionConfig_t encryption = NCCL_ENCRYPTION_CONFIG_INITIALIZER;
    encryption.mode = NCCL_ENCRYPTION_MODE_PSK;
    encryption.psk = tlsPsk;
    NCCLCHECK(setEncryption(&encryption));
    // RCCL keeps its own copy of the key. Dropping the variable keeps it out of RCCL's RAS
    // environment report, which collects every NCCL_* entry, and out of child processes.
    unsetenv(NCCL_TESTS_TLS_PSK_ENV);
    if (proc == 0) printf("# Socket encryption: TLS (PSK)\n");
#else
    fprintf(stderr, NCCL_TESTS_TLS_PSK_ENV " is set, but rccl-tests was built against RCCL %d headers; 2.32 or newer is required.\n",
      NCCL_VERSION_CODE);
    return testInvalidUsage;
#endif
  }

  ncclUniqueId ncclId;
  if (ncclProc == 0) {
    NCCLCHECK(ncclGetUniqueId(&ncclId));
  }
#ifdef MPI_SUPPORT
  MPI_Bcast(&ncclId, sizeof(ncclId), MPI_BYTE, 0, mpi_comm);
  MPI_Barrier(MPI_COMM_WORLD); // Ensure Bcast is complete for HCOLL
#endif
  std::vector<int> gpus(nGpus*nThreads);
  std::vector<cudaStream_t> streams(nGpus*nThreads);
  std::vector<void*> sendbuffs(nGpus*nThreads);
  std::vector<void*> recvbuffs(nGpus*nThreads);
  std::vector<void*> bias(nGpus*nThreads);
  std::vector<void*> expected(nGpus*nThreads);
  size_t sendBytes, recvBytes;

  ncclTestEngine.getBuffSize(&sendBytes, &recvBytes, (size_t)maxBytes, (size_t)ncclProcs*nGpus*nThreads);

  char* envstr = getenv("NCCL_TESTS_DEVICE");
  int gpu0 = envstr ? atoi(envstr) : -1;
  for (int i=0; i<nGpus*nThreads; i++) {
    gpus[i] = ((gpu0 != -1 ? gpu0 : localRank*nThreads*nGpus) + i)%numDevices;
    CUDACHECK(cudaSetDevice(gpus[i]));
    if (streamnull) {
      streams[i] = NULL;
    }
    else {
      CUDACHECK(cudaStreamCreateWithFlags(streams.data()+i, cudaStreamNonBlocking));
    }
    int archMajor, archMinor;
    CUDACHECK(cudaDeviceGetAttribute(&archMajor, cudaDevAttrComputeCapabilityMajor, gpus[i]));
    CUDACHECK(cudaDeviceGetAttribute(&archMinor, cudaDevAttrComputeCapabilityMinor, gpus[i]));
    minCudaArch = std::min(minCudaArch, 100*archMajor + 10*archMinor);
  }

#ifdef MPI_SUPPORT
  MPI_Allreduce(MPI_IN_PLACE, &minCudaArch, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
#if defined(RCCL_FLOAT8)
  if (NCCL_VERSION_CODE >= NCCL_VERSION(2,24,0) && test_ncclVersion >= NCCL_VERSION(2,24,0)) {
    if (minCudaArch < 900) { // Filter out fp8 on pre-Hopper hardware
      int n = 0;
      for (int i=0; i < test_typenum; i++) {
        if (!(test_types[i] == ncclFloat8e4m3 || test_types[i] == ncclFloat8e5m2)) {
          test_types[n] = test_types[i];
          test_typenames[n] = test_typenames[i];
          n += 1;
        }
      }
      test_typenum = n;
    }
  }
#endif

  if (bufferLayout != kLayoutDefault) {
    CUDACHECK(cudaSetDevice(gpus[0]));
    TESTCHECK(checkLayoutPlan((size_t)ncclProcs*nGpus*nThreads, maxMem - reserveMem - 1*GB, maxMem,
                              (size_t)nGpus*nThreads*std::max(localSize, 1)));
  }

  //if parallel init is not selected, use main thread to initialize NCCL
  ncclComm_t* comms = (ncclComm_t*)malloc(sizeof(ncclComm_t)*nThreads*nGpus);
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
  std::vector<void*> sendRegHandles(nThreads*nGpus, nullptr);
  std::vector<void*> recvRegHandles(nThreads*nGpus, nullptr);
  std::vector<void*> biasRegHandles(nThreads*nGpus, nullptr);
#endif
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
  std::vector<ncclDevComm> devComms(nThreads*nGpus*testMaxDevComms);
  int nDevComms = 0;
#endif
  std::vector<int64_t> initGpuMem(nThreads, 0);
  std::vector<int64_t> bufferMemory(nThreads, 0);
  if (!parallel_init) {
    // Capture the memory used by the GPUs before initializing the NCCL communicators
    int64_t* initFreeGpuMem = (int64_t*)calloc(nGpus*3, sizeof(int64_t));
    for (int g = 0; g < nGpus; ++g) {
      CUDACHECK(cudaSetDevice(gpus[g]));
      getGPUMemoryInfo(nullptr, &initFreeGpuMem[g]);
    }
    //if parallel init is not selected, use main thread to initialize NCCL
    TESTCHECK(initComms(comms, nGpus*nThreads, ncclProc*nThreads*nGpus, ncclProcs*nThreads*nGpus, gpus.data(), ncclId));

    {
      // Missing symbol: pre-sync librccl; keep previous "just run" behavior.
      const bool cuMemOk = !ncclCuMemRuntimeSupported || ncclCuMemRuntimeSupported();
      if ((local_register == SYMMETRIC_REGISTER || deviceImpl > 0) && !cuMemOk) {
        if (ncclProc == 0) {
          printf("# SKIP: symmetric memory / device API not supported (cuMem runtime disabled)\n");
        }
        for (int i = 0; i < nGpus * nThreads; ++i) {
          NCCLCHECK(ncclCommDestroy(comms[i]));
        }
        free(initFreeGpuMem);
        free(comms);
#ifdef MPI_SUPPORT
        MPI_Barrier(mpi_comm);
        MPI_Comm_free(&mpi_comm);
        MPI_Finalize();
#endif
        cudaDeviceReset();
        return testSuccess;
      }
    }

     // Capture the memory used by the GPUs after initializing the NCCL communicators
     for (int g = 0; g < nGpus; ++g) {
       CUDACHECK(cudaSetDevice(gpus[g]));
       getGPUMemoryInfo(nullptr, &initFreeGpuMem[g + nGpus]);
     }
     for ( size_t t = 0; t < nThreads; ++t) {
       for (int g = 0; g < nGpus; ++g) {
         initGpuMem[t] = std::max(initGpuMem[t], initFreeGpuMem[g] - initFreeGpuMem[g + nGpus]);
       }
     }
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
     NCCLCHECK(ncclGroupStart());
     for (int i=0; i<nGpus*nThreads; i++) {
       CUDACHECK(cudaSetDevice(gpus[i]));
       if (bufferLayout != kLayoutDefault) {
         TESTCHECK(allocLayoutGpu(comms[i],
                                  sendbuffs.data()+i, recvbuffs.data()+i, expected.data()+i,
                                  test_bias ? bias.data()+i : nullptr,
                                  &sendRegHandles[i], &recvRegHandles[i], &biasRegHandles[i],
                                  ncclProcs*nGpus*nThreads));
       } else if(test_bias) {
         TESTCHECK(AllocateBuffs(sendbuffs.data()+i, sendBytes, recvbuffs.data()+i, recvBytes, expected.data()+i, (size_t)maxBytes, bias.data()+i));
       } else {
         TESTCHECK(AllocateBuffs(sendbuffs.data()+i, sendBytes, recvbuffs.data()+i, recvBytes, expected.data()+i, (size_t)maxBytes, NULL));
       }
       if (bufferLayout == kLayoutDefault) {
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,27,0)
       if (test_ncclVersion >= NCCL_VERSION(2,27,0) && (local_register == SYMMETRIC_REGISTER)) {
         NCCLCHECK(ncclCommWindowRegister(comms[i], sendbuffs[i], maxBytes, (ncclWindow_t*)&sendRegHandles[i], NCCL_WIN_COLL_SYMMETRIC));
         NCCLCHECK(ncclCommWindowRegister(comms[i], recvbuffs[i], maxBytes, (ncclWindow_t*)&recvRegHandles[i], NCCL_WIN_COLL_SYMMETRIC));
       } else
#endif
       {
         if (local_register) NCCLCHECK(ncclCommRegister(comms[i], sendbuffs[i], maxBytes, &sendRegHandles[i]));
         if (local_register) NCCLCHECK(ncclCommRegister(comms[i], recvbuffs[i], maxBytes, &recvRegHandles[i]));
         if (local_register && test_bias) NCCLCHECK(ncclCommRegister(comms[i], bias[i], maxBytes, &biasRegHandles[i]));
       }
       }
     }
     NCCLCHECK(ncclGroupEnd());
#endif
     // Capture memory used by after allocating buffers
     for (int g = 0; g < nGpus; ++g) {
       CUDACHECK(cudaSetDevice(gpus[g]));
       getGPUMemoryInfo(nullptr, &initFreeGpuMem[g + nGpus*2]);
     }
     for ( size_t t = 0; t < nThreads; ++t) {
      for (int g = 0; g < nGpus; ++g) {
        bufferMemory[t] = std::max(bufferMemory[t], initFreeGpuMem[g + nGpus] - initFreeGpuMem[g + nGpus*2]);
      }
     }
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
     /* Create device communicators based on test-specific requirements */
     if (deviceImpl) {
       TESTCHECK(createTestDevComms(comms, nGpus * nThreads, devComms.data(), &nDevComms));
     }
     int64_t deviceCommMaxMem = 0;
     for (int g = 0; g < nGpus; ++g) {
       CUDACHECK(cudaSetDevice(gpus[g]));
       int64_t freeGpuMem;
       getGPUMemoryInfo(nullptr, &freeGpuMem);
       deviceCommMaxMem = std::max(deviceCommMaxMem, initFreeGpuMem[g + nGpus*2] - freeGpuMem);
     }
     for ( size_t t = 0; t < nThreads; ++t) {
       initGpuMem[t] += deviceCommMaxMem;
     }
#endif
    free(initFreeGpuMem);
  }

  std::vector<int> errors(nThreads);
  std::vector<double> bw(nThreads);
  std::vector<int64_t> devMemUsed(nThreads);
  std::vector<int> bw_count(nThreads);
  for (int t=0; t<nThreads; t++) {
    bw[t] = 0.0;
    errors[t] = bw_count[t] = 0;
    devMemUsed[t] = std::numeric_limits<int64_t>::min();
  }

  fflush(stdout);

  // RCCL: Call NCCL's refactored header function with RCCL-specific parameters
  writeResultHeader(report_cputime, report_timestamps, enable_out_of_place, enable_in_place, output_algo_proto_channels);

  // RCCL: Initialize Reporter for file output (-Z flag)
  Reporter reporter(rccl_output_file, rccl_output_format);

  std::vector<testThread> threads(nThreads);

  for (int t=nThreads-1; t>=0; t--) {
    threads[t].args.minbytes=minBytes;
    threads[t].args.maxbytes=maxBytes;
    threads[t].args.stepbytes=stepBytes;
    threads[t].args.stepfactor=stepFactor;
    threads[t].args.localRank = localRank;

    threads[t].args.totalProcs = totalProcs;
    threads[t].args.nProcs=ncclProcs;
    threads[t].args.proc=ncclProc;
    threads[t].args.nThreads=nThreads;
    threads[t].args.thread=t;
    threads[t].args.nGpus=nGpus;
    threads[t].args.gpus=gpus.data()+t*nGpus;
    threads[t].args.sendbuffs = sendbuffs.data()+t*nGpus;
    threads[t].args.recvbuffs = recvbuffs.data()+t*nGpus;
    threads[t].args.bias = bias.data()+t*nGpus;
    threads[t].args.expected = expected.data()+t*nGpus;
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
    threads[t].args.devComms = devComms.data()+t*nGpus*testMaxDevComms;
    threads[t].args.nDevComms = nDevComms;
#endif
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
    threads[t].args.sendRegHandles = sendRegHandles.data()+t*nGpus;
    threads[t].args.recvRegHandles = recvRegHandles.data()+t*nGpus;
    threads[t].args.biasRegHandles = biasRegHandles.data()+t*nGpus;
#endif
    threads[t].args.ncclId = ncclId;
    threads[t].args.comms=comms+t*nGpus;
    threads[t].args.streams=streams.data()+t*nGpus;
    threads[t].args.enable_out_of_place=enable_out_of_place;
    threads[t].args.enable_in_place=enable_in_place;
    threads[t].args.enable_cache_flush = enable_cache_flush;
    threads[t].args.enable_rotating_tensor = enable_rotating_tensor;
    threads[t].args.errors=errors.data()+t;
    threads[t].args.bw=bw.data()+t;
    threads[t].args.bw_count=bw_count.data()+t;
    threads[t].args.initGpuMem = initGpuMem.data() + t;
    threads[t].args.bufferMemory = bufferMemory.data() + t;
    threads[t].args.devMemUsed = devMemUsed.data() + t;

    threads[t].args.reportErrors = datacheck;
    threads[t].args.reporter = &reporter;

    threads[t].func = parallel_init ? threadInit : threadRunTests;
    if (t)
      TESTCHECK(threadLaunch(threads.data()+t));
    else
      TESTCHECK(threads[t].func(&threads[t].args));
  }

  // Wait for other threads and accumulate stats and errors
  for (int t=nThreads-1; t>=0; t--) {
    if (t) threads[t].thread.join();
    TESTCHECK(threads[t].ret);
    if (t) {
      errors[0] += errors[t];
      bw[0] += bw[t];
      bw_count[0] += bw_count[t];
      devMemUsed[0] = std::max(devMemUsed[0], devMemUsed[t]);
      initGpuMem[0] = std::max(initGpuMem[0], initGpuMem[t]);
      bufferMemory[0] = std::max(bufferMemory[0], bufferMemory[t]);
    }
  }

  timing_diag::finish();
#ifdef MPI_SUPPORT
  MPI_Allreduce(MPI_IN_PLACE, &errors[0], 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &devMemUsed[0], 1, MPI_INT64_T, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, initGpuMem.data(), 1, MPI_INT64_T, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, bufferMemory.data(), 1, MPI_INT64_T, MPI_MAX, MPI_COMM_WORLD);
#endif

  if (!parallel_init) {
    // Symmetric GIN teardown: stream sync, devCommDestroy, then comm destroy
    // (ncclDevrFinalize drains windows), then ncclMemFree. Skip explicit
    // SYMMETRIC_REGISTER window deregister — it races cuMemAddressFree on MI455.
    TESTCHECK(testStreamSynchronize(nGpus*nThreads, streams.data(), comms));
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
    if (deviceImpl) {
      TESTCHECK(destroyTestDevComms(comms, nGpus*nThreads, devComms.data(), nDevComms));
    }
#endif
#if NCCL_VERSION_CODE >= NCCL_VERSION(2,19,0)
    TESTCHECK(deregisterTestWindows(comms, sendRegHandles.data(), recvRegHandles.data(),
                                    biasRegHandles.data(), nGpus*nThreads));
#endif
    TESTCHECK(destroyTestComms(comms, nGpus*nThreads));
    TESTCHECK(freeTestDeviceBuffers(sendbuffs.data(), recvbuffs.data(), bias.data(), expected.data(),
                                    nGpus*nThreads));
  }
  free(comms);
  envstr = getenv("NCCL_TESTS_MIN_BW");
  double check_avg_bw = envstr ? atof(envstr) : -1;
#if defined(ENABLE_DEVICE_API) && NCCL_VERSION_CODE >= NCCL_VERSION(2,28,0)
  // A device implementation that skipped ran no sizes, so there is no bandwidth to check.
  if (deviceImpl && threads[0].args.nDevComms == 0) check_avg_bw = -1;
#endif
  if (bw_count[0] > 0) {
    bw[0] /= bw_count[0];
  }

  writeResultFooter(errors.data(), bw.data(), check_avg_bw, programName);
  if (memory_report) {
    memInfo_t memInfos[3];
    memInfos[0] = { initGpuMem[0], "Initialization" };
    memInfos[1] = { bufferMemory[0], "User-Allocated" };
    memInfos[2] = { devMemUsed[0], "Collective" };
    writeMemInfo(memInfos, 3);
  }
  finalizeFooter();

#ifdef MPI_SUPPORT
  MPI_Barrier(mpi_comm);   // Synchronize all ranks
  MPI_Comm_free(&mpi_comm);
  MPI_Finalize();
#endif

  reporter.writeFile();
  writeErrors();

#if NCCL_VERSION_CODE >= NCCL_VERSION(2,27,0)
  // cudaDeviceReset after symmetric VMM teardown can trip heap checks on MI455 GIN.
  if (!(test_ncclVersion >= NCCL_VERSION(2,27,0) && local_register == SYMMETRIC_REGISTER))
#endif
  {
    // 'cuda-memcheck --leak-check full' requires this
    cudaDeviceReset();
  }

  if (errors[0] || bw[0] < check_avg_bw*(0.9))
    return testNumResults;
  else
    return testSuccess;
}
