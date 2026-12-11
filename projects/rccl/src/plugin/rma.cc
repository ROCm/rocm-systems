/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Modifications Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "rma.h"
#include "bootstrap.h"
#include "checks.h"
#include "plugin.h"
#include "nccl_rma.h"
#include "gin/gin_host_proxy.h"
#include "net.h"

#include <string.h>
#include <errno.h>
#include <mutex>

typedef ncclRma_t* getNcclRma_t(void* rmaPluginLib);

extern getNcclRma_t getNcclRma_v17;
extern getNcclRma_t getNcclRma_v16;
extern getNcclRma_t getNcclRma_v15;
extern getNcclRma_t getNcclRma_v14;
extern getNcclRma_t getNcclRma_v13;
NCCL_PARAM(RmaPluginRefCount, "RMA_PLUGIN_REF_COUNT", 0);
#define NCCL_RMA_VERSION_COUNT 5
int ncclRmaVersion[NCCL_RMA_VERSION_COUNT] = {17, 16, 15, 14, 13};
getNcclRma_t* getNcclRma[NCCL_RMA_VERSION_COUNT] = {getNcclRma_v17, getNcclRma_v16, getNcclRma_v15, getNcclRma_v14,
                                                    getNcclRma_v13};

// [RCCL] GIN and NET plugin RMA, and up to three internal backends: IB-CAST, IB and socket.
#define NCCL_RMA_NUM_RESERVED_PLUGINS 5
#define NCCL_RMA_NUM_INTERNAL_PLUGINS 2

typedef enum ncclRmaPluginState {
  ncclRmaPluginStateDisabled = -2,       // Plugin library failed to initialize
  ncclRmaPluginStateLoadFailed = -1,       // Plugin library failed to load
  ncclRmaPluginStateLoadReady = 0,        // Plugin library is ready to be loaded
  ncclRmaPluginStateInitReady = 1,        // Plugin library is loaded and ready to be initialized
  ncclRmaPluginStateEnabled = 2,        // Plugin library is loaded and initialized
} ncclRmaPluginState_t;

#define MAX_STR_LEN 255
typedef struct rmaPluginLib {
  char name[MAX_STR_LEN];                       // Name of the plugin library
  void* dlHandle;                               // Handle to the plugin library
  ncclRma_t* ncclRma;                           // Pointer to the plugin structure
  int version;                                  // Version of the plugin
  ncclRmaPluginState_t state;                   // State of the plugin
  int refCount;                                 // Reference count
  int physDevs;                                 // Number of physical devices
} rmaPluginLib_t;

static int pluginCount = 0;
// [RCCL] The internal backends at the end of pluginLibs: 3 with IB-CAST, else 2.
static int pluginInternalCount = NCCL_RMA_NUM_INTERNAL_PLUGINS;
static rmaPluginLib_t pluginLibs[NCCL_RMA_MAX_PLUGINS] = {0};
static std::mutex pluginMutex;
static std::once_flag initPluginLibsOnceFlag;

static ncclResult_t ncclRmaPluginUnload(rmaPluginLib_t* pluginLib) {
  if (pluginLib->dlHandle && pluginLib->refCount == 0) {
    INFO(NCCL_DESTROY | NCCL_NET, "RMA/Plugin: Unloading plugin %s", pluginLib->name);
    NCCLCHECK(ncclClosePluginLib(pluginLib->dlHandle, ncclPluginTypeRma));

    // Reset fields but preserve name, to be reused when reloading
    pluginLib->dlHandle = NULL;
    pluginLib->ncclRma = NULL;
    pluginLib->state = ncclRmaPluginStateLoadReady;
    pluginLib->refCount = 0;
    pluginLib->physDevs = 0;
  }
  return ncclSuccess;
}

static ncclResult_t ncclRmaPluginLoad(rmaPluginLib_t* pluginLib) {
  // Entries borrowed from GIN/NET may already have a handle;
  // after unload, reopen the same library by its saved name/path.
  if (pluginLib->dlHandle == NULL) {
    pluginLib->dlHandle = ncclOpenRmaPluginLib(pluginLib->name);
    if (pluginLib->dlHandle == nullptr) goto fail;
  }

  // load rma
  for (int i = 0; i < NCCL_RMA_VERSION_COUNT; i++) {
    pluginLib->version = ncclRmaVersion[i];
    pluginLib->ncclRma = getNcclRma[i](pluginLib->dlHandle);
    if (pluginLib->ncclRma) break;
  }

  if (pluginLib->ncclRma == nullptr) goto fail;

  pluginLib->state = ncclRmaPluginStateInitReady;
  INFO(NCCL_INIT | NCCL_NET, "RMA/Plugin: Successfully loaded external plugin %s",
       (ncclPluginLibPaths[ncclPluginTypeRma] ? ncclPluginLibPaths[ncclPluginTypeRma] : pluginLib->name));
exit:
  return ncclSuccess;
fail:
  if (pluginLib->dlHandle) {
    NCCLCHECK(ncclClosePluginLib(pluginLib->dlHandle, ncclPluginTypeRma));
  }
  pluginLib->dlHandle = nullptr;
  pluginLib->ncclRma = nullptr;
  pluginLib->version = 0;
  pluginLib->state = ncclRmaPluginStateLoadFailed;
  goto exit;
}

static ncclResult_t ncclRmaPluginInit(struct ncclComm* comm, rmaPluginLib_t* pluginLib) {
  int ndev;
  bool initCompleted = false;
  // Init must be called for each new comm to set the right context
  if (pluginLib->state >= ncclRmaPluginStateInitReady && pluginLib->ncclRma) {
    if (pluginLib->ncclRma->init(&comm->rmaContext, comm->commHash, ncclDebugLog) != ncclSuccess) goto fail;
    initCompleted = true;
  }

  // Detection of the devices is only done when the plugin is being initialized the first time
  if (pluginLib->state == ncclRmaPluginStateInitReady && pluginLib->ncclRma) {
    if (pluginLib->ncclRma->devices(&ndev) != ncclSuccess || ndev <= 0) goto fail;
    pluginLib->physDevs = ndev;
  }

  pluginLib->state = ncclRmaPluginStateEnabled;
  INFO(NCCL_INIT | NCCL_NET, "RMA/Plugin: Initialized plugin %s", pluginLib->name);

exit:
  return ncclSuccess;
fail:
  if (initCompleted) {
    pluginLib->ncclRma->finalize(comm->rmaContext);
    comm->rmaContext = nullptr;
  }
  pluginLib->physDevs = 0;
  pluginLib->state = ncclRmaPluginStateDisabled;
  INFO(NCCL_INIT | NCCL_NET, "RMA/Plugin: Failed to initialize plugin %s", pluginLib->name);
  goto exit;
}

static ncclResult_t ncclRmaPluginAssignToComm(struct ncclComm* comm, int pluginIndex, bool* isAssigned) {
  *isAssigned = false;

  if (pluginLibs[pluginIndex].state >= ncclRmaPluginStateEnabled) {
    INFO(NCCL_INIT | NCCL_NET, "RMA/Plugin: Assigned plugin %s to comm", pluginLibs[pluginIndex].ncclRma->name);
    comm->rmaState.rmaProxyState.ncclRma = pluginLibs[pluginIndex].ncclRma;
    comm->rmaState.rmaProxyState.rmaVersion = pluginLibs[pluginIndex].version;
    comm->rmaPluginIndex = pluginIndex;
  }
  pluginLibs[pluginIndex].refCount++;
  *isAssigned = true;
  return ncclSuccess;
}

static ncclResult_t ncclRmaPluginDisableOtherExternal(int pluginIndex) {
  // Only if an external plugin is enabled, disable other external plugins
  if (pluginIndex >= (pluginCount - pluginInternalCount)) return ncclSuccess;
  char names[MAX_STR_LEN * (NCCL_RMA_MAX_PLUGINS - NCCL_RMA_NUM_INTERNAL_PLUGINS)] = {0};
  for (int i = 0; i < (pluginCount - pluginInternalCount); i++) {
    if (i != pluginIndex && pluginLibs[i].state >= ncclRmaPluginStateEnabled) {
      // Append all disabled plugin names to a string
      snprintf(names + strlen(names), sizeof(names) - strlen(names), (strlen(names) == 0) ? "%s" : ", %s",
               pluginLibs[i].name);
      pluginLibs[i].state = ncclRmaPluginStateDisabled;
    }
  }
  if (strlen(names) > 0) {
    INFO(NCCL_INIT | NCCL_NET, "RMA/Plugin: Disabling external plugins: %s", names);
  }
  return ncclSuccess;
}

static void initPluginLibsOnceFunc() {
  char* rmaPluginName = nullptr;
  const char* defaultRmaPlugin = "librccl-rma.so";
  const char* envRmaPlugin = nullptr;
  char* envRmaPluginList = nullptr;
  char* savePtr = nullptr;
  int pluginCounter = 0;

  memset(pluginLibs, 0, NCCL_RMA_MAX_PLUGINS * sizeof(rmaPluginLib_t));
  envRmaPlugin = ncclGetEnv("NCCL_RMA_PLUGIN");
  if (envRmaPlugin) {
    INFO(NCCL_ENV | NCCL_NET, "NCCL_RMA_PLUGIN set by environment to %s", envRmaPlugin);
    if (strcasecmp(envRmaPlugin, "none") == 0) envRmaPlugin = "";
    envRmaPluginList = strdup(envRmaPlugin);
    // Iterate over list until the list is empty
    rmaPluginName = strtok_r(envRmaPluginList, ",", &savePtr);
    while (rmaPluginName) {
      // So, we can have at most( NCCL_RMA_MAX_PLUGINS - (NCCL_RMA_NUM_RESERVED_PLUGINS)) in the NCCL_RMA_PLUGIN list
      if (pluginCounter >= (NCCL_RMA_MAX_PLUGINS - NCCL_RMA_NUM_RESERVED_PLUGINS)) {
        INFO(NCCL_NET | NCCL_ENV, "NCCL_RMA_PLUGIN list contains more than %d plugins, ignoring the rest",
             (NCCL_RMA_MAX_PLUGINS - NCCL_RMA_NUM_RESERVED_PLUGINS));
        break;
      }
      // need to leave space for the name + "\n"
      if ((strlen(rmaPluginName) + 1) <= MAX_STR_LEN) {
        pluginLibs[pluginCounter].state = ncclRmaPluginStateLoadReady;
        pluginLibs[pluginCounter].refCount = ncclParamRmaPluginRefCount();
        strcpy(pluginLibs[pluginCounter].name, rmaPluginName);
        pluginCounter++;
      } else {
        INFO(NCCL_NET | NCCL_ENV,
             "NCCL_RMA_PLUGIN list contains a plugin name %s longer than %d characters, ignoring it.", rmaPluginName,
             MAX_STR_LEN);
      }
      rmaPluginName = strtok_r(nullptr, ",", &savePtr);
    }
    free(envRmaPluginList);
  } else {
    // Add default rma plugin
    pluginLibs[pluginCounter].state = ncclRmaPluginStateLoadReady;
    pluginLibs[pluginCounter].refCount = ncclParamRmaPluginRefCount();
    strcpy(pluginLibs[pluginCounter++].name, defaultRmaPlugin);
  }

  // check if the GIN plugin has RMA support
  if ((pluginLibs[pluginCounter].dlHandle = ncclGetGinPluginLib(ncclPluginTypeRma)) != NULL) {
    pluginLibs[pluginCounter].state = ncclRmaPluginStateLoadReady;
    strcpy(pluginLibs[pluginCounter++].name, ncclGetPluginLibName(ncclPluginTypeRma));
  }
  // Also check if the NET plugin has RMA support
  if ((pluginLibs[pluginCounter].dlHandle = ncclGetNetPluginLib(ncclPluginTypeRma)) != NULL) {
    pluginLibs[pluginCounter].state = ncclRmaPluginStateLoadReady;
    strcpy(pluginLibs[pluginCounter++].name, ncclGetPluginLibName(ncclPluginTypeRma));
  }

  // Add internal ib plugin. [RCCL] IB-CAST's RMA backend (which also backs GIN over IB-CAST) goes first
  // when plugin/net.cc's internal NET plugin is IB-CAST, with the generic IB one after it as a fallback.
  ncclRma_t* ibRma = &ncclRmaIbProxy;
  bool socketOnly = false;
  {
    const char* envNetPlugin = ncclGetEnv("NCCL_NET_PLUGIN");
    const bool extNetPluginRequested = envNetPlugin && envNetPlugin[0] != '\0' && strcasecmp(envNetPlugin, "none") != 0;
    const char* envNet = rcclCanonicalNetName(ncclGetEnv("NCCL_NET"));
    // [RCCL] NCCL_NET=Socket or a non-zero NCCL_IB_DISABLE (the IB inits treat any non-zero value as disabled)
    // selects sockets only: do not register any IB-family RMA backend, so RMA/Socket is assigned directly instead
    // of after a failed IB init. An external NET plugin overrides the check.
    const char* envIbDisable = ncclGetEnv("NCCL_IB_DISABLE");
    socketOnly = !extNetPluginRequested && ((envNet && strcasecmp(envNet, "Socket") == 0) ||
                                            (envIbDisable && strtol(envIbDisable, nullptr, 0) != 0));
    const bool useCast =
        !socketOnly && !extNetPluginRequested && (envNet ? strcasecmp(envNet, "IB-CAST") == 0 : rcclUseAinic());
    if (useCast) {
      pluginLibs[pluginCounter].ncclRma = &IbCastRmaIbProxy;
      pluginLibs[pluginCounter].state = ncclRmaPluginStateInitReady;
      pluginLibs[pluginCounter].version = ncclRmaVersion[0];
      pluginCounter++;
    }
    // RCCL: IB-MSEG's RMA backend takes the generic IB slot, as in plugin/net.cc.
    if (!useCast && !socketOnly && rcclIbMsegRequested(envNet)) ibRma = &IbMsegRmaIbProxy;
    pluginInternalCount = socketOnly ? 1 : (useCast ? 3 : 2);
    INFO(NCCL_INIT | NCCL_NET, "RMA/Plugin: internal RMA backend %s",
         socketOnly ? "Socket only (IB disabled)"
                    : (useCast ? "IB-CAST, then IB" : (ibRma == &IbMsegRmaIbProxy ? "IB-MSEG" : "IB")));
  }
  if (!socketOnly) {
    pluginLibs[pluginCounter].ncclRma = ibRma;
    pluginLibs[pluginCounter].state = ncclRmaPluginStateInitReady;
    pluginLibs[pluginCounter].version = ncclRmaVersion[0];
    pluginCounter++;
  }

  // Add internal socket RMA plugin.
  pluginLibs[pluginCounter].ncclRma = &ncclRmaSocketProxy;
  pluginLibs[pluginCounter].state = ncclRmaPluginStateInitReady;
  pluginLibs[pluginCounter].version = ncclRmaVersion[0];
  pluginCounter++;

  pluginCount = pluginCounter;
}

static ncclResult_t ncclRmaPluginFinalize(struct ncclComm* comm, int pluginIndex) {
  if (pluginLibs[pluginIndex].ncclRma && pluginLibs[pluginIndex].state == ncclRmaPluginStateEnabled) {
    NCCLCHECK(pluginLibs[pluginIndex].ncclRma->finalize(comm->rmaContext));
  }
  pluginLibs[pluginIndex].refCount--;
  if (pluginIndex < (pluginCount - pluginInternalCount)) {
    NCCLCHECK(ncclRmaPluginUnload(&pluginLibs[pluginIndex]));
  }
  return ncclSuccess;
}

ncclResult_t ncclRmaInit(struct ncclComm* comm) {
  bool initialized = false;
  comm->rmaPluginIndex = -1;
  std::call_once(initPluginLibsOnceFlag, initPluginLibsOnceFunc);
  std::lock_guard<std::mutex> lock(pluginMutex);
  for (int pluginIndex = 0; pluginIndex < pluginCount; pluginIndex++) {
    if (pluginIndex < (pluginCount - pluginInternalCount) &&
        pluginLibs[pluginIndex].state == ncclRmaPluginStateLoadReady) {
      NCCLCHECK(ncclRmaPluginLoad(&pluginLibs[pluginIndex]));
    }
    if (pluginLibs[pluginIndex].state >= ncclRmaPluginStateInitReady) {
      // plugin init must be done by all comms to setup the context, therefore we use ">="
      NCCLCHECK(ncclRmaPluginInit(comm, &pluginLibs[pluginIndex]));
      if (pluginLibs[pluginIndex].state == ncclRmaPluginStateEnabled) {
        bool isAssigned = false;
        NCCLCHECK(ncclRmaPluginAssignToComm(comm, pluginIndex, &isAssigned));
        if (isAssigned) {
          // If one external plugin is assigned to a comm, then disable all other external plugins
          ncclRmaPluginDisableOtherExternal(pluginIndex);
          initialized = true;
          break;
        } else {
          ncclRmaPluginFinalize(comm, pluginIndex);
        }
      }
    }
  }
  if (initialized) {
    NCCLCHECK(ncclGinProxyInit(comm));
  }
  if (!initialized) INFO(NCCL_INIT | NCCL_NET, "RMA/Plugin: Failed to initialize any plugin");
  return ncclSuccess;
}

ncclResult_t ncclRmaInitFromParent(struct ncclComm* comm, struct ncclComm* parent) {
  comm->rmaContext = parent->rmaContext;
  comm->rmaPluginIndex = parent->rmaPluginIndex;
  return ncclSuccess;
}

ncclResult_t ncclRmaFinalize(struct ncclComm* comm) {
  int pluginIndex = comm->rmaPluginIndex;
  if (pluginIndex < 0) return ncclSuccess;
  std::lock_guard<std::mutex> lock(pluginMutex);
  if (pluginIndex >= pluginCount) return ncclSuccess;
  NCCLCHECK(ncclRmaPluginFinalize(comm, pluginIndex));
  return ncclSuccess;
}

ncclResult_t ncclRmaGetDevCount(int pluginIndex, int* nPhysDevs, int* nVirtDevs) {
  if (pluginLibs[pluginIndex].state != ncclRmaPluginStateEnabled || pluginLibs[pluginIndex].physDevs == 0) goto fail;
  // lock not needed as it's called within a lock already in ncclTopoGetSystem
  *nPhysDevs = pluginLibs[pluginIndex].physDevs;
  return ncclSuccess;
fail:
  WARN("trying to access the number of devices of an uninitialized rmaPlugin[%d]", pluginIndex);
  return ncclInternalError;
}
