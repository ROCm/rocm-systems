/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip/hip_runtime.h>

#include "hip_internal.hpp"
#include "hip_conversions.hpp"


namespace hip {

namespace {

// Check if the P2P link between two devices is active and ready for traffic.
// For systems with fabric interconnects (e.g., UALink), this checks whether
// the fabric backend is configured and operational.
// Returns 1 if both devices have active links, 0 otherwise.
//
// TODO: Plumb actual link state from CLR/ROCr once available.
// When KFD exposes the IOLink "active" flag and ROCr propagates it,
// this should query that instead of returning a placeholder.
hipError_t checkLinkActive(int* active, int srcDevice, int dstDevice) {
  if (active == nullptr) {
    return hipErrorInvalidValue;
  }

  const int numDevices = static_cast<int>(g_devices.size());
  if (srcDevice < 0 || srcDevice >= numDevices ||
      dstDevice < 0 || dstDevice >= numDevices) {
    return hipErrorInvalidDevice;
  }

  // First check if P2P access is even possible
  int canAccess = 0;
  hipError_t err = canAccessPeer(&canAccess, srcDevice, dstDevice);
  if (err != hipSuccess) {
    return err;
  }
  if (!canAccess) {
    *active = 0;
    return hipSuccess;
  }

  // TODO: Query actual fabric/UALink state from CLR layer.
  // For now, if P2P access is supported, assume link is active.
  // This will be replaced with proper CLR integration that reads
  // the accelerator readiness state from ROCr/KFD.
  *active = 1;
  return hipSuccess;
}

}  // namespace

hipError_t canAccessPeer(int* canAccessPeer, int deviceId, int peerDeviceId) {
  amd::Device* device = nullptr;
  amd::Device* peer_device = nullptr;
  if (canAccessPeer == nullptr) {
    return hipErrorInvalidValue;
  }
  /* Peer cannot be self */
  if (deviceId == peerDeviceId) {
    *canAccessPeer = 0;
    return hipSuccess;
  }
  /* Cannot exceed the max number of devices */
  if (static_cast<size_t>(deviceId) >= g_devices.size() ||
      static_cast<size_t>(peerDeviceId) >= g_devices.size()) {
    return hipErrorInvalidDevice;
  }
  device = g_devices[deviceId]->devices()[0];
  peer_device = g_devices[peerDeviceId]->devices()[0];
  *canAccessPeer =
      static_cast<int>(std::find(device->p2pDevices_.begin(), device->p2pDevices_.end(),
                                 as_cl(peer_device)) != device->p2pDevices_.end());
  return hipSuccess;
}

hipError_t findLinkInfo(int device1, int device2,
                        std::vector<amd::Device::LinkAttrType>* link_attrs) {
  amd::Device* amd_dev_obj1 = nullptr;
  amd::Device* amd_dev_obj2 = nullptr;
  const int numDevices = static_cast<int>(g_devices.size());

  if ((device1 < 0) || (device1 >= numDevices) || (device2 < 0) || (device2 >= numDevices)) {
    return hipErrorInvalidDevice;
  }

  amd_dev_obj1 = g_devices[device1]->devices()[0];
  amd_dev_obj2 = g_devices[device2]->devices()[0];

  if (!amd_dev_obj1->findLinkInfo(*amd_dev_obj2, link_attrs)) {
    return hipErrorInvalidHandle;
  }

  return hipSuccess;
}

hipError_t hipExtGetLinkTypeAndHopCount(int device1, int device2, uint32_t* linktype,
                                        uint32_t* hopcount) {
  HIP_INIT_API(hipExtGetLinkTypeAndHopCount, device1, device2, linktype, hopcount);

  if (linktype == nullptr || hopcount == nullptr || device1 == device2 || device1 < 0 ||
      device2 < 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  // Fill out the list of LinkAttributes
  std::vector<amd::Device::LinkAttrType> link_attrs;
  link_attrs.push_back(std::make_pair(amd::Device::LinkAttribute::kLinkLinkType, 0));
  link_attrs.push_back(std::make_pair(amd::Device::LinkAttribute::kLinkHopCount, 0));

  HIP_RETURN_ONFAIL(findLinkInfo(device1, device2, &link_attrs));

  *linktype = static_cast<uint32_t>(link_attrs[0].second);
  *hopcount = static_cast<uint32_t>(link_attrs[1].second);

  HIP_RETURN(hipSuccess);
}

hipError_t hipDeviceGetP2PAttribute(int* value, hipDeviceP2PAttr attr, int srcDevice,
                                    int dstDevice) {
  HIP_INIT_API(hipDeviceGetP2PAttribute, value, attr, srcDevice, dstDevice);

  if (value == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  if (srcDevice == dstDevice || srcDevice >= static_cast<int>(g_devices.size()) ||
      dstDevice >= static_cast<int>(g_devices.size())) {
    HIP_RETURN(hipErrorInvalidDevice);
  }

  std::vector<amd::Device::LinkAttrType> link_attrs;

  switch (attr) {
    case hipDevP2PAttrPerformanceRank: {
      link_attrs.push_back(std::make_pair(amd::Device::LinkAttribute::kLinkLinkType, 0));
      break;
    }
    case hipDevP2PAttrAccessSupported: {
      HIP_RETURN_ONFAIL(canAccessPeer(value, srcDevice, dstDevice));
      break;
    }
    case hipDevP2PAttrNativeAtomicSupported: {
      link_attrs.push_back(std::make_pair(amd::Device::LinkAttribute::kLinkAtomicSupport, 0));
      break;
    }
    case hipDevP2PAttrHipArrayAccessSupported: {
      hipDeviceProp_t srcDeviceProp;
      hipDeviceProp_t dstDeviceProp;
      HIP_RETURN_ONFAIL(hipGetDeviceProperties(&srcDeviceProp, srcDevice));
      HIP_RETURN_ONFAIL(hipGetDeviceProperties(&dstDeviceProp, dstDevice));

      // Linear layout access is supported if P2P is enabled
      // Opaque Images are supported only on homogeneous systems
      // Might have more conditions to check, in future.
      if (std::string(srcDeviceProp.gcnArchName) == std::string(dstDeviceProp.gcnArchName)) {
        HIP_RETURN_ONFAIL(canAccessPeer(value, srcDevice, dstDevice));
      } else {
        *value = 0;
      }
      break;
    }
    case hipDevP2PAttrLinkActive: {
      // Check if the P2P link is active and ready for traffic.
      // On systems with fabric interconnects (e.g., UALink), this indicates
      // whether the fabric backend is configured and operational.
      HIP_RETURN_ONFAIL(checkLinkActive(value, srcDevice, dstDevice));
      break;
    }
    default: {
      LogPrintfError("Invalid attribute attr: %d ", attr);
      HIP_RETURN(hipErrorInvalidValue);
    }
  }

  if ((attr != hipDevP2PAttrAccessSupported) && (attr != hipDevP2PAttrHipArrayAccessSupported) &&
      (attr != hipDevP2PAttrLinkActive)) {
    HIP_RETURN_ONFAIL(findLinkInfo(srcDevice, dstDevice, &link_attrs));
    *value = static_cast<int>(link_attrs[0].second);
  }

  HIP_RETURN(hipSuccess);
}

hipError_t hipDeviceCanAccessPeer(int* canAccess, int deviceId, int peerDeviceId) {
  HIP_INIT_API(hipDeviceCanAccessPeer, canAccess, deviceId, peerDeviceId);
  HIP_RETURN(canAccessPeer(canAccess, deviceId, peerDeviceId));
}

hipError_t hipDeviceDisablePeerAccess(int peerDeviceId) {
  HIP_INIT_API(hipDeviceDisablePeerAccess, peerDeviceId);
  int deviceId = hip::getCurrentDevice()->deviceId();
  int canAccess = 0;
  if ((hipSuccess != canAccessPeer(&canAccess, deviceId, peerDeviceId)) || (canAccess == 0)) {
    HIP_RETURN(hipErrorInvalidDevice);
  }

  amd::Device* device = g_devices[deviceId]->devices()[0];
  amd::Device* peer_device = g_devices[peerDeviceId]->devices()[0];
  peer_device->disableP2P(device);

  HIP_RETURN(hip::getCurrentDevice()->DisablePeerAccess(peerDeviceId));
}

hipError_t hipDeviceEnablePeerAccess(int peerDeviceId, unsigned int flags) {
  HIP_INIT_API(hipDeviceEnablePeerAccess, peerDeviceId, flags);
  int deviceId = hip::getCurrentDevice()->deviceId();
  int canAccess = 0;
  if (flags != 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if ((hipSuccess != canAccessPeer(&canAccess, deviceId, peerDeviceId)) || (canAccess == 0)) {
    HIP_RETURN(hipErrorInvalidDevice);
  }

  amd::Device* device = g_devices[deviceId]->asContext()->devices()[0];
  amd::Device* peer_device = g_devices[peerDeviceId]->asContext()->devices()[0];
  peer_device->enableP2P(device);

  HIP_RETURN(hip::getCurrentDevice()->EnablePeerAccess(peerDeviceId));
}

// Serialize copyStream against all pending work on peer device's blocking streams.
static void waitForPeerDevices(hip::Device* peerDevice, hip::Stream* copyStream) {
  if (peerDevice == nullptr || peerDevice == copyStream->GetDevice()) {
    // Same device as the copy stream, no need to wait on peer device's streams.
    return;
  }
  peerDevice->WaitActiveStreams(copyStream);
}

hipError_t hipMemcpyPeer(void* dst, int dstDevice, const void* src, int srcDevice,
                         size_t sizeBytes) {
  HIP_INIT_API(hipMemcpyPeer, dst, dstDevice, src, srcDevice, sizeBytes);
  CHECK_STREAM_CAPTURING();
  if (srcDevice >= static_cast<int>(g_devices.size()) ||
      dstDevice >= static_cast<int>(g_devices.size()) || srcDevice < 0 || dstDevice < 0) {
    HIP_RETURN(hipErrorInvalidDevice);
  }

  // Unlike hipMemcpyPeerAsync, hipMemcpyPeer is serialized with respect to all the pending
  // work on the current device, srcDevice and dstDevice.
  hip::Stream* copyStream = hip::getNullStream();
  waitForPeerDevices(g_devices[srcDevice], copyStream);
  waitForPeerDevices(g_devices[dstDevice], copyStream);

  HIP_RETURN(
      ihipMemcpy(dst, src, sizeBytes, hipMemcpyDeviceToDevice, *copyStream, true, false));
}

hipError_t hipMemcpyPeerAsync(void* dst, int dstDevice, const void* src, int srcDevice,
                              size_t sizeBytes, hipStream_t stream) {
  HIP_INIT_API(hipMemcpyPeerAsync, dst, dstDevice, src, srcDevice, sizeBytes, stream);

  if (srcDevice >= static_cast<int>(g_devices.size()) ||
      dstDevice >= static_cast<int>(g_devices.size()) || srcDevice < 0 || dstDevice < 0) {
    HIP_RETURN(hipErrorInvalidDevice);
  }
  getStreamPerThread(stream);
  hip::Stream* hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  HIP_RETURN(ihipMemcpy(dst, src, sizeBytes, hipMemcpyDeviceToDevice, *hip_stream, true, true));
}

hipError_t hipMemcpy3DPeer(hipMemcpy3DPeerParms* p) {
  HIP_INIT_API(hipMemcpy3DPeer, p);
  if (p == NULL) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (p->srcDevice >= static_cast<int>(g_devices.size()) ||
      p->dstDevice >= static_cast<int>(g_devices.size()) || p->srcDevice < 0 || p->dstDevice < 0) {
    HIP_RETURN(hipErrorInvalidDevice);
  }
  hipMemcpy3DParms copyParms = getMemcpy3DParms(*p);
  HIP_RETURN(ihipMemcpy3D(&copyParms, nullptr));
}

hipError_t hipMemcpy3DPeerAsync(hipMemcpy3DPeerParms* p, hipStream_t stream) {
  HIP_INIT_API(hipMemcpy3DPeerAsync, p, stream);
  if (p == NULL) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (p->srcDevice >= static_cast<int>(g_devices.size()) ||
      p->dstDevice >= static_cast<int>(g_devices.size()) || p->srcDevice < 0 || p->dstDevice < 0) {
    HIP_RETURN(hipErrorInvalidDevice);
  }

  getStreamPerThread(stream);
  hip::Stream* hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  hipMemcpy3DParms copyParms = getMemcpy3DParms(*p);
  HIP_RETURN(ihipMemcpy3D(&copyParms, stream, true));
}

hipError_t hipCtxEnablePeerAccess(hipCtx_t peerCtx, unsigned int flags) {
  HIP_INIT_API(hipCtxEnablePeerAccess, peerCtx, flags);

  HIP_RETURN(hipSuccess);
}

hipError_t hipCtxDisablePeerAccess(hipCtx_t peerCtx) {
  HIP_INIT_API(hipCtxDisablePeerAccess, peerCtx);

  HIP_RETURN(hipSuccess);
}
}  // namespace hip
