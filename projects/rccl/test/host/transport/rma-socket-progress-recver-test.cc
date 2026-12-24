/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host-only tests for src/transport/rma_socket_progress_recver.cc.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

#include "ScopedHook.h"
#include "fakes/gdrwrap_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/socket_fakes.h"
#include "transport/RmaSocketTest.h"

#include "fakes/gdrwrap_seam.h"
#include RMA_SOCKET_PROGRESS_RECVER_CC_PATH
#include "fakes/gdrwrap_seam_undef.h"

namespace {

using rma_socket_test::Scene;

class RmaSocketProgressRecverMicrotest : public ::testing::Test {
 protected:
  void TearDown() override {
    ResetGdrwrapFakes();
    ResetSocketFakes();
    ResetHipFakes();
    ResetNcclFakes();
  }
};

TEST_F(RmaSocketProgressRecverMicrotest, FindMr_KnownIdReturnsHandleAndUnknownIdClearsOutput) {
  Scene scene;
  std::array<unsigned char, 8> firstData{};
  std::array<unsigned char, 8> secondData{};
  std::vector<ncclRmaSocketProxyMrHandle> handles{
      scene.MakeMr(firstData.data(), firstData.size(), NCCL_PTR_HOST, 11),
      scene.MakeMr(secondData.data(), secondData.size(), NCCL_PTR_HOST, 12)};
  scene.LinkMrs(handles);
  ncclRmaSocketProxyMrHandle* found = nullptr;

  EXPECT_EQ(ncclRmaSocketProxyFindMr(&scene.comm, 12, &found), ncclSuccess);
  EXPECT_EQ(found, &handles[1]);
  EXPECT_EQ(ncclRmaSocketProxyFindMr(&scene.comm, 99, &found), ncclInvalidUsage);
  EXPECT_EQ(found, nullptr);
  EXPECT_EQ(ncclRmaSocketProxyFindMr(nullptr, 11, &found), ncclInvalidArgument);
  EXPECT_EQ(ncclRmaSocketProxyFindMr(&scene.comm, 11, nullptr), ncclInvalidArgument);
}

TEST_F(RmaSocketProgressRecverMicrotest, ResolveDataTarget_ValidRangePublishesTargetAndRetainsMr) {
  Scene scene;
  std::array<unsigned char, 16> data{};
  std::vector<ncclRmaSocketProxyMrHandle> handles{
      scene.MakeMr(data.data(), data.size(), NCCL_PTR_HOST, 7)};
  scene.LinkMrs(handles);
  auto& receiver = scene.receivers[1];
  receiver.controlMsg.mrId = 7;
  receiver.controlMsg.dstOff = 3;
  receiver.controlMsg.size = 5;

  EXPECT_EQ(ncclRmaSocketProxyResolveDataTarget(&scene.comm, 1, &receiver), ncclSuccess);
  EXPECT_EQ(receiver.dataPtr, data.data() + 3);
  EXPECT_EQ(receiver.dataType, NCCL_PTR_HOST);
  EXPECT_EQ(receiver.dataHandle, &handles[0]);
  EXPECT_EQ(handles[0].recvActiveOps, 1);
}

TEST_F(RmaSocketProgressRecverMicrotest, ResolveDataTarget_UnknownOrOutOfRangeMrIsRejectedWithoutRetain) {
  Scene scene;
  std::array<unsigned char, 8> data{};
  std::vector<ncclRmaSocketProxyMrHandle> handles{
      scene.MakeMr(data.data(), data.size(), NCCL_PTR_HOST, 7)};
  scene.LinkMrs(handles);
  auto& receiver = scene.receivers[0];
  receiver.controlMsg.mrId = 8;
  receiver.controlMsg.size = 1;
  EXPECT_EQ(ncclRmaSocketProxyResolveDataTarget(&scene.comm, 0, &receiver), ncclInvalidUsage);

  receiver.controlMsg.mrId = 7;
  receiver.controlMsg.dstOff = data.size();
  receiver.controlMsg.size = 1;
  EXPECT_EQ(ncclRmaSocketProxyResolveDataTarget(&scene.comm, 0, &receiver), ncclInvalidArgument);
  EXPECT_EQ(handles[0].recvActiveOps, 0);
}

TEST_F(RmaSocketProgressRecverMicrotest, ResolveSignalTarget_IncAndAddPublishExpectedDelta) {
  Scene scene;
  alignas(uint64_t) std::array<unsigned char, 24> data{};
  std::vector<ncclRmaSocketProxyMrHandle> handles{
      scene.MakeMr(data.data(), data.size(), NCCL_PTR_CUDA, 21)};
  scene.LinkMrs(handles);
  auto& receiver = scene.receivers[0];
  receiver.controlMsg.signalMrId = 21;
  receiver.controlMsg.signalOff = sizeof(uint64_t);
  receiver.controlMsg.signalOp = NCCL_NET_SIGNAL_OP_INC;
  receiver.controlMsg.signalValue = 9;

  ASSERT_EQ(ncclRmaSocketProxyResolveSignalTarget(&scene.comm, 0, &receiver), ncclSuccess);
  EXPECT_EQ(receiver.signalPtr, data.data() + sizeof(uint64_t));
  EXPECT_EQ(receiver.signalDelta, 1u);
  EXPECT_EQ(receiver.hasSignal, 1);
  EXPECT_EQ(handles[0].recvActiveOps, 1);
  ncclRmaSocketProxyResetRecv(&receiver);

  receiver.controlMsg.signalMrId = 21;
  receiver.controlMsg.signalOff = 0;
  receiver.controlMsg.signalOp = NCCL_NET_SIGNAL_OP_ADD;
  receiver.controlMsg.signalValue = 9;
  ASSERT_EQ(ncclRmaSocketProxyResolveSignalTarget(&scene.comm, 0, &receiver), ncclSuccess);
  EXPECT_EQ(receiver.signalDelta, 9u);
  ncclRmaSocketProxyResetRecv(&receiver);
}

TEST_F(RmaSocketProgressRecverMicrotest, ResolveSignalTarget_InvalidOperationTypeOrRangeIsRejected) {
  Scene scene;
  alignas(uint64_t) std::array<unsigned char, 16> data{};
  std::vector<ncclRmaSocketProxyMrHandle> handles{
      scene.MakeMr(data.data(), data.size(), NCCL_PTR_CUDA, 1)};
  scene.LinkMrs(handles);
  auto& receiver = scene.receivers[0];
  receiver.controlMsg.signalMrId = 1;
  receiver.controlMsg.signalOp = 99;
  EXPECT_EQ(ncclRmaSocketProxyResolveSignalTarget(&scene.comm, 0, &receiver), ncclInvalidUsage);

  receiver.controlMsg.signalOp = NCCL_NET_SIGNAL_OP_INC;
  handles[0].type = NCCL_PTR_DMABUF;
  EXPECT_EQ(ncclRmaSocketProxyResolveSignalTarget(&scene.comm, 0, &receiver), ncclInvalidUsage);

  handles[0].type = NCCL_PTR_CUDA;
  receiver.controlMsg.signalOff = data.size();
  EXPECT_EQ(ncclRmaSocketProxyResolveSignalTarget(&scene.comm, 0, &receiver), ncclInvalidArgument);
  EXPECT_EQ(handles[0].recvActiveOps, 0);
}

// Graph-captured RMA without GDRCopy registers its persistent signals as host memory.
TEST_F(RmaSocketProgressRecverMicrotest, ResolveSignalTarget_HostBackedSignalIsAccepted) {
  Scene scene;
  alignas(uint64_t) std::array<unsigned char, 24> data{};
  std::vector<ncclRmaSocketProxyMrHandle> handles{
      scene.MakeMr(data.data(), data.size(), NCCL_PTR_HOST, 21)};
  scene.LinkMrs(handles);
  auto& receiver = scene.receivers[0];
  receiver.controlMsg.signalMrId = 21;
  receiver.controlMsg.signalOff = sizeof(uint64_t);
  receiver.controlMsg.signalOp = NCCL_NET_SIGNAL_OP_ADD;
  receiver.controlMsg.signalValue = 5;

  ASSERT_EQ(ncclRmaSocketProxyResolveSignalTarget(&scene.comm, 0, &receiver), ncclSuccess);
  EXPECT_EQ(receiver.signalPtr, data.data() + sizeof(uint64_t));
  EXPECT_EQ(receiver.signalType, NCCL_PTR_HOST);
  EXPECT_EQ(receiver.signalDelta, 5u);
  EXPECT_EQ(receiver.hasSignal, 1);
  EXPECT_EQ(handles[0].recvActiveOps, 1);
  ncclRmaSocketProxyResetRecv(&receiver);
}

TEST_F(RmaSocketProgressRecverMicrotest, ResolveSignalTarget_UnknownMrIsRejected) {
  Scene scene;
  auto& receiver = scene.receivers[0];
  receiver.controlMsg.signalMrId = 404;
  receiver.controlMsg.signalOp = NCCL_NET_SIGNAL_OP_INC;

  EXPECT_EQ(ncclRmaSocketProxyResolveSignalTarget(&scene.comm, 0, &receiver), ncclInvalidUsage);
  EXPECT_EQ(receiver.signalHandle, nullptr);
  EXPECT_EQ(receiver.hasSignal, 0);
}

TEST_F(RmaSocketProgressRecverMicrotest, ApplySignal_NoSignalIsNoOpAndInvalidTargetIsRejected) {
  alignas(uint64_t) std::array<unsigned char, 8> data{};
  alignas(uint64_t) std::array<unsigned char, 8> bar{};
  auto handle = Scene::MakeGdrMappedMr(data.data(), data.size(), bar.data(), gdr_mh_t{3});
  ncclRmaSocketProxyPeerReceiver receiver{};

  EXPECT_EQ(ncclRmaSocketProxyApplySignal(&receiver), ncclSuccess);
  receiver.hasSignal = 1;
  receiver.signalPtr = data.data();
  receiver.signalType = NCCL_PTR_DMABUF;
  receiver.signalHandle = &handle;
  EXPECT_EQ(ncclRmaSocketProxyApplySignal(&receiver), ncclInvalidArgument);
  receiver.signalType = NCCL_PTR_CUDA;
  receiver.signalHandle = nullptr;
  EXPECT_EQ(ncclRmaSocketProxyApplySignal(&receiver), ncclInvalidArgument);
}

// A host-backed signal is a plain host word: no GDRCopy or device copy is involved.
TEST_F(RmaSocketProgressRecverMicrotest, ApplySignal_HostBackedSignalAddsDeltaWithoutDeviceCopy) {
  alignas(uint64_t) std::array<uint64_t, 2> words{7, 100};
  ncclRmaSocketProxyMrHandle handle{};
  handle.data = words.data();
  handle.size = sizeof(words);
  handle.type = NCCL_PTR_HOST;
  ncclRmaSocketProxyPeerReceiver receiver{};
  receiver.hasSignal = 1;
  receiver.signalType = NCCL_PTR_HOST;
  receiver.signalPtr = &words[0];
  receiver.signalHandle = &handle;
  receiver.signalDelta = 1;
  ScopedHook copyFrom(g_wrapGdrCopyFromMapping, [](gdr_mh_t, void*, const void*, size_t) {
    ADD_FAILURE() << "a host signal must not use GDRCopy";
    return ncclSuccess;
  });
  ScopedHook copyTo(g_wrapGdrCopyToMapping, [](gdr_mh_t, void*, const void*, size_t) {
    ADD_FAILURE() << "a host signal must not use GDRCopy";
    return ncclSuccess;
  });

  ASSERT_EQ(ncclRmaSocketProxyApplySignal(&receiver), ncclSuccess);
  EXPECT_EQ(words[0], 8u);
  receiver.signalDelta = 5;
  ASSERT_EQ(ncclRmaSocketProxyApplySignal(&receiver), ncclSuccess);
  EXPECT_EQ(words[0], 13u);
  EXPECT_EQ(words[1], 100u);  // neighbouring signal slot is untouched
  EXPECT_EQ(copyFrom.calls, 0);
  EXPECT_EQ(copyTo.calls, 0);
}

TEST_F(RmaSocketProgressRecverMicrotest, ApplySignal_HostBackedMisalignedSignalIsRejected) {
  alignas(uint64_t) std::array<unsigned char, 24> data{};
  ncclRmaSocketProxyMrHandle handle{};
  handle.data = data.data();
  handle.size = data.size();
  handle.type = NCCL_PTR_HOST;
  ncclRmaSocketProxyPeerReceiver receiver{};
  receiver.hasSignal = 1;
  receiver.signalType = NCCL_PTR_HOST;
  receiver.signalPtr = data.data() + 1;
  receiver.signalHandle = &handle;
  receiver.signalDelta = 1;

  EXPECT_EQ(ncclRmaSocketProxyApplySignal(&receiver), ncclInternalError);
  for (unsigned char b : data) EXPECT_EQ(b, 0);
}

#if !NCCL_RMA_SOCKET_HIP_DEVICE_COPY
TEST_F(RmaSocketProgressRecverMicrotest, ApplySignal_UnalignedBarMappingIsRejectedBeforeCopy) {
  alignas(uint64_t) std::array<unsigned char, 16> data{};
  alignas(uint64_t) std::array<unsigned char, 17> bar{};
  auto handle = Scene::MakeGdrMappedMr(data.data(), data.size(), bar.data() + 1, gdr_mh_t{4});
  ncclRmaSocketProxyPeerReceiver receiver{};
  receiver.hasSignal = 1;
  receiver.signalType = NCCL_PTR_CUDA;
  receiver.signalPtr = data.data();
  receiver.signalHandle = &handle;
  ScopedHook copyFrom(g_wrapGdrCopyFromMapping, [](gdr_mh_t, void*, const void*, size_t) {
    ADD_FAILURE() << "unaligned mapping must be rejected before reading";
    return ncclSuccess;
  });
  ScopedHook copyTo(g_wrapGdrCopyToMapping, [](gdr_mh_t, void*, const void*, size_t) {
    ADD_FAILURE() << "unaligned mapping must be rejected before writing";
    return ncclSuccess;
  });

  EXPECT_EQ(ncclRmaSocketProxyApplySignal(&receiver), ncclInternalError);
  EXPECT_EQ(copyFrom.calls, 0);
  EXPECT_EQ(copyTo.calls, 0);
}
#else
TEST_F(RmaSocketProgressRecverMicrotest, ApplySignal_MisalignedSignalAddressIsRejectedBeforeCopy) {
  alignas(uint64_t) std::array<unsigned char, 24> data{};
  auto handle = Scene::MakeDeviceMr(data.data(), data.size());
  ncclRmaSocketProxyPeerReceiver receiver{};
  receiver.hasSignal = 1;
  receiver.signalType = NCCL_PTR_CUDA;
  receiver.signalPtr = data.data() + 1;
  receiver.signalHandle = &handle;
  rma_socket_test::ScopedHipDeviceCopy hip;

  EXPECT_EQ(ncclRmaSocketProxyApplySignal(&receiver), ncclInternalError);
  EXPECT_EQ(hip.copies(), 0);
}
#endif  // !NCCL_RMA_SOCKET_HIP_DEVICE_COPY

#if !NCCL_RMA_SOCKET_HIP_DEVICE_COPY
TEST_F(RmaSocketProgressRecverMicrotest, ApplySignal_AlignedMappingReadsAddsAndWritesSignal) {
  alignas(uint64_t) std::array<unsigned char, 16> data{};
  alignas(uint64_t) std::array<unsigned char, 16> bar{};
  auto handle = Scene::MakeGdrMappedMr(data.data(), data.size(), bar.data(), gdr_mh_t{5});
  ncclRmaSocketProxyPeerReceiver receiver{};
  receiver.hasSignal = 1;
  receiver.signalType = NCCL_PTR_CUDA;
  receiver.signalPtr = data.data();
  receiver.signalDelta = 5;
  receiver.signalHandle = &handle;
  ScopedHook copyFrom(g_wrapGdrCopyFromMapping,
                      [&bar](gdr_mh_t mh, void* host, const void* map, size_t size) {
                        EXPECT_EQ(mh.h, 5u);
                        EXPECT_EQ(map, bar.data());
                        EXPECT_EQ(size, sizeof(uint64_t));
                        *static_cast<uint64_t*>(host) = 10;
                        return ncclSuccess;
                      });
  ScopedHook copyTo(g_wrapGdrCopyToMapping, [&bar](gdr_mh_t mh, void* map, const void* host, size_t size) {
    EXPECT_EQ(mh.h, 5u);
    EXPECT_EQ(map, bar.data());
    EXPECT_EQ(size, sizeof(uint64_t));
    EXPECT_EQ(*static_cast<const uint64_t*>(host), 15u);
    return ncclSuccess;
  });

  EXPECT_EQ(ncclRmaSocketProxyApplySignal(&receiver), ncclSuccess);
  EXPECT_EQ(copyFrom.calls, 1);
  EXPECT_EQ(copyTo.calls, 1);
}
#else
TEST_F(RmaSocketProgressRecverMicrotest, ApplySignal_AlignedSignalIsReadAddedAndWrittenBackThroughHipCopies) {
  alignas(uint64_t) std::array<uint64_t, 2> data{{3, 10}};
  auto handle = Scene::MakeDeviceMr(data.data(), sizeof(data));
  ncclRmaSocketProxyPeerReceiver receiver{};
  receiver.hasSignal = 1;
  receiver.signalType = NCCL_PTR_CUDA;
  receiver.signalPtr = &data[1];
  receiver.signalDelta = 5;
  receiver.signalHandle = &handle;
  rma_socket_test::ScopedHipDeviceCopy hip;

  EXPECT_EQ(ncclRmaSocketProxyApplySignal(&receiver), ncclSuccess);
  ASSERT_EQ(g_hipMemcpyAsyncArgs.size(), 2u);
  // Read the device word into a host temporary, then write the sum back to the same word.
  EXPECT_EQ(g_hipMemcpyAsyncArgs[0].src, &data[1]);
  EXPECT_EQ(g_hipMemcpyAsyncArgs[0].bytes, sizeof(uint64_t));
  EXPECT_EQ(g_hipMemcpyAsyncArgs[1].dst, &data[1]);
  EXPECT_EQ(g_hipMemcpyAsyncArgs[1].bytes, sizeof(uint64_t));
  EXPECT_EQ(data[0], 3u);  // neighbouring word untouched
  EXPECT_EQ(data[1], 15u);
}
#endif  // !NCCL_RMA_SOCKET_HIP_DEVICE_COPY

TEST_F(RmaSocketProgressRecverMicrotest, ResetRecv_ReleasesTargetsAndRestoresControlState) {
  ncclRmaSocketProxyMrHandle data{};
  ncclRmaSocketProxyMrHandle signal{};
  data.recvActiveOps = 1;
  signal.recvActiveOps = 1;
  ncclRmaSocketProxyPeerReceiver receiver{};
  receiver.recvState = ncclRmaSocketProxyRecvStatePayload;
  receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeIput;
  receiver.controlMsgOffset = 4;
  receiver.recvPayloadOffset = 9;
  receiver.dataHandle = &data;
  receiver.signalHandle = &signal;
  receiver.hasSignal = 1;

  ncclRmaSocketProxyResetRecv(&receiver);

  EXPECT_EQ(data.recvActiveOps, 0);
  EXPECT_EQ(signal.recvActiveOps, 0);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlMsg);
  EXPECT_EQ(receiver.controlMsg.type, 0);
  EXPECT_EQ(receiver.controlMsgOffset, 0);
  EXPECT_EQ(receiver.recvPayloadOffset, 0u);
  EXPECT_EQ(receiver.dataHandle, nullptr);
  EXPECT_EQ(receiver.signalHandle, nullptr);
  EXPECT_EQ(receiver.hasSignal, 0);
}

TEST_F(RmaSocketProgressRecverMicrotest, ReleaseRecvMr_ZeroReferenceDoesNotUnderflow) {
  ncclRmaSocketProxyMrHandle handle{};
  handle.mrId = 4;

  ncclRmaSocketProxyReleaseRecvMr(&handle);
  ncclRmaSocketProxyReleaseRecvMr(nullptr);

  EXPECT_EQ(handle.recvActiveOps, 0);
}

TEST_F(RmaSocketProgressRecverMicrotest, CompleteRecvPayload_PutResetsReceiverAndGetResponseAdvancesWatermark) {
  Scene scene;
  auto& receiver = scene.receivers[0];
  receiver.recvState = ncclRmaSocketProxyRecvStatePayload;
  receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeIput;
  EXPECT_EQ(ncclRmaSocketProxyCompleteRecvPayload(&scene.comm, 0), ncclSuccess);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlMsg);

  receiver.recvState = ncclRmaSocketProxyRecvStatePayload;
  receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeRespondGetData;
  receiver.controlMsg.requestId = 77;
  EXPECT_EQ(ncclRmaSocketProxyCompleteRecvPayload(&scene.comm, 0), ncclSuccess);
  EXPECT_EQ(receiver.lastCompletedRequestGlobalId, 77u);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlMsg);
}

TEST_F(RmaSocketProgressRecverMicrotest, CompleteRecvPayload_UnknownTypeReturnsErrorWithoutReset) {
  Scene scene;
  auto& receiver = scene.receivers[0];
  receiver.recvState = ncclRmaSocketProxyRecvStatePayload;
  receiver.controlMsg.type = 99;

  EXPECT_EQ(ncclRmaSocketProxyCompleteRecvPayload(&scene.comm, 0), ncclInternalError);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStatePayload);
}

TEST_F(RmaSocketProgressRecverMicrotest, StartRecvPut_DataAndSignalResolveBeforePublishingAckState) {
  Scene scene;
  std::array<unsigned char, 16> data{};
  alignas(uint64_t) std::array<unsigned char, 16> signal{};
  std::array<unsigned char, 32> staging{};
  std::vector<ncclRmaSocketProxyMrHandle> handles{
      scene.MakeMr(data.data(), data.size(), NCCL_PTR_HOST, 2),
      scene.MakeMr(signal.data(), signal.size(), NCCL_PTR_CUDA, 3)};
  scene.LinkMrs(handles);
  auto& receiver = scene.receivers[0];
  receiver.buffer = staging.data();
  receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeIput;
  receiver.controlMsg.status = ncclSuccess;
  receiver.controlMsg.opFlags = NCCL_RMA_SOCKET_OP_HAS_SIGNAL;
  receiver.controlMsg.mrId = 2;
  receiver.controlMsg.size = 4;
  receiver.controlMsg.signalMrId = 3;
  receiver.controlMsg.signalOp = NCCL_NET_SIGNAL_OP_ADD;
  receiver.controlMsg.signalValue = 5;

  ASSERT_EQ(ncclRmaSocketProxyStartRecvPut(&scene.comm, 0), ncclSuccess);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlAck);
  EXPECT_EQ(receiver.controlAck, NCCL_RMA_SOCKET_CONTROL_ACK_MAGIC);
  EXPECT_EQ(receiver.dataHandle, &handles[0]);
  EXPECT_EQ(receiver.signalHandle, &handles[1]);
  ncclRmaSocketProxyResetRecv(&receiver);
}

TEST_F(RmaSocketProgressRecverMicrotest, StartRecvPut_InvalidWireFieldsOrMissingBufferAreRejected) {
  Scene scene;
  std::array<unsigned char, 8> data{};
  std::vector<ncclRmaSocketProxyMrHandle> handles{
      scene.MakeMr(data.data(), data.size(), NCCL_PTR_HOST, 2)};
  scene.LinkMrs(handles);
  auto& msg = scene.receivers[0].controlMsg;
  msg.size = static_cast<uint64_t>(INT_MAX) + 1;
  EXPECT_EQ(ncclRmaSocketProxyStartRecvPut(&scene.comm, 0), ncclRemoteError);
  msg.size = 1;
  msg.status = ncclRemoteError;
  EXPECT_EQ(ncclRmaSocketProxyStartRecvPut(&scene.comm, 0), ncclRemoteError);
  msg.status = ncclSuccess;
  msg.opFlags = 0x80;
  EXPECT_EQ(ncclRmaSocketProxyStartRecvPut(&scene.comm, 0), ncclRemoteError);
  msg.opFlags = 0;
  msg.mrId = 2;
  EXPECT_EQ(ncclRmaSocketProxyStartRecvPut(&scene.comm, 0), ncclInternalError);
  EXPECT_EQ(handles[0].recvActiveOps, 1);
  ncclRmaSocketProxyResetRecv(&scene.receivers[0]);
}

TEST_F(RmaSocketProgressRecverMicrotest, ProgressControlAck_PartialThenCompleteTransitionsToPayload) {
  ncclRmaSocketProxyPeerReceiver receiver{};
  receiver.recvState = ncclRmaSocketProxyRecvStateControlAck;
  bool complete = false;
  ScopedHook progress(g_ncclSocketProgress,
                      [&complete](int op, ncclSocket*, void*, int size, int* offset, bool* closed) {
                        EXPECT_EQ(op, NCCL_SOCKET_SEND);
                        *closed = false;
                        *offset = complete ? size : size - 1;
                        return ncclSuccess;
                      });

  EXPECT_EQ(ncclRmaSocketProxyProgressControlAck(&receiver, 0), ncclSuccess);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlAck);
  complete = true;
  EXPECT_EQ(ncclRmaSocketProxyProgressControlAck(&receiver, 0), ncclSuccess);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStatePayload);
}

TEST_F(RmaSocketProgressRecverMicrotest, ProgressControlAck_ClosedSocketReturnsRemoteError) {
  ncclRmaSocketProxyPeerReceiver receiver{};
  ScopedHook progress(g_ncclSocketProgress, [](int, ncclSocket*, void*, int, int*, bool* closed) {
    *closed = true;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclRmaSocketProxyProgressControlAck(&receiver, 1), ncclRemoteError);
}

TEST_F(RmaSocketProgressRecverMicrotest, HandleRespondGetData_ValidResponseResolvesDestinationAndStartsPayload) {
  Scene scene;
  std::array<unsigned char, 16> data{};
  std::array<unsigned char, 16> staging{};
  std::vector<ncclRmaSocketProxyMrHandle> handles{
      scene.MakeMr(data.data(), data.size(), NCCL_PTR_HOST, 8)};
  scene.LinkMrs(handles);
  auto& receiver = scene.receivers[0];
  receiver.buffer = staging.data();
  receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeRespondGetData;
  receiver.controlMsg.status = ncclSuccess;
  receiver.controlMsg.size = 4;
  receiver.controlMsg.mrId = 8;
  receiver.controlMsg.dstOff = 2;

  EXPECT_EQ(ncclRmaSocketProxyHandleRespondGetData(&scene.comm, 0), ncclSuccess);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStatePayload);
  EXPECT_EQ(receiver.dataPtr, data.data() + 2);
  ncclRmaSocketProxyResetRecv(&receiver);
}

TEST_F(RmaSocketProgressRecverMicrotest, HandleRespondGetData_ErrorOrInvalidPayloadIsRejected) {
  Scene scene;
  std::array<unsigned char, 8> data{};
  std::array<unsigned char, 8> staging{};
  // The MR claims more than INT_MAX bytes so the size guard, not the range check, rejects oversize replies.
  std::vector<ncclRmaSocketProxyMrHandle> handles{
      scene.MakeMr(data.data(), static_cast<size_t>(INT_MAX) + 1, NCCL_PTR_HOST, 8)};
  scene.LinkMrs(handles);
  auto& receiver = scene.receivers[0];
  receiver.buffer = staging.data();
  auto& msg = receiver.controlMsg;
  msg.mrId = 8;

  msg.status = ncclRemoteError;
  msg.size = 1;
  EXPECT_EQ(ncclRmaSocketProxyHandleRespondGetData(&scene.comm, 0), ncclRemoteError);
  msg.status = ncclSuccess;
  msg.size = 0;
  EXPECT_EQ(ncclRmaSocketProxyHandleRespondGetData(&scene.comm, 0), ncclRemoteError);
  msg.size = static_cast<uint64_t>(INT_MAX) + 1;
  EXPECT_EQ(ncclRmaSocketProxyHandleRespondGetData(&scene.comm, 0), ncclRemoteError);
  msg.size = 1;
  msg.opFlags = 1;
  EXPECT_EQ(ncclRmaSocketProxyHandleRespondGetData(&scene.comm, 0), ncclRemoteError);
  EXPECT_EQ(handles[0].recvActiveOps, 0);
  EXPECT_NE(receiver.recvState, ncclRmaSocketProxyRecvStatePayload);
}

TEST_F(RmaSocketProgressRecverMicrotest, HandleRespondGetData_MissingStagingBufferIsRejectedAfterResolvingMr) {
  Scene scene;
  std::array<unsigned char, 8> data{};
  std::vector<ncclRmaSocketProxyMrHandle> handles{
      scene.MakeMr(data.data(), data.size(), NCCL_PTR_HOST, 8)};
  scene.LinkMrs(handles);
  auto& receiver = scene.receivers[0];
  receiver.controlMsg.status = ncclSuccess;
  receiver.controlMsg.size = 1;
  receiver.controlMsg.mrId = 8;

  EXPECT_EQ(ncclRmaSocketProxyHandleRespondGetData(&scene.comm, 0), ncclInternalError);
  EXPECT_EQ(handles[0].recvActiveOps, 1);
  ncclRmaSocketProxyResetRecv(&receiver);
}

TEST_F(RmaSocketProgressRecverMicrotest, HandleRequestGetData_ValidRequestQueuesReplyAndResetsReceiver) {
  Scene scene;
  std::array<unsigned char, 16> source{};
  std::vector<ncclRmaSocketProxyMrHandle> handles{
      scene.MakeMr(source.data(), source.size(), NCCL_PTR_CUDA, 5)};
  scene.LinkMrs(handles);
  auto& receiver = scene.receivers[1];
  receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeRequestGetData;
  receiver.controlMsg.status = ncclSuccess;
  receiver.controlMsg.requestId = 33;
  receiver.controlMsg.mrId = 5;
  receiver.controlMsg.dstOff = 3;
  receiver.controlMsg.size = 4;
  receiver.controlMsgOffset = sizeof(receiver.controlMsg);

  ASSERT_EQ(ncclRmaSocketProxyHandleRequestGetData(&scene.comm, 1), ncclSuccess);
  const auto& sender = scene.senders[1];
  ASSERT_EQ(sender.count, 1);
  const auto& task = sender.tasks[sender.head];
  EXPECT_EQ(task.controlMsg.type, ncclRmaSocketProxyMsgTypeRespondGetData);
  EXPECT_EQ(task.controlMsg.requestId, 33u);
  EXPECT_EQ(task.controlMsg.status, ncclSuccess);
  EXPECT_EQ(task.srcPtr, source.data() + 3);
  EXPECT_EQ(task.srcHandle, &handles[0]);
  EXPECT_EQ(task.srcType, NCCL_PTR_CUDA);
  EXPECT_EQ(task.size, 4u);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlMsg);
  EXPECT_EQ(receiver.controlMsg.type, 0);
  EXPECT_EQ(receiver.controlMsgOffset, 0);
}

TEST_F(RmaSocketProgressRecverMicrotest, HandleRequestGetData_InvalidRequestQueuesErrorReplyWithoutPayload) {
  // The MR claims more than INT_MAX bytes, so only the clause each case breaks can reject it.
  constexpr size_t kMrSize = static_cast<size_t>(INT_MAX) + 2;
  struct Case {
    const char* name;
    uint32_t status;
    uint64_t mrId;
    uint64_t dstOff;
    uint64_t size;
    uint32_t opFlags;
  };
  const Case cases[] = {
      {"peer reported an error", ncclRemoteError, 5, 0, 1, 0},
      {"empty read", ncclSuccess, 5, 0, 0, 0},
      {"read over INT_MAX", ncclSuccess, 5, 0, static_cast<uint64_t>(INT_MAX) + 1, 0},
      {"opFlags set", ncclSuccess, 5, 0, 1, NCCL_RMA_SOCKET_OP_HAS_SIGNAL},
      {"unknown source MR", ncclSuccess, 404, 0, 1, 0},
      {"range past the MR end", ncclSuccess, 5, kMrSize, 1, 0},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    Scene scene;
    std::array<unsigned char, 8> data{};
    std::vector<ncclRmaSocketProxyMrHandle> handles{scene.MakeMr(data.data(), kMrSize, NCCL_PTR_HOST, 5)};
    scene.LinkMrs(handles);
    auto& receiver = scene.receivers[0];
    receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeRequestGetData;
    receiver.controlMsg.status = c.status;
    receiver.controlMsg.requestId = 10;
    receiver.controlMsg.mrId = c.mrId;
    receiver.controlMsg.dstOff = c.dstOff;
    receiver.controlMsg.size = c.size;
    receiver.controlMsg.opFlags = c.opFlags;
    receiver.controlMsgOffset = sizeof(receiver.controlMsg);

    ASSERT_EQ(ncclRmaSocketProxyHandleRequestGetData(&scene.comm, 0), ncclSuccess);
    ASSERT_EQ(scene.senders[0].count, 1);
    const auto& task = scene.senders[0].tasks[0];
    EXPECT_EQ(task.controlMsg.type, ncclRmaSocketProxyMsgTypeRespondGetData);
    EXPECT_EQ(task.controlMsg.status, ncclRemoteError);
    EXPECT_EQ(task.controlMsg.requestId, 10u);
    EXPECT_EQ(task.controlMsg.size, 0u);
    EXPECT_EQ(task.size, 0u);
    EXPECT_EQ(task.srcPtr, nullptr);
    EXPECT_EQ(task.srcHandle, nullptr);
    EXPECT_EQ(receiver.controlMsgOffset, 0);
  }
}

TEST_F(RmaSocketProgressRecverMicrotest, ProgressRecvControl_CloseAfterPartialMessageReturnsRemoteError) {
  Scene scene;
  ScopedHook progress(g_ncclSocketProgress, [](int, ncclSocket*, void*, int, int* offset, bool* closed) {
    *offset = 1;
    *closed = true;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclRmaSocketProxyProgressRecvControl(&scene.comm, 0), ncclRemoteError);
}

#if !NCCL_RMA_SOCKET_HIP_DEVICE_COPY
TEST_F(RmaSocketProgressRecverMicrotest, ProgressRecvPayload_CudaDestinationWritesChunkThroughGdrMapping) {
  Scene scene;
  std::array<unsigned char, 8> device{};
  std::array<unsigned char, 8> bar{};
  auto destination = Scene::MakeGdrMappedMr(device.data(), device.size(), bar.data(), gdr_mh_t{17});
  destination.recvActiveOps = 1;
  std::array<unsigned char, 4> staging{};
  auto& receiver = scene.receivers[0];
  receiver.recvState = ncclRmaSocketProxyRecvStatePayload;
  receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeRespondGetData;
  receiver.controlMsg.requestId = 55;
  receiver.controlMsg.size = staging.size();
  receiver.buffer = staging.data();
  receiver.dataPtr = device.data() + 3;
  receiver.dataType = NCCL_PTR_CUDA;
  receiver.dataHandle = &destination;
  ScopedHook progress(g_ncclSocketProgress, [](int op, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    EXPECT_EQ(op, NCCL_SOCKET_RECV);
    std::memset(ptr, 0x5a, size);
    *offset = size;
    *closed = false;
    return ncclSuccess;
  });
  ScopedHook copyTo(g_wrapGdrCopyToMapping, [&bar, &staging](gdr_mh_t mh, void* map, const void* host, size_t size) {
    EXPECT_EQ(mh.h, 17u);
    EXPECT_EQ(map, bar.data() + 3);
    EXPECT_EQ(host, staging.data());
    std::memcpy(map, host, size);
    return ncclSuccess;
  });

  ASSERT_EQ(ncclRmaSocketProxyProgressRecvPayload(&scene.comm, 0), ncclSuccess);
  EXPECT_EQ(copyTo.calls, 1);
  EXPECT_EQ(bar, (std::array<unsigned char, 8>{{0, 0, 0, 0x5a, 0x5a, 0x5a, 0x5a, 0}}));
  EXPECT_EQ(device, (std::array<unsigned char, 8>{}));
  EXPECT_EQ(receiver.lastCompletedRequestGlobalId, 55u);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlMsg);
  EXPECT_EQ(destination.recvActiveOps, 0);
}
#else
TEST_F(RmaSocketProgressRecverMicrotest, ProgressRecvPayload_CudaDestinationWritesChunkThroughHipCopy) {
  Scene scene;
  std::array<unsigned char, 8> device{};
  auto destination = Scene::MakeDeviceMr(device.data(), device.size());
  destination.recvActiveOps = 1;
  std::array<unsigned char, 4> staging{};
  auto& receiver = scene.receivers[0];
  receiver.recvState = ncclRmaSocketProxyRecvStatePayload;
  receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeRespondGetData;
  receiver.controlMsg.requestId = 55;
  receiver.controlMsg.size = staging.size();
  receiver.buffer = staging.data();
  receiver.dataPtr = device.data() + 3;
  receiver.dataType = NCCL_PTR_CUDA;
  receiver.dataHandle = &destination;
  rma_socket_test::ScopedHipDeviceCopy hip;
  ScopedHook progress(g_ncclSocketProgress, [](int op, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    EXPECT_EQ(op, NCCL_SOCKET_RECV);
    std::memset(ptr, 0x5a, size);
    *offset = size;
    *closed = false;
    return ncclSuccess;
  });

  ASSERT_EQ(ncclRmaSocketProxyProgressRecvPayload(&scene.comm, 0), ncclSuccess);
  ASSERT_EQ(g_hipMemcpyAsyncArgs.size(), 1u);
  EXPECT_EQ(g_hipMemcpyAsyncArgs[0].dst, device.data() + 3);
  EXPECT_EQ(g_hipMemcpyAsyncArgs[0].src, staging.data());
  EXPECT_EQ(g_hipMemcpyAsyncArgs[0].bytes, staging.size());
  EXPECT_EQ(device, (std::array<unsigned char, 8>{{0, 0, 0, 0x5a, 0x5a, 0x5a, 0x5a, 0}}));
  EXPECT_EQ(receiver.lastCompletedRequestGlobalId, 55u);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlMsg);
  EXPECT_EQ(destination.recvActiveOps, 0);
}
#endif  // !NCCL_RMA_SOCKET_HIP_DEVICE_COPY

TEST_F(RmaSocketProgressRecverMicrotest, ProgressRecvPayload_MultiChunkDataAdvancesDestinationAndCompletes) {
  Scene scene;
  const size_t payloadSize = NCCL_RMA_SOCKET_CHUNK_SIZE + 3;
  std::vector<unsigned char> destination(payloadSize);
  std::vector<unsigned char> staging(NCCL_RMA_SOCKET_CHUNK_SIZE);
  auto& receiver = scene.receivers[0];
  receiver.recvState = ncclRmaSocketProxyRecvStatePayload;
  receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeRespondGetData;
  receiver.controlMsg.requestId = 56;
  receiver.controlMsg.size = payloadSize;
  receiver.buffer = staging.data();
  receiver.dataPtr = destination.data();
  receiver.dataType = NCCL_PTR_HOST;
  int chunks = 0;
  ScopedHook progress(g_ncclSocketProgress,
                      [&chunks](int op, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
                        EXPECT_EQ(op, NCCL_SOCKET_RECV);
                        std::memset(ptr, chunks++ == 0 ? 0x11 : 0x22, size);
                        *offset = size;
                        *closed = false;
                        return ncclSuccess;
                      });

  ASSERT_EQ(ncclRmaSocketProxyProgressRecvPayload(&scene.comm, 0), ncclSuccess);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStatePayload);
  EXPECT_EQ(receiver.recvPayloadOffset, static_cast<size_t>(NCCL_RMA_SOCKET_CHUNK_SIZE));
  EXPECT_EQ(destination.front(), 0x11);
  EXPECT_EQ(destination[NCCL_RMA_SOCKET_CHUNK_SIZE - 1], 0x11);
  EXPECT_EQ(destination[NCCL_RMA_SOCKET_CHUNK_SIZE], 0);

  ASSERT_EQ(ncclRmaSocketProxyProgressRecvPayload(&scene.comm, 0), ncclSuccess);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlMsg);
  EXPECT_EQ(receiver.lastCompletedRequestGlobalId, 56u);
  EXPECT_EQ(destination[NCCL_RMA_SOCKET_CHUNK_SIZE], 0x22);
  EXPECT_EQ(destination.back(), 0x22);
}

TEST_F(RmaSocketProgressRecverMicrotest, ProgressRecvPayload_PartialOrClosedSocketDoesNotApplyData) {
  Scene scene;
  std::array<unsigned char, 4> destination{};
  destination.fill(0x7a);
  const auto unchanged = destination;
  std::array<unsigned char, 4> staging{};
  auto& receiver = scene.receivers[0];
  receiver.controlMsg.size = destination.size();
  receiver.buffer = staging.data();
  receiver.dataPtr = destination.data();
  receiver.dataType = NCCL_PTR_HOST;
  bool close = false;
  ScopedHook progress(g_ncclSocketProgress, [&close](int, ncclSocket*, void*, int size, int* offset, bool* closed) {
    *offset = size - 1;
    *closed = close;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclRmaSocketProxyProgressRecvPayload(&scene.comm, 0), ncclSuccess);
  EXPECT_EQ(receiver.recvPayloadOffset, 0u);
  EXPECT_EQ(destination, unchanged);
  close = true;
  EXPECT_EQ(ncclRmaSocketProxyProgressRecvPayload(&scene.comm, 0), ncclRemoteError);
  EXPECT_EQ(destination, unchanged);
}

TEST_F(RmaSocketProgressRecverMicrotest, ProgressPeerRecv_UnknownMessageReturnsRemoteErrorAndResetsState) {
  Scene scene;
  auto& receiver = scene.receivers[0];
  ScopedHook progress(g_ncclSocketProgress, [](int, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    auto* msg = static_cast<ncclRmaSocketProxyHeader*>(ptr);
    msg->type = 99;
    *offset = size;
    *closed = false;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclRmaSocketProxyProgressPeerRecv(&scene.comm, 0), ncclRemoteError);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlMsg);
  EXPECT_EQ(receiver.controlMsgOffset, 0);
}

TEST_F(RmaSocketProgressRecverMicrotest, ProgressPeerRecv_PartialControlMessageReturnsSuccessAndKeepsProgress) {
  Scene scene;
  auto& receiver = scene.receivers[0];
  ScopedHook progress(g_ncclSocketProgress, [](int, ncclSocket*, void*, int size, int* offset, bool* closed) {
    *offset = size - 1;
    *closed = false;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclRmaSocketProxyProgressPeerRecv(&scene.comm, 0), ncclSuccess);
  EXPECT_EQ(receiver.controlMsgOffset, static_cast<int>(sizeof(receiver.controlMsg)) - 1);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlMsg);
}

TEST_F(RmaSocketProgressRecverMicrotest, ProgressPeerRecv_CleanControlCloseMarksPeerClosed) {
  Scene scene;
  ScopedHook progress(g_ncclSocketProgress, [](int, ncclSocket*, void*, int, int* offset, bool* closed) {
    *offset = 0;
    *closed = true;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclRmaSocketProxyProgressPeerRecv(&scene.comm, 0), ncclSuccess);
  EXPECT_EQ(scene.receivers[0].recvState, ncclRmaSocketProxyRecvStateClosed);
}

TEST_F(RmaSocketProgressRecverMicrotest, ProgressPeerRecv_PutControlRunsAckAndCompletesEmptyPut) {
  Scene scene;
  int calls = 0;
  ScopedHook progress(g_ncclSocketProgress,
                      [&calls](int op, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
                        ++calls;
                        *closed = false;
                        *offset = size;
                        if (op == NCCL_SOCKET_RECV) {
                          auto* msg = static_cast<ncclRmaSocketProxyHeader*>(ptr);
                          msg->type = ncclRmaSocketProxyMsgTypeIput;
                          msg->status = ncclSuccess;
                          msg->size = 0;
                        }
                        return ncclSuccess;
                      });

  EXPECT_EQ(ncclRmaSocketProxyProgressPeerRecv(&scene.comm, 0), ncclSuccess);
  EXPECT_EQ(calls, 2);
  EXPECT_EQ(scene.receivers[0].recvState, ncclRmaSocketProxyRecvStateControlMsg);
}

TEST_F(RmaSocketProgressRecverMicrotest, ProgressPeerRecv_GetRequestControlQueuesDataResponse) {
  Scene scene;
  std::array<unsigned char, 8> source{};
  std::vector<ncclRmaSocketProxyMrHandle> handles{
      scene.MakeMr(source.data(), source.size(), NCCL_PTR_HOST, 6)};
  scene.LinkMrs(handles);
  ScopedHook progress(g_ncclSocketProgress, [](int op, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
    EXPECT_EQ(op, NCCL_SOCKET_RECV);
    auto* msg = static_cast<ncclRmaSocketProxyHeader*>(ptr);
    msg->type = ncclRmaSocketProxyMsgTypeRequestGetData;
    msg->status = ncclSuccess;
    msg->requestId = 12;
    msg->mrId = 6;
    msg->dstOff = 1;
    msg->size = 2;
    *offset = size;
    *closed = false;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclRmaSocketProxyProgressPeerRecv(&scene.comm, 0), ncclSuccess);
  EXPECT_EQ(progress.calls, 1);
  ASSERT_EQ(scene.senders[0].count, 1);
  const auto& task = scene.senders[0].tasks[0];
  EXPECT_EQ(task.controlMsg.type, ncclRmaSocketProxyMsgTypeRespondGetData);
  EXPECT_EQ(task.controlMsg.status, ncclSuccess);
  EXPECT_EQ(task.controlMsg.requestId, 12u);
  EXPECT_EQ(task.srcPtr, source.data() + 1);
  EXPECT_EQ(task.srcHandle, &handles[0]);
  EXPECT_EQ(task.size, 2u);
  EXPECT_EQ(scene.receivers[0].recvState, ncclRmaSocketProxyRecvStateControlMsg);
  EXPECT_EQ(scene.receivers[0].controlMsgOffset, 0);
}

TEST_F(RmaSocketProgressRecverMicrotest, ProgressPeerRecv_GetResponseControlReceivesAndPublishesPayload) {
  Scene scene;
  std::array<unsigned char, 4> data{};
  std::array<unsigned char, 4> staging{};
  std::vector<ncclRmaSocketProxyMrHandle> handles{
      scene.MakeMr(data.data(), data.size(), NCCL_PTR_HOST, 6)};
  scene.LinkMrs(handles);
  scene.receivers[0].buffer = staging.data();
  int calls = 0;
  ScopedHook progress(g_ncclSocketProgress,
                      [&calls](int, ncclSocket*, void* ptr, int size, int* offset, bool* closed) {
                        if (calls++ == 0) {
                          auto* msg = static_cast<ncclRmaSocketProxyHeader*>(ptr);
                          msg->type = ncclRmaSocketProxyMsgTypeRespondGetData;
                          msg->status = ncclSuccess;
                          msg->requestId = 13;
                          msg->mrId = 6;
                          msg->size = 4;
                        } else {
                          std::memset(ptr, 0x2a, size);
                        }
                        *offset = size;
                        *closed = false;
                        return ncclSuccess;
                      });

  EXPECT_EQ(ncclRmaSocketProxyProgressPeerRecv(&scene.comm, 0), ncclSuccess);
  EXPECT_EQ(data, (std::array<unsigned char, 4>{{0x2a, 0x2a, 0x2a, 0x2a}}));
  EXPECT_EQ(scene.receivers[0].lastCompletedRequestGlobalId, 13u);
  EXPECT_EQ(scene.receivers[0].recvState, ncclRmaSocketProxyRecvStateControlMsg);
}

TEST_F(RmaSocketProgressRecverMicrotest, ProgressPeerRecv_FailedSignalResolutionReleasesDataReference) {
  Scene scene;
  std::array<char, 16> data{};
  std::array<char, 16> staging{};
  auto handle = Scene::MakeMr(data.data(), data.size(), NCCL_PTR_HOST, 47);
  scene.comm.mrHead = &handle;
  scene.receivers[1].buffer = staging.data();
  ScopedHook progress(g_ncclSocketProgress, [&](int operation, ncclSocket* socket, void* buffer,
                                               int size, int* offset, bool* closed) {
    EXPECT_EQ(operation, NCCL_SOCKET_RECV);
    EXPECT_EQ(socket, &scene.receivers[1].sock);
    auto* message = static_cast<ncclRmaSocketProxyHeader*>(buffer);
    message->type = ncclRmaSocketProxyMsgTypeIput;
    message->status = ncclSuccess;
    message->mrId = 47;
    message->size = 8;
    message->opFlags = NCCL_RMA_SOCKET_OP_HAS_SIGNAL;
    message->signalMrId = 99;
    message->signalOp = NCCL_NET_SIGNAL_OP_INC;
    *offset = size;
    *closed = false;
    return ncclSuccess;
  });

  EXPECT_EQ(ncclRmaSocketProxyProgressPeerRecv(&scene.comm, 1), ncclInvalidUsage);
  EXPECT_EQ(progress.calls, 1);
  EXPECT_EQ(handle.recvActiveOps, 0);
  EXPECT_EQ(scene.receivers[1].dataHandle, nullptr);
  EXPECT_EQ(scene.receivers[1].recvState, ncclRmaSocketProxyRecvStateControlMsg);
  EXPECT_EQ(scene.receivers[1].controlMsgOffset, 0);
}

#if !NCCL_RMA_SOCKET_HIP_DEVICE_COPY
TEST_F(RmaSocketProgressRecverMicrotest, ProgressPeerRecv_SignalReadFailureStopsWriteAndReleasesBothReferences) {
  Scene scene;
  alignas(uint64_t) std::array<char, 16> device{};
  alignas(uint64_t) std::array<char, 16> bar{};
  auto handle = Scene::MakeGdrMappedMr(device.data(), device.size(), bar.data(), gdr_mh_t{51});
  handle.recvActiveOps = 2;
  auto& receiver = scene.receivers[1];
  receiver.recvState = ncclRmaSocketProxyRecvStatePayload;
  receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeIput;
  receiver.dataHandle = &handle;
  receiver.signalHandle = &handle;
  receiver.signalPtr = device.data() + 8;
  receiver.signalType = NCCL_PTR_CUDA;
  receiver.signalDelta = 7;
  receiver.hasSignal = 1;
  ScopedHook read(g_wrapGdrCopyFromMapping, [&](gdr_mh_t mapping, void*, const void* source, size_t size) {
    EXPECT_EQ(mapping.h, 51u);
    EXPECT_EQ(source, bar.data() + 8);
    EXPECT_EQ(size, sizeof(uint64_t));
    return ncclSystemError;
  });
  ScopedHook write(g_wrapGdrCopyToMapping, [](gdr_mh_t, void*, const void*, size_t) { return ncclSuccess; });

  EXPECT_EQ(ncclRmaSocketProxyProgressPeerRecv(&scene.comm, 1), ncclSystemError);
  EXPECT_EQ(read.calls, 1);
  EXPECT_EQ(write.calls, 0);
  EXPECT_EQ(handle.recvActiveOps, 0);
  EXPECT_EQ(receiver.dataHandle, nullptr);
  EXPECT_EQ(receiver.signalHandle, nullptr);
  EXPECT_EQ(receiver.hasSignal, 0);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlMsg);
}
#else
TEST_F(RmaSocketProgressRecverMicrotest, ProgressPeerRecv_SignalReadFailureStopsWriteAndReleasesBothReferences) {
  Scene scene;
  alignas(uint64_t) std::array<char, 16> device{};
  auto handle = Scene::MakeDeviceMr(device.data(), device.size());
  handle.recvActiveOps = 2;
  auto& receiver = scene.receivers[1];
  receiver.recvState = ncclRmaSocketProxyRecvStatePayload;
  receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeIput;
  receiver.dataHandle = &handle;
  receiver.signalHandle = &handle;
  receiver.signalPtr = device.data() + 8;
  receiver.signalType = NCCL_PTR_CUDA;
  receiver.signalDelta = 7;
  receiver.hasSignal = 1;
  rma_socket_test::ScopedHipDeviceCopy hip;
  hip.copyResult = hipErrorInvalidValue;  // the device read fails, so the write-back must never be issued

  EXPECT_EQ(ncclRmaSocketProxyProgressPeerRecv(&scene.comm, 1), ncclUnhandledCudaError);
  EXPECT_EQ(hip.copies(), 1);
  EXPECT_EQ(handle.recvActiveOps, 0);
  EXPECT_EQ(receiver.dataHandle, nullptr);
  EXPECT_EQ(receiver.signalHandle, nullptr);
  EXPECT_EQ(receiver.hasSignal, 0);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlMsg);
}
#endif  // !NCCL_RMA_SOCKET_HIP_DEVICE_COPY

#if !NCCL_RMA_SOCKET_HIP_DEVICE_COPY
TEST_F(RmaSocketProgressRecverMicrotest, ProgressPeerRecv_SignalWriteFailurePropagatesAndReleasesReference) {
  Scene scene;
  uint64_t device = 0;
  uint64_t bar = UINT64_MAX - 2;
  auto handle = Scene::MakeGdrMappedMr(&device, sizeof(device), &bar, gdr_mh_t{53});
  handle.recvActiveOps = 1;
  auto& receiver = scene.receivers[1];
  receiver.recvState = ncclRmaSocketProxyRecvStatePayload;
  receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeIput;
  receiver.signalHandle = &handle;
  receiver.signalPtr = &device;
  receiver.signalType = NCCL_PTR_CUDA;
  receiver.signalDelta = 7;
  receiver.hasSignal = 1;
  ScopedHook read(g_wrapGdrCopyFromMapping, [&](gdr_mh_t, void* destination, const void* source, size_t size) {
    std::memcpy(destination, source, size);
    return ncclSuccess;
  });
  ScopedHook write(g_wrapGdrCopyToMapping, [&](gdr_mh_t mapping, void* destination, const void* source, size_t size) {
    EXPECT_EQ(mapping.h, 53u);
    EXPECT_EQ(destination, &bar);
    EXPECT_EQ(size, sizeof(uint64_t));
    EXPECT_EQ(*static_cast<const uint64_t*>(source), 4u);
    return ncclRemoteError;
  });

  EXPECT_EQ(ncclRmaSocketProxyProgressPeerRecv(&scene.comm, 1), ncclRemoteError);
  EXPECT_EQ(read.calls, 1);
  EXPECT_EQ(write.calls, 1);
  EXPECT_EQ(handle.recvActiveOps, 0);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlMsg);
}
#else
TEST_F(RmaSocketProgressRecverMicrotest, ProgressPeerRecv_SignalWriteFailurePropagatesAndReleasesReference) {
  Scene scene;
  uint64_t device = UINT64_MAX - 2;
  auto handle = Scene::MakeDeviceMr(&device, sizeof(device));
  handle.recvActiveOps = 1;
  auto& receiver = scene.receivers[1];
  receiver.recvState = ncclRmaSocketProxyRecvStatePayload;
  receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeIput;
  receiver.signalHandle = &handle;
  receiver.signalPtr = &device;
  receiver.signalType = NCCL_PTR_CUDA;
  receiver.signalDelta = 7;
  receiver.hasSignal = 1;
  rma_socket_test::ScopedHipDeviceCopy hip;
  hip.copyResult = hipErrorInvalidValue;
  hip.successfulCopies = 1;  // read succeeds, write-back fails

  EXPECT_EQ(ncclRmaSocketProxyProgressPeerRecv(&scene.comm, 1), ncclUnhandledCudaError);
  EXPECT_EQ(hip.copies(), 2);
  EXPECT_EQ(device, UINT64_MAX - 2);  // the failed write left the signal word untouched
  EXPECT_EQ(handle.recvActiveOps, 0);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlMsg);
}
#endif  // !NCCL_RMA_SOCKET_HIP_DEVICE_COPY

TEST_F(RmaSocketProgressRecverMicrotest, ProgressPeerRecv_SocketErrorResetsPayloadWithoutPublishingCompletion) {
  Scene scene;
  std::array<char, 8> data{};
  std::array<char, 8> staging{};
  auto handle = Scene::MakeMr(data.data(), data.size(), NCCL_PTR_HOST, 59);
  handle.recvActiveOps = 1;
  auto& receiver = scene.receivers[1];
  receiver.recvState = ncclRmaSocketProxyRecvStatePayload;
  receiver.controlMsg.type = ncclRmaSocketProxyMsgTypeRespondGetData;
  receiver.controlMsg.size = data.size();
  receiver.controlMsg.requestId = 83;
  receiver.lastCompletedRequestGlobalId = 79;
  receiver.dataHandle = &handle;
  receiver.dataPtr = data.data();
  receiver.dataType = NCCL_PTR_HOST;
  receiver.buffer = staging.data();
  ScopedHook progress(g_ncclSocketProgress, [](int, ncclSocket*, void*, int, int*, bool*) {
    return ncclSystemError;
  });

  EXPECT_EQ(ncclRmaSocketProxyProgressPeerRecv(&scene.comm, 1), ncclSystemError);
  EXPECT_EQ(progress.calls, 1);
  EXPECT_EQ(handle.recvActiveOps, 0);
  EXPECT_EQ(receiver.lastCompletedRequestGlobalId, 79u);
  EXPECT_EQ(receiver.recvState, ncclRmaSocketProxyRecvStateControlMsg);
  EXPECT_EQ(receiver.recvChunkSize, 0);
  EXPECT_EQ(receiver.recvChunkOffset, 0);
  EXPECT_EQ(receiver.recvPayloadOffset, 0u);
}

}  // namespace
