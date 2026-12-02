// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <libdrm/amdgpu_drm.h>

#include "lib/aqlprofile/core/drm_cu_bitmap.hpp"

namespace
{
namespace fs = std::filesystem;
using Device = aql_profile::render_query_result<drm_amdgpu_info_device>;
using Status = aql_profile::render_query_status;

class drm_cu_bitmap : public ::testing::Test
{
protected:
    void SetUp() override
    {
        auto        pattern   = (fs::temp_directory_path() / "aqlprofile-drm-XXXXXX").string();
        const auto* directory = mkdtemp(pattern.data());
        ASSERT_NE(directory, nullptr);
        root = directory;
        fs::create_directories(root / "pci/0001:03:00.0/drm/renderD129");
        fs::create_directories(root / "pci/0001:04:00.0/drm/renderD130");
        agent.domain               = 1;
        agent.bdf_id               = 0x400;
        agent.cu_num               = 56;
        agent.se_num               = 4;
        agent.shader_arrays_per_se = 2;
    }

    void TearDown() override
    {
        auto error = std::error_code{};
        if(!root.empty()) fs::remove_all(root, error);
        EXPECT_FALSE(error) << error.message();
    }

    drm_amdgpu_info_device make_device(uint32_t mask) const
    {
        auto device                         = drm_amdgpu_info_device{};
        device.cu_active_number             = agent.cu_num;
        device.num_shader_engines           = agent.se_num;
        device.num_shader_arrays_per_engine = agent.shader_arrays_per_se;
        device.cu_bitmap[0][0]              = mask;
        return device;
    }

    bool populate()
    {
        return aql_profile::populate_device_cu_bitmap(
            agent, root / "pci", root / "render", query.AsStdFunction());
    }

    bool populate_unknown_device()
    {
        fs::create_directories(root / "render/renderD129");
        fs::create_directories(root / "render/renderD130");
        return aql_profile::populate_unique_topology_cu_bitmap(
            agent, root / "render", query.AsStdFunction());
    }

    fs::path                                                                root;
    AgentInfo                                                               agent{};
    ::testing::StrictMock<::testing::MockFunction<Device(const fs::path&)>> query;
};
}  // namespace

TEST_F(drm_cu_bitmap, SelectsRequestedDeviceAmongIdenticalTopologies)
{
    EXPECT_CALL(query, Call(root / "render/renderD130"))
        .WillOnce(::testing::Return(Device{Status::available, make_device(0xfcu)}));
    ASSERT_TRUE(populate());
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0xfcu);

    agent.bdf_id = 0x300;
    EXPECT_CALL(query, Call(root / "render/renderD129"))
        .WillOnce(::testing::Return(Device{Status::available, make_device(0x3fu)}));
    ASSERT_TRUE(populate());
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0x3fu);
}

TEST_F(drm_cu_bitmap, MissingDeviceDoesNotQueryAnotherBoard)
{
    agent.bdf_id = 0x500;
    EXPECT_FALSE(populate());
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0u);
}

TEST_F(drm_cu_bitmap, KnownIdentityRejectsForeignDriver)
{
    agent.cu_bitmap.bits[0][0] = 0xfcu;
    EXPECT_CALL(query, Call(root / "render/renderD130"))
        .WillOnce(::testing::Return(Device{Status::foreign_driver, {}}));
    EXPECT_FALSE(populate());
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0xfcu);
}

TEST_F(drm_cu_bitmap, MissingRootsFailWithoutQueryingDevices)
{
    EXPECT_FALSE(aql_profile::populate_device_cu_bitmap(
        agent, root / "missing-pci", root / "render", query.AsStdFunction()));
    EXPECT_FALSE(aql_profile::populate_unique_topology_cu_bitmap(
        agent, root / "missing-render", query.AsStdFunction()));
}

TEST_F(drm_cu_bitmap, QueryFailureLeavesBitmapUnavailable)
{
    agent.cu_bitmap.bits[0][0] = 0xfcu;
    agent.cu_bitmap.bits[3][3] = 0x3fu;
    EXPECT_CALL(query, Call(root / "render/renderD130")).WillOnce(::testing::Return(Device{}));
    EXPECT_FALSE(populate());
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0xfcu);
    EXPECT_EQ(agent.cu_bitmap.bits[3][3], 0x3fu);
}

TEST_F(drm_cu_bitmap, SuccessfulLookupCopiesEveryBitmapCell)
{
    auto device = make_device(0u);
    for(uint32_t row = 0; row < AQLPROFILE_DRM_CU_BITMAP_NUM_SE; ++row)
        for(uint32_t column = 0; column < AQLPROFILE_DRM_CU_BITMAP_NUM_SA_PER_SE; ++column)
            device.cu_bitmap[row][column] = 1u << (row * 4 + column);
    EXPECT_CALL(query, Call(root / "render/renderD130"))
        .WillOnce(::testing::Return(Device{Status::available, device}));
    ASSERT_TRUE(populate());
    for(uint32_t row = 0; row < AQLPROFILE_DRM_CU_BITMAP_NUM_SE; ++row)
        for(uint32_t column = 0; column < AQLPROFILE_DRM_CU_BITMAP_NUM_SA_PER_SE; ++column)
            EXPECT_EQ(agent.cu_bitmap.bits[row][column], device.cu_bitmap[row][column]);
}

TEST_F(drm_cu_bitmap, LegacyDispatchSkipsPreGfx11AndPaddedGfx1250)
{
    agent.cu_bitmap.bits[0][0] = 0x3fu;
    for(const auto family :
        {aql_profile::GFX9_GPU_ID, aql_profile::GFX10_GPU_ID, aql_profile::MI450_GPU_ID})
        for(const auto identity :
            {aql_profile::pci_identity::known, aql_profile::pci_identity::unknown})
            EXPECT_TRUE(aql_profile::populate_legacy_cu_bitmap(
                agent, family, identity, root / "pci", root / "render", query.AsStdFunction()));
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0x3fu);
}

TEST_F(drm_cu_bitmap, LegacyKnownIdentityUsesExactPciLookup)
{
    EXPECT_CALL(query, Call(root / "render/renderD130"))
        .WillOnce(::testing::Return(Device{Status::available, make_device(0xfcu)}));
    ASSERT_TRUE(aql_profile::populate_legacy_cu_bitmap(agent,
                                                       aql_profile::GFX12_GPU_ID,
                                                       aql_profile::pci_identity::known,
                                                       root / "pci",
                                                       root / "render",
                                                       query.AsStdFunction()));
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0xfcu);
}

TEST_F(drm_cu_bitmap, LegacyUnknownIdentityRecoversUniqueTopology)
{
    fs::create_directories(root / "render/renderD130");
    agent.bdf_id = 0x500;
    EXPECT_CALL(query, Call(root / "render/renderD130"))
        .WillOnce(::testing::Return(Device{Status::available, make_device(0xfcu)}));
    ASSERT_TRUE(aql_profile::populate_legacy_cu_bitmap(agent,
                                                       aql_profile::GFX11_GPU_ID,
                                                       aql_profile::pci_identity::unknown,
                                                       root / "pci",
                                                       root / "render",
                                                       query.AsStdFunction()));
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0xfcu);
}

TEST_F(drm_cu_bitmap, DriverQueryRetriesInterruptedIoctlsAndCopiesDeviceInfo)
{
    ::testing::StrictMock<::testing::MockFunction<int(int, unsigned long, void*)>> call;
    auto sequence = ::testing::InSequence{};
    EXPECT_CALL(call, Call(7, DRM_IOCTL_VERSION, ::testing::_))
        .WillOnce([](int, unsigned long, void*) {
            errno = EINTR;
            return -1;
        })
        .WillOnce([](int, unsigned long, void* argument) {
            auto& version = *static_cast<drm_version*>(argument);
            std::strcpy(version.name, "amdgpu");
            return 0;
        });
    EXPECT_CALL(call, Call(7, DRM_IOCTL_AMDGPU_INFO, ::testing::_))
        .WillOnce([](int, unsigned long, void*) {
            errno = EINTR;
            return -1;
        })
        .WillOnce([&](int, unsigned long, void* argument) {
            auto& request = *static_cast<drm_amdgpu_info*>(argument);
            EXPECT_EQ(request.query, AMDGPU_INFO_DEV_INFO);
            EXPECT_EQ(request.return_size, sizeof(drm_amdgpu_info_device));
            // NOLINTNEXTLINE(performance-no-int-to-ptr): DRM uAPI encodes the output pointer.
            *reinterpret_cast<drm_amdgpu_info_device*>(request.return_pointer) = make_device(0xfcu);
            return 0;
        });
    const auto device = aql_profile::query_render_device_info(7, call.AsStdFunction());
    EXPECT_EQ(device.status, Status::available);
    EXPECT_EQ(device.info.cu_bitmap[0][0], 0xfcu);
}

TEST_F(drm_cu_bitmap, ForeignDriverDoesNotQueryAmdgpuInfo)
{
    ::testing::StrictMock<::testing::MockFunction<int(int, unsigned long, void*)>> call;
    EXPECT_CALL(call, Call(7, DRM_IOCTL_VERSION, ::testing::_))
        .WillOnce([](int, unsigned long, void* argument) {
            std::strcpy(static_cast<drm_version*>(argument)->name, "i915");
            return 0;
        });
    EXPECT_EQ(aql_profile::query_render_device_info(7, call.AsStdFunction()).status,
              Status::foreign_driver);
}

TEST_F(drm_cu_bitmap, FailedDriverQueryIsUnavailable)
{
    ::testing::StrictMock<::testing::MockFunction<int(int, unsigned long, void*)>> call;
    EXPECT_CALL(call, Call(7, DRM_IOCTL_VERSION, ::testing::_))
        .WillOnce([](int, unsigned long, void*) {
            errno = EIO;
            return -1;
        });
    EXPECT_EQ(aql_profile::query_render_device_info(7, call.AsStdFunction()).status,
              Status::unavailable);
}

TEST_F(drm_cu_bitmap, FailedDeviceInfoQueryIsUnavailable)
{
    ::testing::StrictMock<::testing::MockFunction<int(int, unsigned long, void*)>> call;
    auto sequence = ::testing::InSequence{};
    EXPECT_CALL(call, Call(7, DRM_IOCTL_VERSION, ::testing::_))
        .WillOnce([](int, unsigned long, void* argument) {
            std::strcpy(static_cast<drm_version*>(argument)->name, "amdgpu");
            return 0;
        });
    EXPECT_CALL(call, Call(7, DRM_IOCTL_AMDGPU_INFO, ::testing::_))
        .WillOnce([](int, unsigned long, void*) {
            errno = EIO;
            return -1;
        });
    EXPECT_EQ(aql_profile::query_render_device_info(7, call.AsStdFunction()).status,
              Status::unavailable);
}

TEST_F(drm_cu_bitmap, TopologyMismatchDoesNotCopyMask)
{
    auto device             = make_device(0xffu);
    device.cu_active_number = 60;
    EXPECT_CALL(query, Call(root / "render/renderD130"))
        .WillOnce(::testing::Return(Device{Status::available, device}));
    EXPECT_FALSE(populate());
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0u);
}

TEST_F(drm_cu_bitmap, NonRenderNodesAreIgnored)
{
    fs::remove_all(root / "pci/0001:04:00.0/drm/renderD130");
    fs::create_directories(root / "pci/0001:04:00.0/drm/card1");
    EXPECT_FALSE(populate());
}

TEST_F(drm_cu_bitmap, NonzeroDeviceAndFunctionSelectTheRequestedPciPath)
{
    fs::create_directories(root / "pci/0001:01:15.1/drm/renderD131");
    agent.bdf_id = 0x1a9;
    EXPECT_CALL(query, Call(root / "render/renderD131"))
        .WillOnce(::testing::Return(Device{Status::available, make_device(0xfcu)}));
    ASSERT_TRUE(populate());
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0xfcu);
}

TEST_F(drm_cu_bitmap, ExactDomainAndHexBusSelectTheRequestedDevice)
{
    agent.domain = 2;
    EXPECT_FALSE(populate());
    agent.domain = 1;
    agent.bdf_id = 0xc300;
    fs::create_directories(root / "pci/0001:c3:00.0/drm/renderD132");
    EXPECT_CALL(query, Call(root / "render/renderD132"))
        .WillOnce(::testing::Return(Device{Status::available, make_device(0xfcu)}));
    ASSERT_TRUE(populate());
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0xfcu);
}

TEST_F(drm_cu_bitmap, UnknownIdentityUsesTheOnlyMatchingTopology)
{
    auto other             = make_device(0x3fu);
    other.cu_active_number = 60;
    EXPECT_CALL(query, Call(root / "render/renderD129"))
        .WillOnce(::testing::Return(Device{Status::available, other}));
    EXPECT_CALL(query, Call(root / "render/renderD130"))
        .WillOnce(::testing::Return(Device{Status::available, make_device(0xfcu)}));
    ASSERT_TRUE(populate_unknown_device());
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0xfcu);
}

TEST_F(drm_cu_bitmap, UnknownIdentityRejectsTwoMatchingBoards)
{
    EXPECT_CALL(query, Call(root / "render/renderD129"))
        .WillOnce(::testing::Return(Device{Status::available, make_device(0x3fu)}));
    EXPECT_CALL(query, Call(root / "render/renderD130"))
        .WillOnce(::testing::Return(Device{Status::available, make_device(0xfcu)}));
    EXPECT_FALSE(populate_unknown_device());
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0u);
}

TEST_F(drm_cu_bitmap, UnknownIdentityRejectsUnreadableNodes)
{
    EXPECT_CALL(query, Call(root / "render/renderD129")).WillOnce(::testing::Return(Device{}));
    EXPECT_CALL(query, Call(root / "render/renderD130"))
        .Times(::testing::AtMost(1))
        .WillOnce(::testing::Return(Device{Status::available, make_device(0xfcu)}));
    EXPECT_FALSE(populate_unknown_device());
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0u);
}

TEST_F(drm_cu_bitmap, UnknownIdentityWithNoMatchingBoardKeepsBitmapUnavailable)
{
    auto other             = make_device(0xffu);
    other.cu_active_number = 60;
    EXPECT_CALL(query, Call(root / "render/renderD129"))
        .WillOnce(::testing::Return(Device{Status::available, other}));
    EXPECT_CALL(query, Call(root / "render/renderD130"))
        .WillOnce(::testing::Return(Device{Status::available, other}));
    EXPECT_FALSE(populate_unknown_device());
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0u);
}

TEST_F(drm_cu_bitmap, UnknownIdentityIgnoresForeignGraphicsDrivers)
{
    EXPECT_CALL(query, Call(root / "render/renderD129"))
        .WillOnce(::testing::Return(Device{Status::foreign_driver, {}}));
    EXPECT_CALL(query, Call(root / "render/renderD130"))
        .WillOnce(::testing::Return(Device{Status::available, make_device(0xfcu)}));
    ASSERT_TRUE(populate_unknown_device());
    EXPECT_EQ(agent.cu_bitmap.bits[0][0], 0xfcu);
}
