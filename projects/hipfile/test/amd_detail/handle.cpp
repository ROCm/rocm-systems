/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "context.h"
#include "direct-io-alignment.h"
#include "file.h"
#include "hipfile-test.h"
#include "hipfile-warnings.h"
#include "hipfile.h"
#include "invalid-enum.h"
#include "mmountinfo.h"
#include "mountinfo.h"
#include "msys.h"
#include "state.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <linux/stat.h>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <sys/eventfd.h>
#include <system_error>

using namespace hipFile;
using namespace testing;
using namespace std;

// Put tests inside the macros to suppress the global constructor
// warnings
HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

// statx() result for a regular file, the default for file registration
static struct statx
regular_file_statx()
{
    struct statx stxbuf {};
    stxbuf.stx_mask = STATX_TYPE | STATX_MODE;
    stxbuf.stx_mode = S_IFREG;
    return stxbuf;
}

#ifdef STATX_DIOALIGN
TEST(DirectIoAlignment, MatchesNativeStatxFields)
{
    constexpr uint32_t memoryAlignment{512};
    constexpr uint32_t offsetAlignment{1024};
    auto               stx = regular_file_statx();
    stx.stx_mask |= STATX_DIOALIGN;
    stx.stx_dio_mem_align    = memoryAlignment;
    stx.stx_dio_offset_align = offsetAlignment;

    const auto alignments = directIoAlignment(stx);
    EXPECT_EQ(alignments.stx_dio_mem_align, stx.stx_dio_mem_align);
    EXPECT_EQ(alignments.stx_dio_offset_align, stx.stx_dio_offset_align);
}
#endif

TEST(DirectIoAlignment, IgnoresUnreportedAlignments)
{
    auto       stx   = regular_file_statx();
    const auto bytes = std::as_writable_bytes(std::span<struct statx, 1>{&stx, 1});
    std::ranges::fill(bytes.subspan<dioAlignmentOffset, sizeof(DioAlignments)>(), std::byte{1});

    const auto alignments = directIoAlignment(stx);
    EXPECT_EQ(alignments.stx_dio_mem_align, 4096);
    EXPECT_EQ(alignments.stx_dio_offset_align, 4096);
}

struct ExpectUnregisteredFile;

struct ExpectUnregisteredFileBuilder {
    MSys                  &m_msys;
    MLibMountHelper       &m_mlibmounthelper;
    optional<struct statx> m_statx;
    optional<int>          m_fd_flags;
    optional<MountInfo>    m_mountinfo;
    optional<int>          m_open_fd;
    optional<int>          m_open_flags;
    optional<int>          m_open_throws;

    ExpectUnregisteredFileBuilder(MSys &msys, MLibMountHelper &mlibmounthelper)
        : m_msys(msys), m_mlibmounthelper(mlibmounthelper)
    {
    }

    ExpectUnregisteredFileBuilder &statx(const struct statx &statxbuf)
    {
        m_statx = statxbuf;
        return *this;
    }

    ExpectUnregisteredFileBuilder &fd_flags(int flags)
    {
        m_fd_flags = flags;
        return *this;
    }

    ExpectUnregisteredFileBuilder &mountinfo(const MountInfo &mountinfo)
    {
        m_mountinfo = mountinfo;
        return *this;
    }

    ExpectUnregisteredFileBuilder &open_fd(int fd)
    {
        if (m_open_throws) {
            throw std::logic_error("Cannot specify both open_throws(...) and open_fd(...)");
        }
        m_open_fd = fd;
        return *this;
    }

    ExpectUnregisteredFileBuilder &open_flags(int flags)
    {
        m_open_flags = flags;
        return *this;
    }

    ExpectUnregisteredFileBuilder &open_throws(int errno_)
    {
        if (m_open_fd) {
            throw std::logic_error("Cannot specify both open_throws(...) and open_fd(...)");
        }
        m_open_throws = errno_;
        return *this;
    }

    ExpectUnregisteredFile build();
};

struct ExpectUnregisteredFile {
    ExpectUnregisteredFile(const ExpectUnregisteredFileBuilder &builder)
    {
        EXPECT_CALL(builder.m_msys,
                    statx(_, StrEq(""), AT_EMPTY_PATH, STATX_TYPE | STATX_MODE | statxDioAlign))
            .WillOnce(Return(builder.m_statx.value_or(regular_file_statx())));

        if (builder.m_fd_flags) {
            EXPECT_CALL(builder.m_msys, fcntl(_, F_GETFL, 0)).WillOnce(Return(builder.m_fd_flags.value()));
        }
        else {
            EXPECT_CALL(builder.m_msys, fcntl(_, F_GETFL, 0));
        }

        if (builder.m_mountinfo) {
            EXPECT_CALL(builder.m_mlibmounthelper, getMountInfo)
                .WillOnce(Return(builder.m_mountinfo.value()));
        }
        else {
            EXPECT_CALL(builder.m_mlibmounthelper, getMountInfo);
        }

        if (builder.m_open_throws && builder.m_open_flags) {
            EXPECT_CALL(builder.m_msys, open(_, builder.m_open_flags.value(), _))
                .WillOnce(Throw(std::system_error(builder.m_open_throws.value(), std::generic_category())));
        }
        else if (builder.m_open_throws) {
            EXPECT_CALL(builder.m_msys, open)
                .WillOnce(Throw(std::system_error(builder.m_open_throws.value(), std::generic_category())));
        }
        else if (builder.m_open_flags) {
            EXPECT_CALL(builder.m_msys, open(_, builder.m_open_flags.value(), _))
                .WillOnce(Return(builder.m_open_fd ? builder.m_open_fd.value() : -1));
        }
        else {
            EXPECT_CALL(builder.m_msys, open)
                .WillOnce(Return(builder.m_open_fd ? builder.m_open_fd.value() : -1));
        }
    }
};

ExpectUnregisteredFile
ExpectUnregisteredFileBuilder::build()
{
    return ExpectUnregisteredFile(*this);
}

void
expect_file_registration(MSys &msys, MLibMountHelper &mlibmounthelper)
{
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper).build();
}

struct HipFileHandle : public HipFileOpened {
    StrictMock<MSys>            msys;
    StrictMock<MLibMountHelper> mlibmounthelper;
};

TEST_F(HipFileHandle, register_handle_internal_linux_fd)
{
    int fd{0xBADF00D};

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper).build();
    ASSERT_NE(Context<DriverState>::get()->registerFile(fd), nullptr);
}

TEST_F(HipFileHandle, file_initialization)
{
    constexpr int fd{0x12345678};
    constexpr int fd_flags{~(O_DIRECT | O_APPEND)}; // All flags, except O_DIRECT and O_APPEND, set
    auto          stxbuf = regular_file_statx();
    stxbuf.stx_mask |= statxDioAlign;
    // Emulate the kernel filling the two UAPI fields even if the build headers lack their names.
    constexpr std::array<uint32_t, 2> alignment{4, 512};
    const auto                        bytes = std::as_writable_bytes(std::span<struct statx, 1>{&stxbuf, 1});
    std::ranges::copy(std::as_bytes(std::span{alignment}),
                      bytes.subspan<dioAlignmentOffset, sizeof(alignment)>().begin());

    // In this test, the registered file is destroyed _after_ the mocks are
    // destroyed. Use an eventfd so that when FileDescriptor calls close, it
    // has a valid file descriptor to close.
    int open_fd{eventfd(0, 0)};
    ASSERT_NE(open_fd, -1);

    MountInfo mountinfo{};
    mountinfo.type                         = FilesystemType::ext4;
    mountinfo.options.ext4.journaling_mode = ExtJournalingMode::ordered;

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .statx(stxbuf)
        .fd_flags(fd_flags)
        .mountinfo(mountinfo)
        .open_fd(open_fd)
        .build();
    auto fh{Context<DriverState>::get()->registerFile(fd)};
    auto file{Context<DriverState>::get()->getFile(fh)};

    EXPECT_EQ(fh, file->handle());
    EXPECT_EQ(fd, file->clientFd());
    EXPECT_EQ(fd, file->bufferedFd());
    EXPECT_EQ(open_fd, file->unbufferedFd());
    EXPECT_EQ(file->dioMemAlign(), alignment.front());
    EXPECT_EQ(file->dioOffsetAlign(), alignment.back());
    EXPECT_FALSE(file->isBlockDevice());
    EXPECT_TRUE(file->isRegularFile());
    EXPECT_TRUE(file->onExt4Ordered());
    EXPECT_FALSE(file->onXfs());
}

TEST_F(HipFileHandle, register_handle_internal_linux_fd_already_registered)
{
    int fd{0xBADF00D};
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper).build();
    ASSERT_NE(Context<DriverState>::get()->registerFile(fd), nullptr);
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper).build();
    ASSERT_THROW(Context<DriverState>::get()->registerFile(fd), FileAlreadyRegistered);
}

TEST_F(HipFileHandle, register_handle_linux_fd)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};

    rfd.type      = hipFileHandleTypeOpaqueFD;
    rfd.handle.fd = 0xBADF00D;

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper).build();
    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HIPFILE_SUCCESS);
    ASSERT_NE(fh, nullptr);
}

// If statx() fails during file registration return hipfileInternalError
TEST_F(HipFileHandle, RocfileHandleRegisterStatxError)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};
    rfd.type      = hipFileHandleTypeOpaqueFD;
    rfd.handle.fd = 0xBADF00D;

    EXPECT_CALL(msys, statx).WillOnce(Throw(std::system_error(EBADF, std::generic_category())));

    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HipFileOpError(hipFileInternalError));
}

// If the fcntl() fails during file registration return hipfileInternalError
TEST_F(HipFileHandle, RocfileHandleRegisterFcntlError)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};
    rfd.type      = hipFileHandleTypeOpaqueFD;
    rfd.handle.fd = 0xBADF00D;

    EXPECT_CALL(msys, statx).WillOnce(Return(regular_file_statx()));
    EXPECT_CALL(msys, fcntl).WillOnce(Throw(std::system_error(EBADF, std::generic_category())));

    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HipFileOpError(hipFileInternalError));
}

// If getting mount information fails during file registration return hipfileInternalError
TEST_F(HipFileHandle, RocfileHandleRegisterLibMountError)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};
    rfd.type      = hipFileHandleTypeOpaqueFD;
    rfd.handle.fd = 0xBADF00D;

    EXPECT_CALL(msys, statx).WillOnce(Return(regular_file_statx()));
    EXPECT_CALL(msys, fcntl);
    EXPECT_CALL(mlibmounthelper, getMountInfo).WillOnce(Throw(std::runtime_error("error from test")));

    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HipFileOpError(hipFileInternalError));
}

struct FileTypeParam {
    decltype(statx::stx_mode) mode;
    const char               *name;
};

// Readable test parameter in gtest/ctest output
static void
PrintTo(const FileTypeParam &param, std::ostream *os)
{
    *os << param.name;
}

struct HipFileHandleInvalidFileType : public HipFileHandle, public WithParamInterface<FileTypeParam> {};

// Registering anything other than a regular file or a block device returns
// hipFileInvalidFileType, without reopening the file (which can hang on a
// FIFO) or doing anything else with it. The StrictMocks fail the test if
// fcntl(), getMountInfo(), or open() is called.
TEST_P(HipFileHandleInvalidFileType, hipFileHandleRegisterRejectsFileType)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};
    rfd.type      = hipFileHandleTypeOpaqueFD;
    rfd.handle.fd = 0xBADF00D;

    auto stxbuf{regular_file_statx()};
    stxbuf.stx_mode = GetParam().mode;
    EXPECT_CALL(msys, statx).WillOnce(Return(stxbuf));

    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HipFileOpError(hipFileInvalidFileType));
    ASSERT_EQ(fh, nullptr);
}

TEST_P(HipFileHandleInvalidFileType, UnregisteredFileThrowsForFileType)
{
    auto stxbuf{regular_file_statx()};
    stxbuf.stx_mode = GetParam().mode;
    EXPECT_CALL(msys, statx).WillOnce(Return(stxbuf));

    ASSERT_THROW(UnregisteredFile{777777}, InvalidFileType);
}

INSTANTIATE_TEST_SUITE_P(, HipFileHandleInvalidFileType,
                         Values(FileTypeParam{S_IFIFO, "FIFO"}, FileTypeParam{S_IFCHR, "CharacterDevice"},
                                FileTypeParam{S_IFSOCK, "Socket"}, FileTypeParam{S_IFDIR, "Directory"},
                                FileTypeParam{S_IFLNK, "SymbolicLink"}, FileTypeParam{0, "NoType"}),
                         PrintToStringParamName());

// If statx() doesn't report the file's type, registration can't tell whether
// reopening the file is safe, so it returns hipFileInvalidFileType
TEST_F(HipFileHandle, hipFileHandleRegisterRejectsUnknownFileType)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};
    rfd.type      = hipFileHandleTypeOpaqueFD;
    rfd.handle.fd = 0xBADF00D;

    auto stxbuf{regular_file_statx()};
    stxbuf.stx_mask &= ~STATX_TYPE;
    EXPECT_CALL(msys, statx).WillOnce(Return(stxbuf));

    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HipFileOpError(hipFileInvalidFileType));
    ASSERT_EQ(fh, nullptr);
}

struct OpenFlagsParam {
    int         flags;
    const char *name;
};

// Readable test parameter in gtest/ctest output
static void
PrintTo(const OpenFlagsParam &param, std::ostream *os)
{
    *os << param.name;
}

struct HipFileHandleAppend : public HipFileHandle, public WithParamInterface<OpenFlagsParam> {};

// Registering a file that's open with O_APPEND returns
// hipFileInvalidFileOpenFlag, whatever its access mode, without reopening the
// file. The StrictMocks fail the test if getMountInfo() or open() is called.
TEST_P(HipFileHandleAppend, hipFileHandleRegisterRejectsAppendOnRegularFile)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};
    rfd.type      = hipFileHandleTypeOpaqueFD;
    rfd.handle.fd = 0xBADF00D;

    EXPECT_CALL(msys, statx).WillOnce(Return(regular_file_statx()));
    EXPECT_CALL(msys, fcntl(_, F_GETFL, 0)).WillOnce(Return(GetParam().flags));

    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HipFileOpError(hipFileInvalidFileOpenFlag));
    ASSERT_EQ(fh, nullptr);
}

TEST_P(HipFileHandleAppend, hipFileHandleRegisterRejectsAppendOnBlockDevice)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};
    rfd.type      = hipFileHandleTypeOpaqueFD;
    rfd.handle.fd = 0xBADF00D;

    auto stxbuf{regular_file_statx()};
    stxbuf.stx_mode = S_IFBLK;
    EXPECT_CALL(msys, statx).WillOnce(Return(stxbuf));
    EXPECT_CALL(msys, fcntl(_, F_GETFL, 0)).WillOnce(Return(GetParam().flags));

    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HipFileOpError(hipFileInvalidFileOpenFlag));
    ASSERT_EQ(fh, nullptr);
}

TEST_P(HipFileHandleAppend, UnregisteredFileThrowsForAppend)
{
    EXPECT_CALL(msys, statx).WillOnce(Return(regular_file_statx()));
    EXPECT_CALL(msys, fcntl(_, F_GETFL, 0)).WillOnce(Return(GetParam().flags));

    ASSERT_THROW(UnregisteredFile{777777}, InvalidFileOpenFlag);
}

INSTANTIATE_TEST_SUITE_P(, HipFileHandleAppend,
                         Values(OpenFlagsParam{O_RDONLY | O_APPEND, "ReadOnly"},
                                OpenFlagsParam{O_WRONLY | O_APPEND, "WriteOnly"},
                                OpenFlagsParam{O_RDWR | O_APPEND, "ReadWrite"},
                                OpenFlagsParam{O_WRONLY | O_APPEND | O_DIRECT, "WriteOnlyDirect"},
                                OpenFlagsParam{~0, "AllFlags"}),
                         PrintToStringParamName());

struct ErrnoParam {
    int         value;
    const char *name;
};

// Readable test parameter in gtest/ctest output
static void
PrintTo(const ErrnoParam &param, std::ostream *os)
{
    *os << param.name;
}

struct HipFileHandleOutOfFds : public HipFileHandle, public WithParamInterface<ErrnoParam> {};

// If reopening the file during registration fails because the process or
// system is out of file descriptors return hipFileGetNewFDFailed
TEST_P(HipFileHandleOutOfFds, hipfileHandleRegisterReopenError)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};
    rfd.type      = hipFileHandleTypeOpaqueFD;
    rfd.handle.fd = 0xBADF00D;

    // Deliberately test the registering non-O_DIRECT path as it catches std::system_error.
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(~(O_DIRECT | O_APPEND))
        .open_throws(GetParam().value)
        .build();

    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HipFileOpError(hipFileGetNewFDFailed));
}

INSTANTIATE_TEST_SUITE_P(, HipFileHandleOutOfFds,
                         Values(ErrnoParam{EMFILE, "EMFILE"}, ErrnoParam{ENFILE, "ENFILE"}),
                         PrintToStringParamName());

TEST_F(HipFileHandle, register_handle_linux_fd_already_registered)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};

    rfd.type      = hipFileHandleTypeOpaqueFD;
    rfd.handle.fd = 0xBADF00D;

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper).build();
    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HIPFILE_SUCCESS);
    ASSERT_NE(fh, nullptr);
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper).build();
    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HipFileOpError(hipFileHandleAlreadyRegistered));
}

TEST_F(HipFileHandle, register_handle_windows_handle_not_supported)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};

    rfd.type      = hipFileHandleTypeOpaqueWin32;
    rfd.handle.fd = 0xBADF00D;

    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HipFileOpError(hipFileIONotSupported));
}

TEST_F(HipFileHandle, register_handle_userspace_fs_not_supported)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};

    rfd.type      = hipFileHandleTypeUserspaceFS;
    rfd.handle.fd = 0xBADF00D;

    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HipFileOpError(hipFileIONotSupported));
}

// A type outside the enum's valid range must be rejected, not crash or invoke
// undefined behavior when loaded.
TEST_F(HipFileHandle, register_handle_invalid_type_not_supported)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};

    rfd.type      = invalidEnum<hipFileFileHandleType_t>(maxEnum<hipFileFileHandleType_t>());
    rfd.handle.fd = 0xBADF00D;

    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HipFileOpError(hipFileIONotSupported));
}

TEST_F(HipFileHandle, deregister_handle_internal_throws_if_not_registered)
{
    ASSERT_THROW(Context<DriverState>::get()->deregisterFile(reinterpret_cast<hipFileHandle_t>(0xdeadbeef)),
                 FileNotRegistered);
}

TEST_F(HipFileHandle, deregister_handle_doesnt_throw_if_not_registered)
{
    hipFileHandleDeregister(reinterpret_cast<hipFileHandle_t>(0xdeadbeef));
}

TEST_F(HipFileHandle, deregister_handle_internal)
{
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper).build();
    auto fh = Context<DriverState>::get()->registerFile(0xBADF00D);
    Context<DriverState>::get()->deregisterFile(fh);
    ASSERT_THROW(Context<DriverState>::get()->deregisterFile(fh), FileNotRegistered);
}

TEST_F(HipFileHandle, deregister_handle)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};

    rfd.type      = hipFileHandleTypeOpaqueFD;
    rfd.handle.fd = 0xBADF00D;

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper).build();
    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HIPFILE_SUCCESS);
    hipFileHandleDeregister(fh);
    hipFileHandleDeregister(fh);
}

TEST_F(HipFileHandle, deregister_handle_internal_fails_when_operations_are_oustanding)
{
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper).build();
    auto fh = Context<DriverState>::get()->registerFile(0xBADF00D);
    {
        auto file = Context<DriverState>::get()->getFile(fh);
        ASSERT_THROW(Context<DriverState>::get()->deregisterFile(fh), FileOperationsOutstanding);
    }
    Context<DriverState>::get()->deregisterFile(fh);
}

TEST_F(HipFileHandle, deregister_handle_fails_when_operations_are_oustanding)
{
    hipFileHandle_t fh{};
    hipFileDescr_t  rfd{};

    rfd.type      = hipFileHandleTypeOpaqueFD;
    rfd.handle.fd = 0xBADF00D;

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper).build();
    ASSERT_EQ(hipFileHandleRegister(&fh, &rfd), HIPFILE_SUCCESS);
    {
        auto file = Context<DriverState>::get()->getFile(fh);
        hipFileHandleDeregister(fh);
    }
    hipFileHandleDeregister(fh);
}

TEST_F(HipFileHandle, UnregisteredFileCreatesOpensBufferedIfClientFdIsUnbuffered)
{
    int open_fd{888888};

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(~O_APPEND) // All flags except O_APPEND, including O_DIRECT, set
        .open_fd(open_fd)
        .open_flags(~(O_DIRECT | O_APPEND)) // All flags except O_APPEND, excluding O_DIRECT, set
        .build();

    UnregisteredFile uf{777777};

    EXPECT_CALL(msys, close(open_fd));
}

TEST_F(HipFileHandle, UnregisteredFileSetsCloseOnExecOnOpenedFile)
{
    int open_fd{888888};

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(0)
        .open_fd(open_fd)
        .open_flags(O_DIRECT | O_CLOEXEC)
        .build();

    UnregisteredFile uf{777777};

    EXPECT_CALL(msys, close(open_fd));
}

TEST_F(HipFileHandle, UnregisteredFileMaintainsCloseOnExecOnOpenedFile)
{
    int open_fd{888888};

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT | O_CLOEXEC)
        .open_fd(open_fd)
        .open_flags(O_CLOEXEC)
        .build();

    UnregisteredFile uf{777777};

    EXPECT_CALL(msys, close(open_fd));
}

TEST_F(HipFileHandle, UnregisteredFileOpensUnbufferedIfClientFdIsBuffered)
{
    int open_fd{888888};

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(~(O_DIRECT | O_APPEND)) // All flags except O_APPEND, excluding O_DIRECT, set
        .open_fd(open_fd)
        .open_flags(~O_APPEND) // All flags except O_APPEND, including O_DIRECT, set
        .build();

    UnregisteredFile uf{777777};

    EXPECT_CALL(msys, close(open_fd));
}

TEST_F(HipFileHandle, UnregisteredFileClosesOpenedFileWhenDestroyed)
{
    int open_fd{888888};
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper).open_fd(open_fd).build();
    UnregisteredFile uf{777777};
    EXPECT_CALL(msys, close(open_fd));
}

TEST_F(HipFileHandle, UnregisteredFilesUnbufferedFdIsNulloptIfOpenThrowsEinval)
{
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(~(O_DIRECT | O_APPEND))
        .open_throws(EINVAL)
        .build();
    UnregisteredFile uf{777777};
    ASSERT_EQ(uf.unbuffered_fd, nullopt);
}

TEST_F(HipFileHandle, UnregisteredFileConstructorThrowsOnErrOtherThanEinval)
{
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(~(O_DIRECT | O_APPEND))
        .open_throws(EPERM)
        .build();
    ASSERT_THROW(UnregisteredFile{777777}, std::system_error);
}

#if defined(STATX_DIOALIGN)
TEST_F(HipFileHandle, UnregisteredFileDioMemAlignMatchesStatxDioMemAlign)
{
    int          open_fd{888888};
    struct statx stxbuf {};
    stxbuf.stx_mask          = STATX_TYPE | STATX_MODE | STATX_DIOALIGN;
    stxbuf.stx_dio_mem_align = 1234;
    stxbuf.stx_mode          = S_IFREG;
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .open_fd(open_fd)
        .statx(stxbuf)
        .build();
    UnregisteredFile uf{777777};
    ASSERT_EQ(uf.m_dio_mem_align, 1234);

    EXPECT_CALL(msys, close(open_fd));
}
#endif

#if defined(STATX_DIOALIGN)
TEST_F(HipFileHandle, UnregisteredFileDioOffsetAlignMatchesStatxDioOffsetAlign)
{
    int          open_fd{888888};
    struct statx stxbuf {};
    stxbuf.stx_mask             = STATX_TYPE | STATX_MODE | STATX_DIOALIGN;
    stxbuf.stx_dio_offset_align = 1234;
    stxbuf.stx_mode             = S_IFREG;
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .open_fd(open_fd)
        .statx(stxbuf)
        .build();
    UnregisteredFile uf{777777};
    ASSERT_EQ(uf.m_dio_offset_align, 1234);

    EXPECT_CALL(msys, close(open_fd));
}
#endif

TEST_F(HipFileHandle, UnregisteredFilePreservesZeroAlignmentsReportedByStatx)
{
    auto stxbuf = regular_file_statx();
    stxbuf.stx_mask |= statxDioAlign;
    constexpr int client_fd{777777};
    constexpr int open_fd{888888};
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper).statx(stxbuf).open_fd(open_fd).build();
    const UnregisteredFile uf{client_fd};
    EXPECT_EQ(uf.m_dio_mem_align, 0);
    EXPECT_EQ(uf.m_dio_offset_align, 0);
    EXPECT_CALL(msys, close(open_fd));
}

TEST_F(HipFileHandle, UnregisteredFileDioMemAlignIsPageSizeIfStatxDoesntHaveDioAlign)
{
    int          open_fd{888888};
    struct statx stxbuf {};
    stxbuf.stx_mask = STATX_TYPE | STATX_MODE;
    stxbuf.stx_mode = S_IFREG;
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .open_fd(open_fd)
        .statx(stxbuf)
        .build();
    UnregisteredFile uf{777777};
    ASSERT_EQ(uf.m_dio_mem_align, 4096);

    EXPECT_CALL(msys, close(open_fd));
}

TEST_F(HipFileHandle, UnregisteredFileDioOffsetAlignIsPageSizeIfStatxDoesntHaveDioAlign)
{
    int          open_fd{888888};
    struct statx stxbuf {};
    stxbuf.stx_mask = STATX_TYPE | STATX_MODE;
    stxbuf.stx_mode = S_IFREG;
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .open_fd(open_fd)
        .statx(stxbuf)
        .build();
    UnregisteredFile uf{777777};
    ASSERT_EQ(uf.m_dio_offset_align, 4096);

    EXPECT_CALL(msys, close(open_fd));
}

TEST_F(HipFileHandle, UnregisteredFileDioMemAlignIsZeroIfUnableToOpenUnbufferedFd)
{
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(~(O_DIRECT | O_APPEND))
        .open_throws(EINVAL)
        .build();
    UnregisteredFile uf{777777};
    ASSERT_EQ(uf.m_dio_mem_align, 0);
}

TEST_F(HipFileHandle, UnregisteredFileDioOffsetAlignIsZeroIfUnableToOpenUnbufferedFd)
{
    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(~(O_DIRECT | O_APPEND))
        .open_throws(EINVAL)
        .build();
    UnregisteredFile uf{777777};
    ASSERT_EQ(uf.m_dio_offset_align, 0);
}

TEST_F(HipFileHandle, IsBlockDeviceReturnsTrueForBlockDevice)
{
    int          fd{0xBADF00D};
    struct statx stxbuf {};
    stxbuf.stx_mask = STATX_TYPE;
    stxbuf.stx_mode = S_IFBLK;

    // Return an eventfd as the file descriptor for the bufferd fd open so that when
    // FileDescriptor calls close, it has a valid file descriptor to close.
    int open_fd{eventfd(0, 0)};
    ASSERT_NE(open_fd, -1);

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .statx(stxbuf)
        .open_fd(open_fd)
        .build();
    auto fh{Context<DriverState>::get()->registerFile(fd)};
    auto file{Context<DriverState>::get()->getFile(fh)};

    EXPECT_TRUE(file->isBlockDevice());
}

TEST_F(HipFileHandle, IsBlockDeviceReturnsFalseForRegularFile)
{
    int          fd{0xBADF00D};
    struct statx stxbuf {};
    stxbuf.stx_mask = STATX_TYPE;
    stxbuf.stx_mode = S_IFREG;

    // Return an eventfd as the file descriptor for the bufferd fd open so that when
    // FileDescriptor calls close, it has a valid file descriptor to close.
    int open_fd{eventfd(0, 0)};
    ASSERT_NE(open_fd, -1);

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .statx(stxbuf)
        .open_fd(open_fd)
        .build();
    auto fh{Context<DriverState>::get()->registerFile(fd)};
    auto file{Context<DriverState>::get()->getFile(fh)};

    EXPECT_FALSE(file->isBlockDevice());
}

TEST_F(HipFileHandle, IsRegularFileReturnsTrueForRegularFile)
{
    int          fd{0xBADF00D};
    struct statx stxbuf {};
    stxbuf.stx_mask = STATX_TYPE;
    stxbuf.stx_mode = S_IFREG;

    // Return an eventfd as the file descriptor for the bufferd fd open so that when
    // FileDescriptor calls close, it has a valid file descriptor to close.
    int open_fd{eventfd(0, 0)};
    ASSERT_NE(open_fd, -1);

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .statx(stxbuf)
        .open_fd(open_fd)
        .build();
    auto fh{Context<DriverState>::get()->registerFile(fd)};
    auto file{Context<DriverState>::get()->getFile(fh)};

    EXPECT_TRUE(file->isRegularFile());
}

TEST_F(HipFileHandle, IsRegularFileReturnsFalseForBlockDevice)
{
    int          fd{0xBADF00D};
    struct statx stxbuf {};
    stxbuf.stx_mask = STATX_TYPE;
    stxbuf.stx_mode = S_IFBLK;

    // Return an eventfd as the file descriptor for the bufferd fd open so that when
    // FileDescriptor calls close, it has a valid file descriptor to close.
    int open_fd{eventfd(0, 0)};
    ASSERT_NE(open_fd, -1);

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .statx(stxbuf)
        .open_fd(open_fd)
        .build();
    auto fh{Context<DriverState>::get()->registerFile(fd)};
    auto file{Context<DriverState>::get()->getFile(fh)};

    EXPECT_FALSE(file->isRegularFile());
}

TEST_F(HipFileHandle, OnExt4OrderedReturnsTrueForExt4Ordered)
{
    int fd{0xBADF00D};

    // Return an eventfd as the file descriptor for the bufferd fd open so that when
    // FileDescriptor calls close, it has a valid file descriptor to close.
    int open_fd{eventfd(0, 0)};
    ASSERT_NE(open_fd, -1);

    MountInfo mountinfo{};
    mountinfo.type                         = FilesystemType::ext4;
    mountinfo.options.ext4.journaling_mode = ExtJournalingMode::ordered;

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .mountinfo(mountinfo)
        .open_fd(open_fd)
        .build();
    auto fh{Context<DriverState>::get()->registerFile(fd)};
    auto file{Context<DriverState>::get()->getFile(fh)};

    EXPECT_TRUE(file->onExt4Ordered());
}

TEST_F(HipFileHandle, OnExt4OrderedReturnsFalseForExt4Journal)
{
    int fd{0xBADF00D};

    // Return an eventfd as the file descriptor for the bufferd fd open so that when
    // FileDescriptor calls close, it has a valid file descriptor to close.
    int open_fd{eventfd(0, 0)};
    ASSERT_NE(open_fd, -1);

    MountInfo mountinfo{};
    mountinfo.type                         = FilesystemType::ext4;
    mountinfo.options.ext4.journaling_mode = ExtJournalingMode::journal;

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .mountinfo(mountinfo)
        .open_fd(open_fd)
        .build();
    auto fh{Context<DriverState>::get()->registerFile(fd)};
    auto file{Context<DriverState>::get()->getFile(fh)};

    EXPECT_FALSE(file->onExt4Ordered());
}

TEST_F(HipFileHandle, OnExt4OrderedReturnsFalseForOtherFileSystem)
{
    int fd{0xBADF00D};

    // Return an eventfd as the file descriptor for the bufferd fd open so that when
    // FileDescriptor calls close, it has a valid file descriptor to close.
    int open_fd{eventfd(0, 0)};
    ASSERT_NE(open_fd, -1);

    MountInfo mountinfo{};
    mountinfo.type = FilesystemType::other;

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .mountinfo(mountinfo)
        .open_fd(open_fd)
        .build();
    auto fh{Context<DriverState>::get()->registerFile(fd)};
    auto file{Context<DriverState>::get()->getFile(fh)};

    EXPECT_FALSE(file->onExt4Ordered());
}

TEST_F(HipFileHandle, OnXfsReturnsTrueForXfs)
{
    int fd{0xBADF00D};

    // Return an eventfd as the file descriptor for the bufferd fd open so that when
    // FileDescriptor calls close, it has a valid file descriptor to close.
    int open_fd{eventfd(0, 0)};
    ASSERT_NE(open_fd, -1);

    MountInfo mountinfo{};
    mountinfo.type = FilesystemType::xfs;

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .mountinfo(mountinfo)
        .open_fd(open_fd)
        .build();
    auto fh{Context<DriverState>::get()->registerFile(fd)};
    auto file{Context<DriverState>::get()->getFile(fh)};

    EXPECT_TRUE(file->onXfs());
}

TEST_F(HipFileHandle, OnXfsReturnsFalseForOtherFileSystem)
{
    int fd{0xBADF00D};

    // Return an eventfd as the file descriptor for the bufferd fd open so that when
    // FileDescriptor calls close, it has a valid file descriptor to close.
    int open_fd{eventfd(0, 0)};
    ASSERT_NE(open_fd, -1);

    MountInfo mountinfo{};
    mountinfo.type = FilesystemType::other;

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .mountinfo(mountinfo)
        .open_fd(open_fd)
        .build();
    auto fh{Context<DriverState>::get()->registerFile(fd)};
    auto file{Context<DriverState>::get()->getFile(fh)};

    EXPECT_FALSE(file->onXfs());
}

TEST_F(HipFileHandle, OnNfsRdmaReturnsTrueForNfsRdma)
{
    int client_fd{0xBADF00D};
    int open_fd{eventfd(0, 0)};
    ASSERT_NE(open_fd, -1);

    MountInfo mountinfo{};
    mountinfo.type        = FilesystemType::nfs;
    mountinfo.options.nfs = {NfsProto::rdma};

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .mountinfo(mountinfo)
        .open_fd(open_fd)
        .build();
    auto file_handle{Context<DriverState>::get()->registerFile(client_fd)};
    auto file{Context<DriverState>::get()->getFile(file_handle)};

    EXPECT_TRUE(file->onNfsRdma());
}

TEST_F(HipFileHandle, OnNfsRdmaReturnsTrueForNfsRdma6)
{
    int client_fd{0xBADF00D};
    int open_fd{eventfd(0, 0)};
    ASSERT_NE(open_fd, -1);

    MountInfo mountinfo{};
    mountinfo.type        = FilesystemType::nfs;
    mountinfo.options.nfs = {NfsProto::rdma6};

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .mountinfo(mountinfo)
        .open_fd(open_fd)
        .build();
    auto file_handle{Context<DriverState>::get()->registerFile(client_fd)};
    auto file{Context<DriverState>::get()->getFile(file_handle)};

    EXPECT_TRUE(file->onNfsRdma());
}

TEST_F(HipFileHandle, OnNfsRdmaReturnsFalseForNfsWithoutRdma)
{
    int client_fd{0xBADF00D};
    int open_fd{eventfd(0, 0)};
    ASSERT_NE(open_fd, -1);

    MountInfo mountinfo{};
    mountinfo.type        = FilesystemType::nfs;
    mountinfo.options.nfs = {NfsProto::tcp};

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .mountinfo(mountinfo)
        .open_fd(open_fd)
        .build();
    auto file_handle{Context<DriverState>::get()->registerFile(client_fd)};
    auto file{Context<DriverState>::get()->getFile(file_handle)};

    EXPECT_FALSE(file->onNfsRdma());
}

TEST_F(HipFileHandle, OnNfsRdmaReturnsFalseForOtherFileSystem)
{
    int client_fd{0xBADF00D};
    int open_fd{eventfd(0, 0)};
    ASSERT_NE(open_fd, -1);

    MountInfo mountinfo{};
    mountinfo.type = FilesystemType::other;

    ExpectUnregisteredFileBuilder(msys, mlibmounthelper)
        .fd_flags(O_DIRECT)
        .mountinfo(mountinfo)
        .open_fd(open_fd)
        .build();
    auto file_handle{Context<DriverState>::get()->registerFile(client_fd)};
    auto file{Context<DriverState>::get()->getFile(file_handle)};

    EXPECT_FALSE(file->onNfsRdma());
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
