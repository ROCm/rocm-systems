/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

namespace hipFile {

/// @brief Manage access to a file descriptor
class FileDescriptor {
public:
    /// @brief Create an FileDescriptor instance that will close fd on destruction
    /// @param fd A file descriptor
    /// @return A FileDescriptor instance
    static FileDescriptor make_managed(int fd);

    /// @brief Create an FileDescriptor instance that will not close fd on destruction
    /// @param fd A file descriptor
    /// @return A FileDescriptor instance
    static FileDescriptor make_unmanaged(int fd);

    /// @brief Create an empty (fd=-1), unmanaged FileDescriptor
    FileDescriptor();
    ~FileDescriptor();

    FileDescriptor(const FileDescriptor &)            = delete;
    FileDescriptor &operator=(const FileDescriptor &) = delete;

    /// @brief Take over other's file descriptor
    /// @param other The FileDescriptor to move from, which is left empty (fd=-1) and unmanaged
    FileDescriptor(FileDescriptor &&other) noexcept;

    /// @brief Close this file descriptor if it's managed, then take over other's
    /// @param other The FileDescriptor to move from, which is left empty (fd=-1) and unmanaged
    /// @return This FileDescriptor
    FileDescriptor &operator=(FileDescriptor &&other) noexcept;

    /// @brief Get the file descriptor
    /// @return The file descriptor
    int get() const;

private:
    FileDescriptor(int fd, bool managed);

    /// @brief Close the file descriptor if it's managed, and leave this instance empty
    ///
    /// A failure to close is logged, not thrown, so this is safe to call from a
    /// destructor or a noexcept function.
    void close_managed() noexcept;

    bool m_managed;
    int  m_fd;
};
}
