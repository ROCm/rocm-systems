/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "context.h"
#include "hipfile-span.h"
#include "mountinfo.h"

#include <libmount/libmount.h>
#include <stdexcept>
#include <string_view>
#include <system_error>

struct libmnt_context;
struct libmnt_fs;
struct libmnt_table;

namespace hipFile {

LibMount::~LibMount()
{
}

libmnt_context *
LibMount::mnt_new_context()
{
    return ::mnt_new_context();
}

void
LibMount::mnt_free_context(struct libmnt_context *cxt)
{
    ::mnt_free_context(cxt);
}

int
LibMount::mnt_context_get_mtab(libmnt_context *cxt, libmnt_table **tb)
{
    return ::mnt_context_get_mtab(cxt, tb);
}

libmnt_fs *
LibMount::mnt_table_find_devno(libmnt_table *tb, dev_t devno, int direction)
{
    return ::mnt_table_find_devno(tb, devno, direction);
}

const char *
LibMount::mnt_fs_get_fstype(libmnt_fs *fs)
{
    return ::mnt_fs_get_fstype(fs);
}

int
LibMount::mnt_fs_get_option(libmnt_fs *fs, const char *name, char **value, size_t *valsz)
{
    return ::mnt_fs_get_option(fs, name, value, valsz);
}

LibMountHelper::~LibMountHelper()
{
}

std::optional<MountInfo>
LibMountHelper::getMountInfo(dev_t dev) const
{
    auto libmount{Context<LibMount>::get()};
    int  libmount_err;

    auto mnt_ctx{libmount->mnt_new_context()};
    if (!mnt_ctx) {
        throw std::runtime_error("libmount: Could not create context");
    }

    struct libmnt_table *mnt_tbl{};
    libmount_err = libmount->mnt_context_get_mtab(mnt_ctx, &mnt_tbl);
    if (libmount_err) {
        libmount->mnt_free_context(mnt_ctx);
        throw std::system_error(-libmount_err, std::generic_category(),
                                "libmount: Could not get mount table");
    }

    struct libmnt_fs *mnt_fs{libmount->mnt_table_find_devno(mnt_tbl, dev, MNT_ITER_FORWARD)};
    if (!mnt_fs) {
        libmount->mnt_free_context(mnt_ctx);
        return {};
    }

    MountInfo mountinfo{};

    const char            *fstype_str{libmount->mnt_fs_get_fstype(mnt_fs)};
    const std::string_view fstype{fstype_str ? fstype_str : ""};
    if (fstype == "ext4") {
        mountinfo.type = FilesystemType::ext4;

        // libmount returns a pointer into the options string, so the value isn't
        // NUL-terminated when other options follow it. Only its length is reliable.
        char  *value{};
        size_t length{};
        switch (libmount->mnt_fs_get_option(mnt_fs, "data", &value, &length)) {
            case 0: { // option found
                std::string_view mode{};
                if (value) {
                    mode = asStringView(spanFromPointer(value, length));
                }
                if (mode == "ordered") {
                    mountinfo.options.ext4.journaling_mode = ExtJournalingMode::ordered;
                }
                else if (mode == "journal") {
                    mountinfo.options.ext4.journaling_mode = ExtJournalingMode::journal;
                }
                else if (mode == "writeback") {
                    mountinfo.options.ext4.journaling_mode = ExtJournalingMode::writeback;
                }
                else {
                    mountinfo.options.ext4.journaling_mode = ExtJournalingMode::unknown;
                }
                break;
            }
            case 1: // option not found
                mountinfo.options.ext4.journaling_mode = ExtJournalingMode::ordered;
                break;
            default: // error
                libmount->mnt_free_context(mnt_ctx);
                throw std::runtime_error("libmount: Could not get mount option: data");
        }
    }
    else if (fstype == "xfs") {
        mountinfo.type = FilesystemType::xfs;
    }
    else if (fstype == "nfs" || fstype == "nfs4") {
        mountinfo.type        = FilesystemType::nfs;
        mountinfo.options.nfs = {NfsProto::unknown};

        char  *value{};
        size_t length{};
        int    result = libmount->mnt_fs_get_option(mnt_fs, "proto", &value, &length);
        if (result < 0) {
            libmount->mnt_free_context(mnt_ctx);
            throw std::runtime_error("libmount: Could not get mount option: proto");
        }
        if (result == 0 && value) {
            const std::string_view proto{asStringView(spanFromPointer(value, length))};
            if (proto == "tcp") {
                mountinfo.options.nfs.proto = NfsProto::tcp;
            }
            else if (proto == "tcp6") {
                mountinfo.options.nfs.proto = NfsProto::tcp6;
            }
            else if (proto == "udp") {
                mountinfo.options.nfs.proto = NfsProto::udp;
            }
            else if (proto == "udp6") {
                mountinfo.options.nfs.proto = NfsProto::udp6;
            }
            else if (proto == "rdma") {
                mountinfo.options.nfs.proto = NfsProto::rdma;
            }
            else if (proto == "rdma6") {
                mountinfo.options.nfs.proto = NfsProto::rdma6;
            }
        }
    }
    else {
        mountinfo.type = FilesystemType::other;
    }

    libmount->mnt_free_context(mnt_ctx);
    return std::make_optional(mountinfo);
}

}
