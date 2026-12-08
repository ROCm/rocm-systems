/*
Copyright (c) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#pragma once

extern "C" {
#include "libavutil/md5.h"
#include "libavutil/mem.h"
}
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>
#include "hip/hip_runtime.h"

/*!
 * \file
 * \brief The MD5 message digest generation utility.
 */

class MD5Generator {
public:
    MD5Generator() {};
    ~MD5Generator() {
        av_freep(&md5_ctx_);
    };
    MD5Generator(const MD5Generator &) = delete;
    MD5Generator &operator=(const MD5Generator &) = delete;

    /*! \brief Function to start MD5 calculation
     *  \return true on success, false if the MD5 context cannot be allocated
     */
    bool InitMd5() {
        av_freep(&md5_ctx_);
        md5_ctx_ = av_md5_alloc();
        if (md5_ctx_ == nullptr) {
            std::cerr << "ERROR: av_md5_alloc failed!" << std::endl;
            return false;
        }
        av_md5_init(md5_ctx_);
        return true;
    }

    /*! \brief Function to update MD5 digest for a device data buffer
     *  \param [in] data_buf Pointer to the data buffer in device memory
     *  \param [in] buf_size Size of the data buffer in bytes
     *  \return true on success, false if the buffer cannot be copied to the host
     */
    bool UpdateMd5ForDataBuffer(void *data_buf, size_t buf_size) {
        std::vector<uint8_t> hst_buf(buf_size);
        hipError_t hip_status = hipMemcpyDtoH(hst_buf.data(), data_buf, buf_size);
        if (hip_status != hipSuccess) {
            std::cerr << "ERROR: hipMemcpyDtoH failed! (" << hipGetErrorName(hip_status) << ")" << std::endl;
            return false;
        }
        UpdateMd5ForHostBuffer(hst_buf.data(), buf_size);
        return true;
    }

    /*! \brief Function to update MD5 digest for a host data buffer
     *  \param [in] data_buf Pointer to the data buffer in host memory
     *  \param [in] buf_size Size of the data buffer in bytes
     */
    void UpdateMd5ForHostBuffer(const void *data_buf, size_t buf_size) {
        av_md5_update(md5_ctx_, static_cast<const uint8_t *>(data_buf), buf_size);
    }

    /*! \brief Function to complete MD5 calculation
     *  \param [out] digest Pointer to the 16 byte message digest
     */
    void FinalizeMd5(uint8_t **digest) {
        av_md5_final(md5_ctx_, md5_digest_);
        av_freep(&md5_ctx_);
        *digest = md5_digest_;
    }

private:
    struct AVMD5 *md5_ctx_ = nullptr;
    uint8_t md5_digest_[16] = {};
};
