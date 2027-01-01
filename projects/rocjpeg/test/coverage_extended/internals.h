// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// rocJPEG internals with every member accessible. Standard headers come first
// so the redefinition does not reach them.
#pragma once
//   rocjpeg_unit_tests [jpeg ...]
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <hip/hip_runtime.h>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <rocjpeg/rocjpeg.h>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#define private public
#define protected public
#include "rocjpeg_api_decoder_handle.h"
#include "rocjpeg_api_stream_handle.h"
#include "rocjpeg_commons.h"
#include "rocjpeg_decoder.h"
#include "rocjpeg_hip_kernels.h"
#include "rocjpeg_parser.h"
#include "rocjpeg_vaapi_decoder.h"
#include "rocjpeg_vaapi_loader.h"
#undef private
#undef protected
