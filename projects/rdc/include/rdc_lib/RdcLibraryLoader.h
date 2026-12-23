/*
Copyright (c) 2020 - present Advanced Micro Devices, Inc. All rights reserved.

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
#ifndef INCLUDE_RDC_LIB_RDCLIBRARYLOADER_H_
#define INCLUDE_RDC_LIB_RDCLIBRARYLOADER_H_
#include <dlfcn.h>

#include <mutex>  //  NOLINT(build/c++11)
#include <string>

#include "rdc/rdc.h"
#include "rdc_lib/RdcException.h"
#include "rdc_lib/RdcLogger.h"

namespace amd {
namespace rdc {
// Loads one library and keeps it until unload(). Loading the same filename again returns the
// library already loaded, with the first call's dlopen_flags, because handlers and modules
// created from it may still be in use. Loading a different filename fails; filenames are
// compared as strings.
class RdcLibraryLoader {
 public:
  RdcLibraryLoader();

  // throws RdcException if lib not found
  //
  // Calling this load() and then load_symbol() is not safe while another thread can call
  // unload(): the unload() can run between the two, and load_symbol() then fails. The load()
  // below does both in one step.
  rdc_status_t load(const char* filename, int dlopen_flags = RTLD_LAZY);

  template <typename T>
  rdc_status_t load_symbol(T* func_handler, const char* func_name);

  // Loads the library and its make_handler in one step: an unload() on another thread runs
  // before or after both. The function stays callable after such an unload() only if the
  // library was opened with RTLD_NODELETE.
  template <typename T>
  rdc_status_t load(const char* filename, T* func_make_handler, int dlopen_flags = RTLD_LAZY);

  rdc_status_t unload();

  ~RdcLibraryLoader();

 private:
  // load() and load_symbol() for a caller that holds library_mutex_.
  rdc_status_t load_locked(const char* filename, int dlopen_flags);
  template <typename T>
  rdc_status_t load_symbol_locked(T* func_handler, const char* func_name);

  void* libHandler_;
  std::string filename_;
  std::mutex library_mutex_;
};

template <typename T>
rdc_status_t RdcLibraryLoader::load_symbol(T* func_handler, const char* func_name) {
  if (!func_handler || !func_name) {
    return RDC_ST_FAIL_LOAD_MODULE;
  }

  std::lock_guard<std::mutex> guard(library_mutex_);
  return load_symbol_locked(func_handler, func_name);
}

template <typename T>
rdc_status_t RdcLibraryLoader::load_symbol_locked(T* func_handler, const char* func_name) {
  if (!libHandler_) {
    RDC_LOG(RDC_ERROR, "Must load the library before loading the symbol");
    return RDC_ST_FAIL_LOAD_MODULE;
  }

  dlerror();  // so that what is read below is this call's error and not an older one
  *reinterpret_cast<void**>(func_handler) = dlsym(libHandler_, func_name);
  if (*func_handler == nullptr) {
    // A symbol whose value is 0 resolves to nothing with no error to report, and a
    // null one streamed into the log would leave std::cout bad for the rest of the
    // process.
    const char* error = dlerror();
    std::string message = std::string("RdcLibraryLoader: Fail to load the symbol ") + func_name;
    if (error != nullptr) {
      message += ": ";
      message += error;
    }
    RDC_LOG(RDC_ERROR, message);
    return RDC_ST_FAIL_LOAD_MODULE;
  }

  return RDC_ST_OK;
}

template <typename T>
rdc_status_t RdcLibraryLoader::load(const char* filename, T* func_make_handler, int dlopen_flags) {
  if (filename == nullptr || func_make_handler == nullptr) {
    return RDC_ST_FAIL_LOAD_MODULE;
  }

  // One lock for both steps, so that an unload(), as rdc_shutdown() on another thread does,
  // cannot run between them and leave no library to take the symbol from.
  std::lock_guard<std::mutex> guard(library_mutex_);
  try {
    rdc_status_t status = load_locked(filename, dlopen_flags);
    if (status != RDC_ST_OK) {
      return status;
    }
  } catch (RdcException& e) {
    RDC_LOG(RDC_ERROR, e.what());
    return e.error_code();
  }

  return load_symbol_locked(func_make_handler, "make_handler");
}

}  // namespace rdc
}  // namespace amd

#endif  // INCLUDE_RDC_LIB_RDCLIBRARYLOADER_H_
