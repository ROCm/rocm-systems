// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <dlfcn.h>

namespace rocprofsys::services::callstack
{

/// Path of the library that CMake builds from dlopen_module.c.
inline constexpr const char* k_test_module_path = CALLSTACK_TEST_MODULE_PATH;

/// Whether the dynamic linker has the test library loaded.
[[nodiscard]] inline bool
is_test_module_loaded()
{
    void* const handle = ::dlopen(k_test_module_path, RTLD_NOW | RTLD_NOLOAD);
    if(handle == nullptr)
    {
        return false;
    }
    ::dlclose(handle);
    return true;
}

/// Loads the test library; the destructor unloads it.
class loaded_module
{
public:
    loaded_module()
    : m_handle{ ::dlopen(k_test_module_path, RTLD_NOW | RTLD_LOCAL) }
    {}

    ~loaded_module() { unload(); }

    loaded_module(const loaded_module&)            = delete;
    loaded_module& operator=(const loaded_module&) = delete;
    loaded_module(loaded_module&&)                 = delete;
    loaded_module& operator=(loaded_module&&)      = delete;

    /// The address of the library's function, or nullptr when it did not load.
    [[nodiscard]] void* function() const
    {
        return m_handle == nullptr ? nullptr
                                   : ::dlsym(m_handle, "callstack_test_module_function");
    }

    void unload()
    {
        if(m_handle != nullptr)
        {
            ::dlclose(m_handle);
            m_handle = nullptr;
        }
    }

private:
    void* m_handle = nullptr;
};

}  // namespace rocprofsys::services::callstack
