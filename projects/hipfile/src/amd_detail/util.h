/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <span>
#include <type_traits>
#include <variant>

namespace hipFile {

/// @internal
/// @brief Read an enum's bits as its underlying integer type
///
/// A C caller can store a value in an enum that isn't one of its
/// enumerators. Loading such a value as the enum type is undefined
/// behavior in C++, so this copies the enum's bytes instead.
/// std::bit_cast<>() of the enum itself isn't enough, since GCC's
/// UndefinedBehaviorSanitizer checks the value it reads. std::memcpy()
/// would copy the bytes too, but -Wunsafe-buffer-usage flags it.
///
/// @param e The enum
/// @return The value stored in e
template <typename Enum>
    requires std::is_enum_v<Enum>
std::underlying_type_t<Enum>
enumBits(const Enum &e) noexcept
{
    std::underlying_type_t<Enum> value{};
    std::ranges::copy(
        std::as_bytes(std::span<const Enum, 1>{std::addressof(e), 1}),
        std::as_writable_bytes(std::span<decltype(value), 1>{std::addressof(value), 1}).begin());
    return value;
}

template <typename> inline constexpr bool is_variant_of_T_and_T_ptr = false;

template <typename T1, typename T2>
inline constexpr bool is_variant_of_T_and_T_ptr<std::variant<T1, T2>> =
    (!std::is_pointer_v<T1> && std::is_pointer_v<T2> &&
     std::is_same_v<std::remove_const_t<T1>, std::remove_pointer_t<T2>>) ||
    (std::is_pointer_v<T1> && !std::is_pointer_v<T2> &&
     std::is_same_v<std::remove_pointer_t<T1>, std::remove_const_t<T2>>);

/// @brief Retrieves a pointer to the current set value
/// @param v A variant
/// @details Takes a variant of the form <T, T*> or the reverse. T may be const. Will return a pointer to the
/// non-pointer entry if it is currently held, otherwise it will return the pointer entry.
template <typename T1, typename T2>
    requires is_variant_of_T_and_T_ptr<std::variant<T1, T2>>
auto
get_variant_ptr(std::variant<T1, T2> &v)
{
    if constexpr (!std::is_pointer_v<T1>) {
        T1 *ptr = std::get_if<T1>(&v);
        if (!ptr) {
            ptr = std::get<T2>(v);
        }
        return ptr;
    }
    else {
        T2 *ptr = std::get_if<T2>(&v);
        if (!ptr) {
            ptr = std::get<T1>(v);
        }
        return ptr;
    }
}

}
