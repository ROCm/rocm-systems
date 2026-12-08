// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace util {

namespace detail {

template <typename T, uint32_t InlineN> struct InlineVectorStorage {
  alignas(T) std::byte storage_[sizeof(T) * InlineN];

  T *data() noexcept { return reinterpret_cast<T *>(storage_); }
  const T *data() const noexcept { return reinterpret_cast<const T *>(storage_); }
};

template <typename T> struct InlineVectorStorage<T, 0> {
  T *data() noexcept { return nullptr; }
  const T *data() const noexcept { return nullptr; }
};

template <typename T> struct DefaultInlineVectorCapacity {
  static constexpr uint32_t metadata_bytes = sizeof(void *) + 2 * sizeof(uint32_t);
  static constexpr uint32_t target_bytes = 64;
  static constexpr uint32_t available_bytes =
      target_bytes > metadata_bytes ? target_bytes - metadata_bytes : 0;
  static constexpr uint32_t by_size =
      sizeof(T) <= available_bytes ? available_bytes / sizeof(T) : 1;
  static constexpr uint32_t value = by_size == 0 ? 1 : by_size;
};

[[noreturn]] inline void inline_vector_abort() noexcept { std::abort(); }

inline uint32_t checked_inline_vector_size(std::size_t size) noexcept {
  if (size > std::numeric_limits<uint32_t>::max()) {
    inline_vector_abort();
  }
  return static_cast<uint32_t>(size);
}

} // namespace detail

/// @brief Vector-like container with inline storage for the small case.
///
/// @details The container is intended for RocJITsu hot paths where allocation
/// failures are not recovered with C++ exceptions. Methods are marked noexcept;
/// allocation failure terminates the process instead of throwing. The
/// `InlineN == 0` specialization has no inline storage and keeps the object to
/// pointer + uint32_t size + uint32_t capacity for normally aligned element
/// types.
template <typename T, uint32_t InlineN = detail::DefaultInlineVectorCapacity<T>::value>
class inline_vector {
  static_assert(!std::is_const_v<T>, "inline_vector<T> requires non-const T");
  static_assert(!std::is_void_v<T>, "inline_vector<T> requires object T");
  static constexpr bool trivially_relocatable = std::is_trivially_copy_constructible_v<T> &&
                                                std::is_trivially_move_constructible_v<T> &&
                                                std::is_trivially_destructible_v<T>;

public:
  using value_type = T;
  using size_type = uint32_t;
  using difference_type = std::ptrdiff_t;
  using reference = T &;
  using const_reference = const T &;
  using pointer = T *;
  using const_pointer = const T *;
  using iterator = T *;
  using const_iterator = const T *;
  using reverse_iterator = std::reverse_iterator<iterator>;
  using const_reverse_iterator = std::reverse_iterator<const_iterator>;

  static constexpr size_type inline_capacity = InlineN;

  inline_vector() noexcept : data_(inline_data()), capacity_(InlineN) {}

  explicit inline_vector(size_type count) noexcept : inline_vector() { resize(count); }

  inline_vector(size_type count, const T &value) noexcept : inline_vector() {
    resize(count, value);
  }

  inline_vector(std::initializer_list<T> init) noexcept : inline_vector() {
    reserve(detail::checked_inline_vector_size(init.size()));
    for (const T &value : init) {
      emplace_back(value);
    }
  }

  template <typename InputIt>
    requires(!std::is_integral_v<InputIt>)
  inline_vector(InputIt first, InputIt last) noexcept : inline_vector() {
    assign(first, last);
  }

  inline_vector(const inline_vector &other) noexcept : inline_vector() { copy_from(other); }

  inline_vector(inline_vector &&other) noexcept : inline_vector() { move_from(std::move(other)); }

  ~inline_vector() noexcept {
    clear();
    deallocate_dynamic();
  }

  inline_vector &operator=(const inline_vector &other) noexcept {
    if (this == &other) {
      return *this;
    }
    clear();
    copy_from(other);
    return *this;
  }

  inline_vector &operator=(inline_vector &&other) noexcept {
    if (this == &other) {
      return *this;
    }
    clear();
    deallocate_dynamic();
    reset_to_inline();
    move_from(std::move(other));
    return *this;
  }

  inline_vector &operator=(std::initializer_list<T> init) noexcept {
    clear();
    reserve(detail::checked_inline_vector_size(init.size()));
    for (const T &value : init) {
      emplace_back(value);
    }
    return *this;
  }

  void assign(size_type count, const T &value) noexcept {
    if (count != 0 && is_reference_to_storage(value)) {
      T copy(value);
      assign(count, copy);
      return;
    }
    clear();
    reserve(count);
    std::uninitialized_fill_n(data_, count, value);
    size_ = count;
  }

  template <typename InputIt>
    requires(!std::is_integral_v<InputIt>)
  void assign(InputIt first, InputIt last) noexcept {
    clear();
    reserve_for_range(first, last);
    for (; first != last; ++first) {
      emplace_back(*first);
    }
  }

  void assign(std::initializer_list<T> init) noexcept { assign(init.begin(), init.end()); }

  reference operator[](size_type index) noexcept {
    assert(index < size_);
    return data_[index];
  }

  const_reference operator[](size_type index) const noexcept {
    assert(index < size_);
    return data_[index];
  }

  reference at(size_type index) noexcept { return (*this)[index]; }
  const_reference at(size_type index) const noexcept { return (*this)[index]; }

  reference front() noexcept {
    assert(size_ > 0);
    return data_[0];
  }

  const_reference front() const noexcept {
    assert(size_ > 0);
    return data_[0];
  }

  reference back() noexcept {
    assert(size_ > 0);
    return data_[size_ - 1];
  }

  const_reference back() const noexcept {
    assert(size_ > 0);
    return data_[size_ - 1];
  }

  pointer data() noexcept { return data_; }
  const_pointer data() const noexcept { return data_; }

  iterator begin() noexcept { return data_; }
  const_iterator begin() const noexcept { return data_; }
  const_iterator cbegin() const noexcept { return data_; }

  iterator end() noexcept { return data_ + size_; }
  const_iterator end() const noexcept { return data_ + size_; }
  const_iterator cend() const noexcept { return data_ + size_; }

  reverse_iterator rbegin() noexcept { return reverse_iterator(end()); }
  const_reverse_iterator rbegin() const noexcept { return const_reverse_iterator(end()); }
  const_reverse_iterator crbegin() const noexcept { return const_reverse_iterator(cend()); }

  reverse_iterator rend() noexcept { return reverse_iterator(begin()); }
  const_reverse_iterator rend() const noexcept { return const_reverse_iterator(begin()); }
  const_reverse_iterator crend() const noexcept { return const_reverse_iterator(cbegin()); }

  [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] size_type size() const noexcept { return size_; }
  [[nodiscard]] size_type capacity() const noexcept { return capacity_; }
  [[nodiscard]] bool is_inline() const noexcept { return data_ == inline_data(); }

  void clear() noexcept {
    destroy_range(data_, data_ + size_);
    size_ = 0;
  }

  void reserve(size_type new_capacity) noexcept {
    if (new_capacity <= capacity_) {
      return;
    }
    grow_to(new_capacity);
  }

  void resize(size_type new_size) noexcept {
    if (new_size < size_) {
      destroy_range(data_ + new_size, data_ + size_);
      size_ = new_size;
      return;
    }
    reserve(new_size);
    std::uninitialized_value_construct_n(data_ + size_, new_size - size_);
    size_ = new_size;
  }

  void resize(size_type new_size, const T &value) noexcept {
    if (new_size > capacity_ && is_reference_to_storage(value)) {
      T copy(value);
      resize(new_size, copy);
      return;
    }
    if (new_size < size_) {
      destroy_range(data_ + new_size, data_ + size_);
      size_ = new_size;
      return;
    }
    reserve(new_size);
    std::uninitialized_fill_n(data_ + size_, new_size - size_, value);
    size_ = new_size;
  }

  template <typename... Args> reference emplace_back(Args &&...args) noexcept {
    if (size_ == capacity_) {
      if (size_ == std::numeric_limits<size_type>::max()) {
        detail::inline_vector_abort();
      }
      // Arguments may refer to an element or one of its members.
      T value(std::forward<Args>(args)...);
      grow_for_size(static_cast<size_type>(size_ + 1));
      construct_at(data_ + size_, std::move(value));
      ++size_;
      return back();
    }
    construct_at(data_ + size_, std::forward<Args>(args)...);
    ++size_;
    return back();
  }

  void push_back(const T &value) noexcept { emplace_back(value); }

  void push_back(T &&value) noexcept { emplace_back(std::move(value)); }

  void pop_back() noexcept {
    assert(size_ > 0);
    --size_;
    destroy_at(data_ + size_);
  }

  iterator insert(const_iterator pos, const T &value) noexcept { return emplace(pos, value); }

  iterator insert(const_iterator pos, T &&value) noexcept { return emplace(pos, std::move(value)); }

  iterator insert(const_iterator pos, size_type count, const T &value) noexcept {
    const size_type start_index = checked_index(pos);
    if constexpr (trivially_relocatable) {
      insert_repeated_trivial(start_index, count, value);
      return data_ + start_index;
    }

    if (count != 0) {
      check_insert_size(count);
      T copy(value);
      for (size_type i = 0; i < count; ++i) {
        emplace(data_ + start_index + i, copy);
      }
    }
    return data_ + start_index;
  }

  template <typename InputIt>
    requires(!std::is_integral_v<InputIt>)
  iterator insert(const_iterator pos, InputIt first, InputIt last) noexcept {
    const size_type start_index = checked_index(pos);
    if constexpr (trivially_relocatable && std::forward_iterator<InputIt> &&
                  std::is_pointer_v<InputIt> &&
                  std::is_same_v<std::remove_const_t<std::remove_pointer_t<InputIt>>, T>) {
      insert_pointer_range_trivial(start_index, first, last);
      return data_ + start_index;
    }

    size_type insert_index = start_index;
    for (; first != last; ++first, ++insert_index) {
      emplace(data_ + insert_index, *first);
    }
    return data_ + start_index;
  }

  iterator insert(const_iterator pos, std::initializer_list<T> init) noexcept {
    return insert(pos, init.begin(), init.end());
  }

  template <typename... Args> iterator emplace(const_iterator pos, Args &&...args) noexcept {
    const size_type index = checked_index(pos);
    if (index == size_) {
      emplace_back(std::forward<Args>(args)...);
      return data_ + index;
    }

    T value(std::forward<Args>(args)...);
    if (size_ == capacity_) {
      if (size_ == std::numeric_limits<size_type>::max()) {
        detail::inline_vector_abort();
      }
      grow_for_size(static_cast<size_type>(size_ + 1));
    }

    if constexpr (trivially_relocatable) {
      relocate_trivial(data_ + index + 1, data_ + index, static_cast<size_type>(size_ - index));
      copy_trivial(data_ + index, std::addressof(value), 1);
    } else {
      construct_at(data_ + size_, std::move(data_[size_ - 1]));
      for (size_type i = size_ - 1; i > index; --i) {
        data_[i] = std::move(data_[i - 1]);
      }
      data_[index] = std::move(value);
    }
    ++size_;
    return data_ + index;
  }

  iterator erase(const_iterator pos) noexcept {
    assert(pos >= cbegin() && pos < cend());
    return erase(pos, pos + 1);
  }

  iterator erase(const_iterator first, const_iterator last) noexcept {
    assert(first >= cbegin() && first <= cend());
    assert(last >= first && last <= cend());

    const size_type first_index = static_cast<size_type>(first - cbegin());
    const size_type last_index = static_cast<size_type>(last - cbegin());
    const size_type erase_count = last_index - first_index;
    if (erase_count == 0) {
      return data_ + first_index;
    }

    T *erase_begin = data_ + first_index;
    T *erase_end = data_ + last_index;
    T *old_end = data_ + size_;

    if constexpr (trivially_relocatable) {
      const size_type tail_count = static_cast<size_type>(old_end - erase_end);
      if (tail_count != 0) {
        relocate_trivial(erase_begin, erase_end, tail_count);
      }
    } else if constexpr (std::is_move_assignable_v<T>) {
      std::move(erase_end, old_end, erase_begin);
      destroy_range(old_end - erase_count, old_end);
    } else {
      T *out = erase_begin;
      for (T *it = erase_end; it != old_end; ++it, ++out) {
        destroy_at(out);
        construct_at(out, std::move(*it));
      }
      destroy_range(out, old_end);
    }

    size_ -= erase_count;
    return data_ + first_index;
  }

private:
  size_type checked_index(const_iterator pos) const noexcept {
    assert(pos >= cbegin() && pos <= cend());
    return static_cast<size_type>(pos - cbegin());
  }

  bool is_reference_to_storage(const T &value) const noexcept {
    if (size_ == 0) {
      return false;
    }

    const T *ptr = std::addressof(value);
    std::less<> less;
    return !less(ptr, data_) && less(ptr, data_ + size_);
  }

  template <typename InputIt> void reserve_for_range(InputIt first, InputIt last) noexcept {
    if constexpr (std::forward_iterator<InputIt>) {
      reserve(
          detail::checked_inline_vector_size(static_cast<std::size_t>(std::distance(first, last))));
    }
  }

  template <typename... Args> static void construct_at(T *ptr, Args &&...args) noexcept {
    ::new (static_cast<void *>(ptr)) T(std::forward<Args>(args)...);
  }

  static void destroy_at(T *ptr) noexcept {
    if constexpr (!std::is_trivially_destructible_v<T>) {
      ptr->~T();
    }
  }

  static void destroy_range(T *first, T *last) noexcept {
    if constexpr (std::is_trivially_destructible_v<T>) {
      (void)first;
      (void)last;
      return;
    }

    while (last != first) {
      --last;
      destroy_at(last);
    }
  }

  static void copy_trivial(T *dest, const T *src, size_type count) noexcept {
    if (count == 0) {
      return;
    }
    std::memcpy(static_cast<void *>(dest), static_cast<const void *>(src),
                static_cast<std::size_t>(count) * sizeof(T));
  }

  static void relocate_trivial(T *dest, const T *src, size_type count) noexcept {
    if (count == 0) {
      return;
    }
    std::memmove(static_cast<void *>(dest), static_cast<const void *>(src),
                 static_cast<std::size_t>(count) * sizeof(T));
  }

  static T *allocate(size_type capacity) noexcept {
    if (capacity == 0) {
      return nullptr;
    }
    if (capacity > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      detail::inline_vector_abort();
    }
    void *ptr;
    if constexpr (alignof(T) > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
      ptr = ::operator new(sizeof(T) * static_cast<std::size_t>(capacity),
                           std::align_val_t(alignof(T)), std::nothrow);
    } else {
      ptr = ::operator new(sizeof(T) * static_cast<std::size_t>(capacity), std::nothrow);
    }
    if (ptr == nullptr) {
      detail::inline_vector_abort();
    }
    return static_cast<T *>(ptr);
  }

  static void deallocate(T *ptr) noexcept {
    if constexpr (alignof(T) > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
      ::operator delete(ptr, std::align_val_t(alignof(T)));
    } else {
      ::operator delete(ptr);
    }
  }

  T *inline_data() noexcept { return inline_storage_.data(); }
  const T *inline_data() const noexcept { return inline_storage_.data(); }

  void reset_to_inline() noexcept {
    data_ = inline_data();
    size_ = 0;
    capacity_ = InlineN;
  }

  void deallocate_dynamic() noexcept {
    if (!is_inline()) {
      deallocate(data_);
    }
  }

  void copy_construct_from(const T *first, const T *last) noexcept {
    if constexpr (trivially_relocatable) {
      if (first == last) {
        return;
      }

      const size_type count =
          detail::checked_inline_vector_size(static_cast<std::size_t>(last - first));
      copy_trivial(data_ + size_, first, count);
      size_ += count;
      return;
    }

    for (const T *it = first; it != last; ++it) {
      construct_at(data_ + size_, *it);
      ++size_;
    }
  }

  void copy_from(const inline_vector &other) noexcept {
    if (other.size_ == 0) {
      return;
    }

    reserve(other.size_);
    copy_construct_from(other.data_, other.data_ + other.size_);
  }

  void move_from(inline_vector &&other) noexcept {
    if (!other.is_inline()) {
      data_ = other.data_;
      size_ = other.size_;
      capacity_ = other.capacity_;
      other.reset_to_inline();
      return;
    }

    reserve(other.size_);
    if constexpr (trivially_relocatable) {
      copy_trivial(data_, other.data_, other.size_);
      size_ = other.size_;
    } else {
      for (T &value : other) {
        construct_at(data_ + size_, std::move(value));
        ++size_;
      }
    }
    other.clear();
  }

  void grow_for_size(size_type min_capacity) noexcept {
    uint64_t next = capacity_ == 0 ? 1 : static_cast<uint64_t>(capacity_) * 2;
    next = std::max<uint64_t>(next, min_capacity);
    if (next > std::numeric_limits<size_type>::max()) {
      detail::inline_vector_abort();
    }
    grow_to(static_cast<size_type>(next));
  }

  void grow_to(size_type new_capacity) noexcept {
    T *new_data = allocate(new_capacity);
    const size_type old_size = size_;

    if constexpr (trivially_relocatable) {
      copy_trivial(new_data, data_, old_size);
    } else {
      for (size_type i = 0; i < old_size; ++i) {
        construct_at(new_data + i, std::move(data_[i]));
      }
      destroy_range(data_, data_ + old_size);
    }

    deallocate_dynamic();
    data_ = new_data;
    size_ = old_size;
    capacity_ = new_capacity;
  }

  void check_insert_size(size_type count) const noexcept {
    if (count > std::numeric_limits<size_type>::max() - size_) {
      detail::inline_vector_abort();
    }
  }

  void insert_repeated_trivial(size_type index, size_type count, const T &value) noexcept {
    if (count == 0) {
      return;
    }

    check_insert_size(count);
    T copy(value);
    const size_type old_size = size_;
    reserve(static_cast<size_type>(old_size + count));
    const size_type tail_count = static_cast<size_type>(old_size - index);
    relocate_trivial(data_ + index + count, data_ + index, tail_count);
    for (size_type i = 0; i < count; ++i) {
      copy_trivial(data_ + index + i, std::addressof(copy), 1);
    }
    size_ = static_cast<size_type>(old_size + count);
  }

  void insert_pointer_range_trivial(size_type index, const T *first, const T *last) noexcept {
    if (first == last) {
      return;
    }

    const size_type count =
        detail::checked_inline_vector_size(static_cast<std::size_t>(last - first));
    check_insert_size(count);
    const size_type old_size = size_;
    reserve(static_cast<size_type>(old_size + count));
    const size_type tail_count = static_cast<size_type>(old_size - index);
    relocate_trivial(data_ + index + count, data_ + index, tail_count);
    copy_trivial(data_ + index, first, count);
    size_ = static_cast<size_type>(old_size + count);
  }

  [[no_unique_address]] detail::InlineVectorStorage<T, InlineN> inline_storage_;
  T *data_;
  size_type size_ = 0;
  size_type capacity_ = 0;
};

template <typename T, uint32_t LhsInlineN, uint32_t RhsInlineN>
[[nodiscard]] bool operator==(const inline_vector<T, LhsInlineN> &lhs,
                              const inline_vector<T, RhsInlineN> &rhs) noexcept {
  return lhs.size() == rhs.size() && std::equal(lhs.begin(), lhs.end(), rhs.begin());
}

template <typename T, uint32_t LhsInlineN, uint32_t RhsInlineN>
[[nodiscard]] bool operator!=(const inline_vector<T, LhsInlineN> &lhs,
                              const inline_vector<T, RhsInlineN> &rhs) noexcept {
  return !(lhs == rhs);
}

template <typename T, uint32_t InlineN, typename U>
typename inline_vector<T, InlineN>::size_type erase(inline_vector<T, InlineN> &container,
                                                    const U &value) noexcept {
  const auto old_size = container.size();
  container.erase(std::remove(container.begin(), container.end(), value), container.end());
  return old_size - container.size();
}

template <typename T, uint32_t InlineN, typename Pred>
typename inline_vector<T, InlineN>::size_type erase_if(inline_vector<T, InlineN> &container,
                                                       Pred pred) noexcept {
  const auto old_size = container.size();
  container.erase(std::remove_if(container.begin(), container.end(), pred), container.end());
  return old_size - container.size();
}

} // namespace util
