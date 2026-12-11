// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <gmock/gmock.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <vector>

namespace rocprofsys::services::threads::tests
{
/// Directory `task_reader` lists.
inline constexpr std::string_view k_task_directory = "/proc/self/task";

/// The posix backend functions `task_reader` calls, as instance methods because gmock
/// cannot mock static functions. `mock_posix` forwards to the instance of the running
/// test.
struct gmock_posix_api
{
    MOCK_METHOD(std::optional<std::vector<std::string>>, list_directory,
                (std::string_view path));
    MOCK_METHOD(std::optional<std::string>, read_file, (std::string_view path));
};

inline gmock_posix_api* g_posix_api = nullptr;

/// Policy for `task_reader`, `thread_watcher` and `thread_monitor` in tests.
struct mock_posix
{
    static std::optional<std::vector<std::string>> list_directory(std::string_view path)
    {
        return g_posix_api->list_directory(path);
    }

    static std::optional<std::string> read_file(std::string_view path)
    {
        return g_posix_api->read_file(path);
    }
};

/// Owns the strict mock of one test and routes `mock_posix` to it. Expectations are
/// verified when the session is destroyed.
struct posix_mock_session
{
    posix_mock_session() { g_posix_api = &api; }
    ~posix_mock_session() { g_posix_api = nullptr; }

    posix_mock_session(const posix_mock_session&)            = delete;
    posix_mock_session& operator=(const posix_mock_session&) = delete;
    posix_mock_session(posix_mock_session&&)                 = delete;
    posix_mock_session& operator=(posix_mock_session&&)      = delete;

    testing::StrictMock<gmock_posix_api> api;
};

/// One entry of a scripted /proc/self/task listing. No start ticks means the stat file
/// of the thread cannot be read.
struct listed_thread
{
    pid_t                        tid;
    std::optional<std::uint64_t> start_ticks;
};

inline std::string
task_file_path(pid_t tid, std::string_view file)
{
    return std::string{ k_task_directory } + "/" + std::to_string(tid) + "/" +
           std::string{ file };
}

/// A stat line whose comm is `comm` and whose field 22 is `start_ticks`; fields 3..21
/// and the ones after 22 are placeholders.
inline std::string
stat_line(pid_t tid, std::string_view comm, std::uint64_t start_ticks)
{
    return std::to_string(tid) + " (" + std::string{ comm } +
           ") S 1 100 100 0 -1 4194304 10 0 0 0 5 6 0 0 20 0 3 0 " +
           std::to_string(start_ticks) + " 1000000 250 ";
}

/// Expect one listing of /proc/self/task and one stat read of each listed thread.
/// `on_list` runs inside the listing call.
inline void
expect_listing(gmock_posix_api& api, const std::vector<listed_thread>& threads,
               const std::function<void()>& on_list = {})
{
    std::vector<std::string> entries;
    entries.reserve(threads.size());
    for(const auto& thread : threads)
    {
        entries.push_back(std::to_string(thread.tid));
    }
    const auto listing = std::optional<std::vector<std::string>>{ entries };

    const auto list_action =
        on_list
            ? testing::Action<std::optional<std::vector<std::string>>(
                  std::string_view)>{ testing::DoAll(testing::InvokeWithoutArgs(on_list),
                                                     testing::Return(listing)) }
            : testing::Action<std::optional<std::vector<std::string>>(std::string_view)>{
                  testing::Return(listing)
              };
    EXPECT_CALL(api, list_directory(testing::StrEq(std::string{ k_task_directory })))
        .WillOnce(list_action)
        .RetiresOnSaturation();

    for(const auto& thread : threads)
    {
        const auto stat = thread.start_ticks.has_value()
                              ? std::optional<std::string>{ stat_line(
                                    thread.tid, "thread", *thread.start_ticks) }
                              : std::nullopt;
        EXPECT_CALL(api, read_file(testing::StrEq(task_file_path(thread.tid, "stat"))))
            .WillOnce(testing::Return(stat))
            .RetiresOnSaturation();
    }
}

/// Expect one listing of /proc/self/task that fails.
inline void
expect_failed_listing(gmock_posix_api& api)
{
    EXPECT_CALL(api, list_directory(testing::StrEq(std::string{ k_task_directory })))
        .WillOnce(testing::Return(std::nullopt))
        .RetiresOnSaturation();
}

/// Expect one read of the name of `tid`.
inline void
expect_comm(gmock_posix_api& api, pid_t tid, std::string_view name)
{
    EXPECT_CALL(api, read_file(testing::StrEq(task_file_path(tid, "comm"))))
        .WillOnce(
            testing::Return(std::optional<std::string>{ std::string{ name } + "\n" }))
        .RetiresOnSaturation();
}
}  // namespace rocprofsys::services::threads::tests
