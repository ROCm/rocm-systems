// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "core/trace_cache/buffer_storage.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>

#include <sys/stat.h>
#include <sys/types.h>

class flush_worker_test : public ::testing::Test
{
protected:
    void SetUp() override
    {
        test_file_path =
            "flush_test_" + std::to_string(test_counter.fetch_add(1)) + ".bin";
        std::remove(test_file_path.c_str());
        worker_sync =
            std::make_shared<rocprofsys::trace_cache::worker_synchronization_t>();
    }

    void TearDown() override { std::remove(test_file_path.c_str()); }

    rocprofsys::trace_cache::worker_synchronization_ptr_t worker_sync;
    std::string                                           test_file_path;
    static std::atomic<int>                               test_counter;
};

std::atomic<int> flush_worker_test::test_counter{ 0 };

TEST_F(flush_worker_test, start_worker_in_correct_state)
{
    bool       worker_called   = false;
    auto const worker_function = [&](rocprofsys::trace_cache::ofs_t&, bool) {
        worker_called = true;
    };

    rocprofsys::trace_cache::flush_worker_t worker(worker_function, worker_sync,
                                                   test_file_path);
    const pid_t                             current_pid = getpid();

    worker.start(current_pid);

    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    EXPECT_TRUE(worker_sync->is_running);
    EXPECT_EQ(worker_sync->origin_pid, current_pid);

    worker.stop(current_pid);
}

TEST_F(flush_worker_test, stop_worker_complete)
{
    std::atomic<bool> worker_called{ false };
    auto const        worker_function = [&](rocprofsys::trace_cache::ofs_t&, bool) {
        worker_called = true;
    };

    rocprofsys::trace_cache::flush_worker_t worker(worker_function, worker_sync,
                                                   test_file_path);
    const pid_t                             current_pid = getpid();

    worker.start(current_pid);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    worker.stop(current_pid);

    EXPECT_TRUE(worker_sync->exit_finished);
    EXPECT_FALSE(worker_sync->is_running);
    EXPECT_TRUE(worker_called);
}

TEST_F(flush_worker_test, worker_function_called_on_stop)
{
    std::atomic<int>  call_count{ 0 };
    std::atomic<bool> force_flag{ false };
    auto const        worker_function = [&](rocprofsys::trace_cache::ofs_t&, bool force) {
        call_count++;
        force_flag = force;
    };

    rocprofsys::trace_cache::flush_worker_t worker(worker_function, worker_sync,
                                                   test_file_path);
    const pid_t                             current_pid = getpid();

    worker.start(current_pid);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    worker.stop(current_pid);

    EXPECT_GE(call_count.load(), 1);
    EXPECT_TRUE(force_flag);
}

TEST_F(flush_worker_test, multiple_stop_calls_are_safe)
{
    auto const worker_function = [](rocprofsys::trace_cache::ofs_t&, bool) {};

    rocprofsys::trace_cache::flush_worker_t worker(worker_function, worker_sync,
                                                   test_file_path);
    const pid_t                             current_pid = getpid();

    worker.start(current_pid);
    // Stop immediately while the new worker may still be entering its wait.
    // This catches callback-lifetime races that a pre-stop sleep can hide.
    worker.stop(current_pid);
    worker.stop(current_pid);
    worker.stop(current_pid);

    EXPECT_TRUE(worker_sync->exit_finished);
    EXPECT_FALSE(worker_sync->is_running);
}

TEST_F(flush_worker_test, worker_factory_creates_valid_object)
{
    auto const worker_function = [](rocprofsys::trace_cache::ofs_t&, bool) {};

    auto const worker = rocprofsys::trace_cache::flush_worker_factory_t::get_worker(
        worker_function, worker_sync, test_file_path);

    EXPECT_NE(worker, nullptr);
    EXPECT_EQ(typeid(*worker), typeid(rocprofsys::trace_cache::flush_worker_t));
}

TEST_F(flush_worker_test, worker_handles_invalid_path)
{
    auto const        worker_function = [](rocprofsys::trace_cache::ofs_t&, bool) {};
    const std::string invalid_path    = "/invalid/path/file.bin";

    rocprofsys::trace_cache::flush_worker_t worker(worker_function, worker_sync,
                                                   invalid_path);
    const pid_t                             current_pid = getpid();

    EXPECT_THROW(worker.start(current_pid), std::runtime_error);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    worker.stop(current_pid);

    EXPECT_FALSE(worker_sync->exit_finished);
    EXPECT_FALSE(worker_sync->is_running);
}

namespace
{
constexpr mode_t k_owner_only = S_IRUSR | S_IWUSR;

mode_t
permissions_of(const std::string& path)
{
    struct stat status
    {};
    return ::stat(path.c_str(), &status) == 0 ? status.st_mode & ALLPERMS : 0;
}

std::string
content_of(const std::string& path)
{
    std::ifstream file{ path };
    return { std::istreambuf_iterator<char>{ file }, std::istreambuf_iterator<char>{} };
}

void
write_file(const std::string& path, const std::string& content, mode_t permissions)
{
    std::ofstream{ path } << content;
    ::chmod(path.c_str(), permissions);
}

/// Runs a worker on @p path that writes "new" when it stops.
void
run_worker(const rocprofsys::trace_cache::worker_synchronization_ptr_t& worker_sync,
           const std::string&                                           path)
{
    rocprofsys::trace_cache::flush_worker_t worker(
        [](rocprofsys::trace_cache::ofs_t& ofs, bool force) {
            if(force)
            {
                ofs << "new";
            }
        },
        worker_sync, path);
    // No umask: the worker alone decides who may read the file.
    const mode_t previous_mask = ::umask(0);
    worker.start(getpid());
    ::umask(previous_mask);
    worker.stop(getpid());
}
}  // namespace

TEST_F(flush_worker_test, cache_file_is_for_its_owner_only)
{
    run_worker(worker_sync, test_file_path);

    EXPECT_EQ(permissions_of(test_file_path), k_owner_only);
    EXPECT_EQ(content_of(test_file_path), "new");
}

TEST_F(flush_worker_test, file_or_link_left_at_the_path_is_replaced)
{
    constexpr mode_t  k_open_to_all = DEFFILEMODE;
    const std::string target        = test_file_path + ".target";

    write_file(test_file_path, "left by an earlier run", k_open_to_all);
    // A second name of the old file shows what somebody who has it open reads.
    std::filesystem::remove(target);
    std::filesystem::create_hard_link(test_file_path, target);
    run_worker(worker_sync, test_file_path);
    EXPECT_EQ(permissions_of(test_file_path), k_owner_only);
    EXPECT_EQ(content_of(test_file_path), "new");
    // The old file is not written to.
    EXPECT_EQ(content_of(target), "left by an earlier run");
    EXPECT_EQ(permissions_of(target), k_open_to_all);

    std::filesystem::remove(test_file_path);
    std::filesystem::remove(target);
    write_file(target, "somebody else's", k_open_to_all);
    std::filesystem::create_symlink(target, test_file_path);
    run_worker(worker_sync, test_file_path);
    EXPECT_FALSE(std::filesystem::is_symlink(test_file_path));
    EXPECT_EQ(permissions_of(test_file_path), k_owner_only);
    EXPECT_EQ(content_of(test_file_path), "new");
    // The link's target is untouched.
    EXPECT_EQ(content_of(target), "somebody else's");
    EXPECT_EQ(permissions_of(target), k_open_to_all);

    std::filesystem::remove(target);
}

TEST_F(flush_worker_test, different_pid_start_stop)
{
    std::atomic<bool> worker_called{ false };
    auto const        worker_function = [&](rocprofsys::trace_cache::ofs_t&, bool) {
        worker_called = true;
    };

    rocprofsys::trace_cache::flush_worker_t worker(worker_function, worker_sync,
                                                   test_file_path);
    const pid_t                             parent_pid = getpid();

    worker.start(parent_pid);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    EXPECT_TRUE(worker_sync->is_running);
    EXPECT_EQ(worker_sync->origin_pid, parent_pid);

    const pid_t child_pid = fork();
    if(child_pid == 0)
    {
        const pid_t current_child_pid = getpid();
        worker.stop(current_child_pid);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        const bool still_running = worker_sync->is_running;
        const bool exit_finished = worker_sync->exit_finished;

        _exit(still_running ? 1 : (exit_finished ? 2 : 0));
    }

    int status;
    waitpid(child_pid, &status, 0);
    const int child_exit_code = WEXITSTATUS(status);

    EXPECT_EQ(child_exit_code, 0);
    EXPECT_FALSE(worker_sync->exit_finished);
    EXPECT_TRUE(worker_sync->is_running);

    worker.stop(parent_pid);
    EXPECT_TRUE(worker_sync->exit_finished);
    EXPECT_FALSE(worker_sync->is_running);
    EXPECT_TRUE(worker_called);
}
