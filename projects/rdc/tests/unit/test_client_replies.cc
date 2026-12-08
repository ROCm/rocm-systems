/*
Copyright (c) 2026 - present Advanced Micro Devices, Inc. All rights reserved.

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

// The standalone client against a fake server: replies that state more entries than they
// carry, which the client must count as they are, and diagnostic runs, whose configuration
// and progress messages the client must handle as embedded RDC does.

#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "rdc.grpc.pb.h"  // NOLINT
#include "rdc/rdc.h"

namespace {

constexpr uint32_t kGpuId = 7;
constexpr uint32_t kPid = 42;
// The progress messages of each diagnostic run of the service.
const char* const kProgress[] = {"DiagnosticRun started", "DiagnosticRun finished"};

// What the service sends.
struct Replies {
  int group_ids = 0;  // ids in each group and field group list
  int processes = 1;  // processes of the job
  int gpus = 1;       // GPUs of the job
  int policies = 1;   // policies of the group
};

// Replies that claim more GPUs, processes and policies than they carry, or carry more
// than RDC holds.
class OverstatingService final : public ::rdc::RdcAPI::Service {
 public:
  explicit OverstatingService(Replies replies) : replies_(replies) {}

  ::grpc::Status GetJobStats(::grpc::ServerContext*, const ::rdc::GetJobStatsRequest*,
                             ::rdc::GetJobStatsResponse* reply) override {
    reply->set_status(RDC_ST_OK);
    reply->set_num_gpus(RDC_MAX_NUM_GPUS_PER_JOB);
    for (int i = 0; i < replies_.gpus; i++) {
      reply->add_gpus()->set_gpu_id(kGpuId + i);
    }
    reply->set_num_processes(RDC_MAX_NUM_PROCESSES_STATUS);
    for (int i = 0; i < replies_.processes; i++) {
      ::rdc::RdcProcessStatsInfo* process = reply->add_processes();
      process->set_pid(kPid + i);
      process->set_process_name("replied");
    }
    return ::grpc::Status::OK;
  }

  ::grpc::Status GetPolicy(::grpc::ServerContext*, const ::rdc::GetPolicyRequest*,
                           ::rdc::GetPolicyResponse* reply) override {
    reply->set_status(RDC_ST_OK);
    ::rdc::PolicyResponse* response = reply->mutable_response();
    response->set_count(RDC_MAX_POLICY_SETTINGS);
    for (int i = 0; i < replies_.policies; i++) {
      ::rdc::Policy* policy = response->add_policies();
      policy->mutable_condition()->set_type(::rdc::PolicyCondition_Type_COND_THERMAL);
      policy->mutable_condition()->set_value(90);
    }
    return ::grpc::Status::OK;
  }

  ::grpc::Status GetGroupAllIds(::grpc::ServerContext*, const ::rdc::Empty*,
                                ::rdc::GetGroupAllIdsResponse* reply) override {
    reply->set_status(RDC_ST_OK);
    for (int i = 0; i < replies_.group_ids; i++) {
      reply->add_group_ids(i);
    }
    return ::grpc::Status::OK;
  }

  ::grpc::Status GetFieldGroupAllIds(::grpc::ServerContext*, const ::rdc::Empty*,
                                     ::rdc::GetFieldGroupAllIdsResponse* reply) override {
    reply->set_status(RDC_ST_OK);
    for (int i = 0; i < replies_.group_ids; i++) {
      reply->add_field_group_ids(i);
    }
    return ::grpc::Status::OK;
  }

  // A run sends the progress messages, then a result without test cases.
  ::grpc::Status DiagnosticRun(
      ::grpc::ServerContext*, const ::rdc::DiagnosticRunRequest* request,
      ::grpc::ServerWriter<::rdc::DiagnosticRunResponse>* writer) override {
    record(request->config());
    for (const char* message : kProgress) {
      ::rdc::DiagnosticRunResponse reply;
      reply.set_log(message);
      writer->Write(reply);
    }
    ::rdc::DiagnosticRunResponse reply;
    reply.set_status(RDC_ST_OK);
    reply.mutable_response()->set_results_count(0);
    writer->Write(reply);
    return ::grpc::Status::OK;
  }

  ::grpc::Status DiagnosticTestCaseRun(
      ::grpc::ServerContext*, const ::rdc::DiagnosticTestCaseRunRequest* request,
      ::grpc::ServerWriter<::rdc::DiagnosticTestCaseRunResponse>* writer) override {
    record(request->config());
    for (const char* message : kProgress) {
      ::rdc::DiagnosticTestCaseRunResponse reply;
      reply.set_log(message);
      writer->Write(reply);
    }
    ::rdc::DiagnosticTestCaseRunResponse reply;
    reply.set_status(RDC_ST_OK);
    reply.mutable_result();  // a result of no GPU
    writer->Write(reply);
    return ::grpc::Status::OK;
  }

  // The configuration of each diagnostic run, in order.
  std::vector<std::string> configs() {
    std::lock_guard<std::mutex> lock(mutex_);
    return configs_;
  }

 private:
  void record(const std::string& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    configs_.push_back(config);
  }

  const Replies replies_;
  std::mutex mutex_;
  std::vector<std::string> configs_;
};

// An OverstatingService on an abstract Unix socket, which leaves nothing behind, and an
// RDC client connected to it.
class Session {
 public:
  explicit Session(Replies replies = {}) : service_(replies) {
    const std::string address = "unix-abstract:rdc_client_replies_" + std::to_string(getpid());
    ::grpc::ServerBuilder builder;
    builder.AddListeningPort(address, ::grpc::InsecureServerCredentials());
    builder.RegisterService(&service_);
    server_ = builder.BuildAndStart();
    if (!server_ || rdc_init(0) != RDC_ST_OK ||
        rdc_connect(address.c_str(), &handle_, nullptr, nullptr, nullptr) != RDC_ST_OK) {
      ADD_FAILURE() << "cannot start a server on " << address << " and connect to it";
      handle_ = nullptr;
    }
  }

  ~Session() {
    if (handle_ != nullptr) {
      rdc_disconnect(handle_);
      rdc_shutdown();
    }
    if (server_) {
      server_->Shutdown();
    }
  }

  rdc_handle_t handle() const { return handle_; }
  std::vector<std::string> configs() { return service_.configs(); }

 private:
  OverstatingService service_;
  std::unique_ptr<::grpc::Server> server_;
  rdc_handle_t handle_ = nullptr;
};

// Reading past a repeated field can crash, so each check runs in a child process that
// starts its own server. The session ends before _exit(), which skips destructors.
class RdcClientRepliesTest : public ::testing::Test {
 protected:
  void SetUp() override { GTEST_FLAG_SET(death_test_style, "threadsafe"); }
};

// The progress messages that the callback got, with their cookies.
std::vector<std::pair<void*, std::string>> g_progress;

void record_progress(void* cookie, void* message) {
  g_progress.emplace_back(cookie, static_cast<const char*>(message));
}

// The client printed rdcd's progress messages to stdout and did not call the callback.
// Like embedded RDC, it now passes them to the callback with its cookie, also a NULL one,
// and prints nothing. Runs in the child process of the test below.
void check_diagnostic_progress() {
  bool ok = true;
  {
    Session session;
    auto response = std::make_unique<rdc_diag_response_t>();
    auto result = std::make_unique<rdc_diag_test_result_t>();
    int cookie = 0;
    for (void* given : {static_cast<void*>(&cookie), static_cast<void*>(nullptr)}) {
      rdc_diag_callback_t callback = {record_progress, given};
      const std::vector<std::pair<void*, std::string>> want = {{given, kProgress[0]},
                                                               {given, kProgress[1]}};
      ::testing::internal::CaptureStdout();
      g_progress.clear();
      const rdc_status_t run = rdc_diagnostic_run(session.handle(), 1, RDC_DIAG_LVL_SHORT, nullptr,
                                                  0, response.get(), &callback);
      const bool run_ok = run == RDC_ST_OK && g_progress == want;
      g_progress.clear();
      const rdc_status_t one = rdc_test_case_run(session.handle(), 1, RDC_DIAG_NODE_TOPOLOGY,
                                                 nullptr, 0, result.get(), &callback);
      const bool one_ok = one == RDC_ST_OK && g_progress == want;
      // Without a callback, the messages go nowhere.
      rdc_diagnostic_run(session.handle(), 1, RDC_DIAG_LVL_SHORT, nullptr, 0, response.get(),
                         nullptr);
      const std::string printed = ::testing::internal::GetCapturedStdout();
      if (!run_ok || !one_ok || !printed.empty()) {
        fprintf(stderr, "cookie %p: status %d and %d, printed '%s'\n", given, run, one,
                printed.c_str());
        ok = false;
      }
    }
  }
  _exit(ok ? 0 : 1);
}

TEST_F(RdcClientRepliesTest, DiagnosticProgressGoesToTheCallbackNotToStdout) {
  EXPECT_EXIT(check_diagnostic_progress(), ::testing::ExitedWithCode(0), "");
}

TEST_F(RdcClientRepliesTest, InvalidDiagnosticLevelIsNotSent) {
  Session session;
  ASSERT_NE(session.handle(), nullptr);
  auto response = std::make_unique<rdc_diag_response_t>();
  EXPECT_EQ(rdc_diagnostic_run(session.handle(), 1, RDC_DIAG_LVL_INVALID, nullptr, 0,
                               response.get(), nullptr),
            RDC_ST_BAD_PARAMETER);
  EXPECT_TRUE(session.configs().empty());
}

// The client sent the configuration up to its first NUL byte, whatever config_size said: it
// read past a configuration without one, and sent one with a size of 0, which embedded RDC
// takes as no configuration. Only single tests accept nonempty configurations.
void check_config_size() {
  bool ok = false;
  {
    Session session;
    // 16 bytes without a NUL, at the end of a page that a page no one can read follows.
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    void* pages =
        mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (pages == MAP_FAILED || mprotect(static_cast<char*>(pages) + page, page, PROT_NONE) != 0) {
      fprintf(stderr, "cannot map the pages\n");
      _exit(2);
    }
    char* config = static_cast<char*>(pages) + page - 16;
    memset(config, 'x', 16);
    auto response = std::make_unique<rdc_diag_response_t>();
    auto result = std::make_unique<rdc_diag_test_result_t>();
    const rdc_status_t run = rdc_diagnostic_run(session.handle(), 1, RDC_DIAG_LVL_SHORT, config, 16,
                                                response.get(), nullptr);
    const rdc_status_t one = rdc_test_case_run(session.handle(), 1, RDC_DIAG_NODE_TOPOLOGY, config,
                                               16, result.get(), nullptr);
    const rdc_status_t empty = rdc_diagnostic_run(session.handle(), 1, RDC_DIAG_LVL_SHORT, "abc", 0,
                                                  response.get(), nullptr);
    const std::vector<std::string> want = {std::string(16, 'x'), ""};
    const std::vector<std::string> sent = session.configs();
    ok = run == RDC_ST_NOT_SUPPORTED && one == RDC_ST_OK && empty == RDC_ST_OK && sent == want;
    if (!ok) {
      fprintf(stderr, "status %d, %d and %d; %zu configurations sent\n", run, one, empty,
              sent.size());
    }
  }
  _exit(ok ? 0 : 1);
}

TEST_F(RdcClientRepliesTest, DiagnosticsSendConfigSizeBytesOfTheConfiguration) {
  EXPECT_EXIT(check_config_size(), ::testing::ExitedWithCode(0), "");
}

TEST_F(RdcClientRepliesTest, ConfigEndingInsideAUtf8Character) {
  Session session;
  ASSERT_NE(session.handle(), nullptr);
  auto response = std::make_unique<rdc_diag_response_t>();
  auto result = std::make_unique<rdc_diag_test_result_t>();
  const char config[] = "\xc3\xa9";
  EXPECT_EQ(rdc_diagnostic_run(session.handle(), 1, RDC_DIAG_LVL_SHORT, config, 1, response.get(),
                               nullptr),
            RDC_ST_NOT_SUPPORTED);
  EXPECT_EQ(rdc_test_case_run(session.handle(), 1, RDC_DIAG_NODE_TOPOLOGY, config, 1, result.get(),
                              nullptr),
            RDC_ST_CLIENT_ERROR);
  EXPECT_TRUE(session.configs().empty());
}

TEST_F(RdcClientRepliesTest, JobStatsCountWhatTheReplyCarries) {
  EXPECT_EXIT(
      {
        bool ok = false;
        {
          Session session;
          // The caller's job info, as left by an earlier call.
          auto info = std::make_unique<rdc_job_info_t>();
          memset(info.get(), 0xA5, sizeof(*info));
          rdc_status_t status = rdc_job_get_stats(session.handle(), "job", info.get());
          ok = status == RDC_ST_OK && info->num_gpus == 1 && info->gpus[0].gpu_id == kGpuId &&
               info->gpus[1].gpu_id == 0 && info->num_processes == 1 &&
               info->processes[0].pid == kPid && info->processes[1].pid == 0;
          if (!ok) {
            fprintf(stderr, "status %d, %u GPUs, %u processes\n", status, info->num_gpus,
                    info->num_processes);
          }
        }
        _exit(ok ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST_F(RdcClientRepliesTest, PoliciesCountWhatTheReplyCarries) {
  EXPECT_EXIT(
      {
        bool ok = false;
        {
          Session session;
          rdc_policy_t policies[RDC_MAX_POLICY_SETTINGS] = {};
          uint32_t count = 0;
          rdc_status_t status = rdc_policy_get(session.handle(), 1, &count, policies);
          ok = status == RDC_ST_OK && count == 1 &&
               policies[0].condition.type == RDC_POLICY_COND_THERMAL &&
               policies[0].condition.value == 90;
          if (!ok) {
            fprintf(stderr, "status %d, %u policies\n", status, count);
          }
        }
        _exit(ok ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST_F(RdcClientRepliesTest, RejectsMorePoliciesThanRdcHolds) {
  EXPECT_EXIT(
      {
        bool ok = false;
        {
          Replies replies;
          replies.policies = RDC_MAX_POLICY_SETTINGS + 1;
          Session session(replies);
          rdc_policy_t policies[RDC_MAX_POLICY_SETTINGS] = {};
          constexpr uint32_t kUnset = 12345;  // the count must stay as it is
          uint32_t count = kUnset;
          rdc_status_t status = rdc_policy_get(session.handle(), 1, &count, policies);
          ok = status == RDC_ST_BAD_PARAMETER && count == kUnset;
          if (!ok) {
            fprintf(stderr, "status %d, count %u\n", status, count);
          }
        }
        _exit(ok ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "");
}

// RDC holds as many groups as field groups; the service lists that many of each.
static_assert(RDC_MAX_NUM_GROUPS == RDC_MAX_NUM_FIELD_GROUPS);

TEST_F(RdcClientRepliesTest, ListsAsManyGroupsAsRdcHolds) {
  EXPECT_EXIT(
      {
        bool ok = false;
        {
          Session session({RDC_MAX_NUM_GROUPS});
          rdc_gpu_group_t groups[RDC_MAX_NUM_GROUPS] = {};
          rdc_field_grp_t field_groups[RDC_MAX_NUM_FIELD_GROUPS] = {};
          uint32_t count = 0;
          uint32_t field_count = 0;
          rdc_status_t status = rdc_group_get_all_ids(session.handle(), groups, &count);
          rdc_status_t field_status =
              rdc_group_field_get_all_ids(session.handle(), field_groups, &field_count);
          ok = status == RDC_ST_OK && count == RDC_MAX_NUM_GROUPS &&
               groups[RDC_MAX_NUM_GROUPS - 1] == RDC_MAX_NUM_GROUPS - 1 &&
               field_status == RDC_ST_OK && field_count == RDC_MAX_NUM_FIELD_GROUPS;
          if (!ok) {
            fprintf(stderr, "status %d, %u groups; status %d, %u field groups\n", status, count,
                    field_status, field_count);
          }
        }
        _exit(ok ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST_F(RdcClientRepliesTest, RejectsMoreGroupsThanRdcHolds) {
  EXPECT_EXIT(
      {
        bool ok = false;
        {
          Session session({RDC_MAX_NUM_GROUPS + 1});
          rdc_gpu_group_t groups[RDC_MAX_NUM_GROUPS] = {};
          rdc_field_grp_t field_groups[RDC_MAX_NUM_FIELD_GROUPS] = {};
          constexpr uint32_t kUnset = 12345;  // the counts must stay as they are
          uint32_t count = kUnset;
          uint32_t field_count = kUnset;
          rdc_status_t status = rdc_group_get_all_ids(session.handle(), groups, &count);
          rdc_status_t field_status =
              rdc_group_field_get_all_ids(session.handle(), field_groups, &field_count);
          ok = status == RDC_ST_MAX_LIMIT && count == kUnset && field_status == RDC_ST_MAX_LIMIT &&
               field_count == kUnset;
          if (!ok) {
            fprintf(stderr, "status %d, count %u; status %d, count %u\n", status, count,
                    field_status, field_count);
          }
        }
        _exit(ok ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST_F(RdcClientRepliesTest, RejectsMoreProcessesThanAJobHolds) {
  EXPECT_EXIT(
      {
        bool ok = false;
        {
          Session session({0, RDC_MAX_NUM_PROCESSES_STATUS + 1});
          auto info = std::make_unique<rdc_job_info_t>();
          rdc_status_t status = rdc_job_get_stats(session.handle(), "job", info.get());
          ok = status == RDC_ST_BAD_PARAMETER;
          if (!ok) {
            fprintf(stderr, "status %d\n", status);
          }
        }
        _exit(ok ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST_F(RdcClientRepliesTest, RejectsMoreGpusThanAJobHolds) {
  EXPECT_EXIT(
      {
        bool ok = false;
        {
          Replies replies;
          replies.gpus = RDC_MAX_NUM_GPUS_PER_JOB + 1;
          Session session(replies);
          auto info = std::make_unique<rdc_job_info_t>();
          rdc_status_t status = rdc_job_get_stats(session.handle(), "job", info.get());
          ok = status == RDC_ST_BAD_PARAMETER;
          if (!ok) {
            fprintf(stderr, "status %d\n", status);
          }
        }
        _exit(ok ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "");
}

// The client sent all the field IDs it was given: rdcd refused more than a field group
// holds, which the client returned as RDC_ST_CLIENT_ERROR, and a count larger than the
// array made it read past the array. Like embedded RDC, it now returns RDC_ST_MAX_LIMIT
// without reading the IDs or calling rdcd (the service here does not create field groups).
TEST_F(RdcClientRepliesTest, RefusesMoreFieldIdsThanAFieldGroupHolds) {
  EXPECT_EXIT(
      {
        bool ok = false;
        {
          Session session;
          rdc_field_t ids[RDC_MAX_FIELD_IDS_PER_FIELD_GROUP + 1];
          for (rdc_field_t& id : ids) {
            id = RDC_FI_GPU_TEMP;
          }
          constexpr rdc_field_grp_t kUnset = 12345;  // must stay as it is
          rdc_field_grp_t group = kUnset;
          const rdc_status_t over = rdc_group_field_create(
              session.handle(), RDC_MAX_FIELD_IDS_PER_FIELD_GROUP + 1, ids, "fields", &group);
          const rdc_status_t huge =
              rdc_group_field_create(session.handle(), UINT32_MAX, ids, "fields", &group);
          ok = over == RDC_ST_MAX_LIMIT && huge == RDC_ST_MAX_LIMIT && group == kUnset;
          if (!ok) {
            fprintf(stderr, "status %d and %d, group %u\n", over, huge, group);
          }
        }
        _exit(ok ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "");
}

}  // namespace
