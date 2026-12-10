/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Aggregation isolation of a collective task: the aggIsolate and CTAPolicy that collTaskAppend writes.
// Included into enqueue-test.cc's translation unit; see README.md.

// ===========================================================================
// ROCM-35468: calls that should aggregate in an ncclGroup are isolated, so each launches its own kernel.
//
// Whether N grouped collectives share one kernel is decided when each is appended: scheduleCollTasksToPlan
// does not merge a task whose aggIsolate is set. aggIsolate is therefore the cheapest leading indicator of
// the reported "N kernels instead of 1", and these tests read it straight off the task. No GPU, no group,
// no scheduling, and no profiler are involved.
//
// What is expected, from nccl.h.in and the rearch path (task_prep/task_posttuning.cc:77-79):
//   * a plain call, and a Config call whose CTAPolicy is unset (config == NULL, an untouched
//     NCCL_COLLCONFIG_INITIALIZER, a profiler-tag-only config), behave identically: they aggregate
//     whatever the communicator's CTAPolicy is;
//   * only a per-call value that RESOLVES to something other than the comm policy isolates, as do the
//     resource caps (minCTAs/maxCTAs/nvlsCTAs) and an algorithm selection.
//
// The pitfall: info->collConfig.CTAPolicy is the RAW per-call value. It is INT_MIN when unset (never equal to a
// valid policy) and 0 for a plain call (a zero-filled config, which differs from a comm policy of 1 or 2).
// collTaskAppend must resolve it (env > per-call > comm) before comparing it with the comm policy, and must
// store the resolved value in t->CTAPolicy for the tuning stages.
//
// The tests marked "control" would pass even without the resolution; they show that real isolation requests
// still isolate.
// ===========================================================================

namespace {

// The task collTaskAppend queued, reduced to what these tests read.
struct AggResult {
  bool aggIsolate;
  int CTAPolicy;
};

// What ncclParseCollConfig (config/collconfig.cc:48, faked in this binary) hands collTaskAppend:
// a NULL config becomes the initializer with size 0 ("no user config"); a user config keeps its own fields.
ncclCollConfig_t ParsedCollConfig(const ncclCollConfig_t* user) {
  ncclCollConfig_t parsed = NCCL_COLLCONFIG_INITIALIZER;
  if (user == nullptr) {
    parsed.magic = 0;
    parsed.size = 0;
  } else {
    parsed = *user;
  }
  return parsed;
}

// Append one AllReduce on a communicator whose CTAPolicy is commPolicy, and return what it queued.
// The plain API leaves info.collConfig zero-filled (aggregate-initialised ncclInfo); the Config API fills it
// with ParsedCollConfig. `config` is that raw value (nullptr and the plain API are NOT the same here).
AggResult AppendAllReduce(int commPolicy, const ncclCollConfig_t* config /* nullptr: leave zero-filled */) {
  CollTaskComm cc;
  cc.get()->config.CTAPolicy = commPolicy;
  // Built here, not with task-append.inc's MakeCollInfo: a test file must not use another file's helper.
  ncclInfo info{};
  info.comm = cc.get();
  info.coll = ncclFuncAllReduce;
  info.op = ncclSum;
  info.datatype = ncclFloat32;
  info.count = static_cast<size_t>(cc.get()->nRanks);
  info.chunkSteps = 1;
  info.sliceSteps = 1;
  if (config != nullptr) info.collConfig = *config;
  ncclDevRedOpFull opDev{};
  EXPECT_EQ(ncclSuccess, collTaskAppend(cc.get(), &info, opDev));
  EXPECT_EQ(1, cc.get()->planner.nTasksColl);
  const ncclTaskColl* t = ncclTaskCollSorterDequeueAll(&cc.get()->planner.collSorter);
  if (t == nullptr) {
    ADD_FAILURE() << "collTaskAppend queued no task";
    return {true, 0};
  }
  return {t->aggIsolate, t->CTAPolicy};
}

constexpr int kCommPolicies[] = {NCCL_CTA_POLICY_DEFAULT, NCCL_CTA_POLICY_EFFICIENCY, NCCL_CTA_POLICY_ZERO};

}  // namespace

// ---- Baseline and the plain-API half of the report ------------------------

TEST_F(EnqueueMicrotest, CollAggIsolate_PlainCallOnDefaultCommPolicy_Aggregates) {
  // Control: the case that never needed the resolution.
  AggResult r = AppendAllReduce(NCCL_CTA_POLICY_DEFAULT, nullptr);
  EXPECT_FALSE(r.aggIsolate);
}

TEST_F(EnqueueMicrotest, CollAggIsolate_PlainCallOnNonDefaultCommPolicy_AggregatesAndKeepsThePolicy) {
  // NCCL_CTA_POLICY=1/2 folds into comm->config.CTAPolicy at init. The plain call's zero-filled config is
  // "no config", so it inherits that policy instead of reading as an explicit DEFAULT that differs from it.
  for (int commPolicy : kCommPolicies) {
    SCOPED_TRACE(::testing::Message() << "comm CTAPolicy=" << commPolicy);
    AggResult r = AppendAllReduce(commPolicy, nullptr);
    EXPECT_FALSE(r.aggIsolate);
    EXPECT_EQ(commPolicy, r.CTAPolicy);
  }
}

// ---- Config API with CTAPolicy unset --------------------------------------

TEST_F(EnqueueMicrotest, CollAggIsolate_ConfigNull_AggregatesLikePlain) {
  // "config == NULL is equivalent to the plain API" (nccl.h.in).
  for (int commPolicy : kCommPolicies) {
    SCOPED_TRACE(::testing::Message() << "comm CTAPolicy=" << commPolicy);
    ncclCollConfig_t cfg = ParsedCollConfig(nullptr);
    AggResult r = AppendAllReduce(commPolicy, &cfg);
    EXPECT_FALSE(r.aggIsolate);
  }
}

TEST_F(EnqueueMicrotest, CollAggIsolate_ConfigNothingSet_AggregatesLikePlain) {
  // A config straight from NCCL_COLLCONFIG_INITIALIZER sets nothing.
  for (int commPolicy : kCommPolicies) {
    SCOPED_TRACE(::testing::Message() << "comm CTAPolicy=" << commPolicy);
    ncclCollConfig_t init = NCCL_COLLCONFIG_INITIALIZER;
    ncclCollConfig_t cfg = ParsedCollConfig(&init);
    AggResult r = AppendAllReduce(commPolicy, &cfg);
    EXPECT_FALSE(r.aggIsolate);
  }
}

TEST_F(EnqueueMicrotest, CollAggIsolate_ConfigProfilerTagOnly_AggregatesLikePlain) {
  // userProfilerTag "does not affect execution" (nccl.h.in).
  for (int commPolicy : kCommPolicies) {
    SCOPED_TRACE(::testing::Message() << "comm CTAPolicy=" << commPolicy);
    ncclCollConfig_t init = NCCL_COLLCONFIG_INITIALIZER;
    init.userProfilerTag = 0x1234;
    ncclCollConfig_t cfg = ParsedCollConfig(&init);
    AggResult r = AppendAllReduce(commPolicy, &cfg);
    EXPECT_FALSE(r.aggIsolate);
  }
}

TEST_F(EnqueueMicrotest, CollAggIsolate_ConfigWithCTAPolicyUnset_TaskCarriesTheCommPolicy) {
  // "UNDEF == inherit comm-level CTAPolicy" (nccl.h.in), so the task carries the comm policy rather than the
  // raw UNDEF sentinel.
  for (int commPolicy : kCommPolicies) {
    SCOPED_TRACE(::testing::Message() << "comm CTAPolicy=" << commPolicy);
    ncclCollConfig_t init = NCCL_COLLCONFIG_INITIALIZER;
    ncclCollConfig_t cfg = ParsedCollConfig(&init);
    AggResult r = AppendAllReduce(commPolicy, &cfg);
    EXPECT_EQ(commPolicy, r.CTAPolicy);
  }
}

// ---- Controls: explicit requests behave as designed -----------------------

TEST_F(EnqueueMicrotest, CollAggIsolate_ConfigCTAPolicyExplicitlyDefaultOnDefaultComm_Aggregates) {
  // Control, and the reporter's workaround: an explicit DEFAULT equals the comm policy.
  ncclCollConfig_t init = NCCL_COLLCONFIG_INITIALIZER;
  init.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
  ncclCollConfig_t cfg = ParsedCollConfig(&init);
  AggResult r = AppendAllReduce(NCCL_CTA_POLICY_DEFAULT, &cfg);
  EXPECT_FALSE(r.aggIsolate);
}

TEST_F(EnqueueMicrotest, CollAggIsolate_ConfigCTAPolicyDifferingFromComm_Isolates) {
  // Control: a per-call policy that differs from the comm's is a real isolation request.
  ncclCollConfig_t init = NCCL_COLLCONFIG_INITIALIZER;
  init.CTAPolicy = NCCL_CTA_POLICY_EFFICIENCY;
  ncclCollConfig_t cfg = ParsedCollConfig(&init);
  AggResult r = AppendAllReduce(NCCL_CTA_POLICY_DEFAULT, &cfg);
  EXPECT_TRUE(r.aggIsolate);
  EXPECT_EQ(NCCL_CTA_POLICY_EFFICIENCY, r.CTAPolicy);
}

TEST_F(EnqueueMicrotest, CollAggIsolate_ConfigResourceCaps_Isolate) {
  // Control: minCTAs/maxCTAs and nvlsCTAs isolate whatever the comm policy is.
  for (int commPolicy : kCommPolicies) {
    SCOPED_TRACE(::testing::Message() << "comm CTAPolicy=" << commPolicy);
    ncclCollConfig_t minCfg = NCCL_COLLCONFIG_INITIALIZER;
    minCfg.minCTAs = 2;
    ncclCollConfig_t maxCfg = NCCL_COLLCONFIG_INITIALIZER;
    maxCfg.maxCTAs = 4;
    ncclCollConfig_t nvlsCfg = NCCL_COLLCONFIG_INITIALIZER;
    nvlsCfg.nvlsCTAs = 2;
    for (const ncclCollConfig_t* c : {&minCfg, &maxCfg, &nvlsCfg}) {
      ncclCollConfig_t cfg = ParsedCollConfig(c);
      EXPECT_TRUE(AppendAllReduce(commPolicy, &cfg).aggIsolate);
    }
  }
}

TEST_F(EnqueueMicrotest, CollAggIsolate_EnvCtaPolicyOverride_IgnoresThePerCallPolicy) {
  // NCCL_CTA_POLICY is folded into the comm policy at init and then wins over a per-call value
  // (ncclCollConfigResolveCTAPolicy), so an explicit per-call DEFAULT neither isolates nor changes the policy.
  g_envCtaPolicy = NCCL_CTA_POLICY_EFFICIENCY;
  ncclCollConfig_t init = NCCL_COLLCONFIG_INITIALIZER;
  init.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
  ncclCollConfig_t cfg = ParsedCollConfig(&init);
  AggResult r = AppendAllReduce(NCCL_CTA_POLICY_EFFICIENCY, &cfg);
  EXPECT_FALSE(r.aggIsolate);
  EXPECT_EQ(NCCL_CTA_POLICY_EFFICIENCY, r.CTAPolicy);
}
