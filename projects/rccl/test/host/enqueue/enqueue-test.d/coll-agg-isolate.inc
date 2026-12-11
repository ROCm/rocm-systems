/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// The aggIsolate and CTAPolicy that a collective task carries once taskAppend has resolved its CTAPolicy and
// collTaskAppend has queued it.
//
// scheduleCollTasksToPlan does not merge a task whose aggIsolate is set, so that flag decides whether
// grouped collectives share a kernel. These tests read it off the queued task. They do not run a group,
// the scheduler, or a profiler.
//
// A plain call, and a Config call whose CTAPolicy is unset (a NULL config, an untouched
// NCCL_COLLCONFIG_INITIALIZER, or only userProfilerTag), aggregate under whatever CTAPolicy the
// communicator has. Only a per-call value that resolves to something other than the comm policy isolates,
// as do minCTAs, maxCTAs, nvlsCTAs, and an algorithm selection.
//
// As in NCCL, taskAppend resolves info->collConfig.CTAPolicy in place (env, then per-call, then comm)
// before collTaskAppend runs, and collTaskAppend compares the resolved value with the comm policy. A plain
// call reaches taskAppend with the same "no config" ncclInfo that a NULL config produces, which is what
// ncclInfo's default collConfig provides. These tests run that sequence: resolve, then collTaskAppend.
//
// Tests marked "control" pass without that resolution. They show that a real isolation request still isolates.

namespace {

// The task collTaskAppend queued, reduced to what these tests read.
struct AggResult {
  bool aggIsolate;
  int CTAPolicy;
};

// What ncclParseCollConfig hands collTaskAppend. This binary fakes that function, so this helper reproduces
// its result: a NULL config becomes the initializer with size 0 (no user config); a user config keeps its fields.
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

// Resolve the effective per-call CTAPolicy in place (info->collConfig is our private copy). An unset or
// invalid value, or an NCCL_CTA_POLICY env override (already folded into comm->config.CTAPolicy at init),
// inherits the comm policy; otherwise the per-call value wins, with ZERO taking precedence over EFFICIENCY.
// collTaskAppend and collConfigIsProfilerTagOnly read the resolved value back, so they must run after this.
void ResolveCollCTAPolicy(struct ncclComm* comm, struct ncclInfo* info) {
  bool envOverridden = ncclGetEnvCtaPolicy() != NCCL_CONFIG_UNDEF_INT;
  info->collConfig.CTAPolicy =
    ncclCollConfigResolveCTAPolicy(info->collConfig.CTAPolicy, comm->config.CTAPolicy, envOverridden);
}

// Append one AllReduce on a communicator whose CTAPolicy is commPolicy, and return what collTaskAppend queued.
// A plain call keeps the default info.collConfig. A Config call overwrites it with the result of
// ParsedCollConfig. A null config argument here is the plain call, which is not the same as a NULL config
// handed to the Config API, although both must end up with the same config.
AggResult AppendAllReduce(int commPolicy, const ncclCollConfig_t* config /* nullptr: plain call */) {
  CollTaskComm cc;
  cc.get()->config.CTAPolicy = commPolicy;
  // Built here rather than by reusing MakeCollInfo: each test file keeps its own helpers.
  ncclInfo info{};
  info.comm = cc.get();
  info.coll = ncclFuncAllReduce;
  info.op = ncclSum;
  info.datatype = ncclFloat32;
  info.count = static_cast<size_t>(cc.get()->nRanks);
  info.chunkSteps = 1;
  info.sliceSteps = 1;
  if (config != nullptr) info.collConfig = *config;
  ResolveCollCTAPolicy(cc.get(), &info);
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

// ---- Plain API -------------------------------------------------------------

TEST_F(EnqueueMicrotest, CollAggIsolate_DefaultInfo_CarriesNoConfigAndNoUnsetOption) {
  // A plain API call builds an ncclInfo without ncclParseCollConfig. Its config must read as a NULL config:
  // no user config, and every option unset rather than zero (a zero CTAPolicy would read as an explicit DEFAULT).
  ncclInfo info{};
  ncclCollConfig_t parsedNull = ParsedCollConfig(nullptr);
  EXPECT_EQ(0u, info.collConfig.size);
  EXPECT_EQ(parsedNull.CTAPolicy, info.collConfig.CTAPolicy);
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, info.collConfig.CTAPolicy);
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, info.collConfig.minCTAs);
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, info.collConfig.maxCTAs);
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, info.collConfig.nvlsCTAs);
  EXPECT_EQ(NCCL_CONFIG_UNDEF_INT, info.collConfig.cgaClusterSize);
}

TEST_F(EnqueueMicrotest, ResolveCollCTAPolicy_UnsetValueInheritsTheCommPolicy) {
  for (int commPolicy : kCommPolicies) {
    SCOPED_TRACE(::testing::Message() << "comm CTAPolicy=" << commPolicy);
    CollTaskComm cc;
    cc.get()->config.CTAPolicy = commPolicy;
    ncclInfo info{};
    ResolveCollCTAPolicy(cc.get(), &info);
    EXPECT_EQ(commPolicy, info.collConfig.CTAPolicy);
  }
}

TEST_F(EnqueueMicrotest, ResolveCollCTAPolicy_PerCallValueWinsAndZeroBeatsEfficiency) {
  CollTaskComm cc;
  cc.get()->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
  ncclInfo info{};
  info.collConfig.CTAPolicy = NCCL_CTA_POLICY_EFFICIENCY;
  ResolveCollCTAPolicy(cc.get(), &info);
  EXPECT_EQ(NCCL_CTA_POLICY_EFFICIENCY, info.collConfig.CTAPolicy);

  info.collConfig.CTAPolicy = NCCL_CTA_POLICY_ZERO | NCCL_CTA_POLICY_EFFICIENCY;
  ResolveCollCTAPolicy(cc.get(), &info);
  EXPECT_EQ(NCCL_CTA_POLICY_ZERO, info.collConfig.CTAPolicy);
}

TEST_F(EnqueueMicrotest, CollAggIsolate_PlainCallOnDefaultCommPolicy_Aggregates) {
  // Control: the case that never needed the resolution.
  AggResult r = AppendAllReduce(NCCL_CTA_POLICY_DEFAULT, nullptr);
  EXPECT_FALSE(r.aggIsolate);
}

TEST_F(EnqueueMicrotest, CollAggIsolate_PlainCallOnNonDefaultCommPolicy_AggregatesAndKeepsThePolicy) {
  // A comm policy set through NCCL_CTA_POLICY is stored on the communicator at init. A plain call has no
  // config, so it inherits that policy instead of reading as an explicit DEFAULT.
  for (int commPolicy : kCommPolicies) {
    SCOPED_TRACE(::testing::Message() << "comm CTAPolicy=" << commPolicy);
    AggResult r = AppendAllReduce(commPolicy, nullptr);
    EXPECT_FALSE(r.aggIsolate);
    EXPECT_EQ(commPolicy, r.CTAPolicy);
  }
}

// ---- Config API with CTAPolicy unset --------------------------------------

TEST_F(EnqueueMicrotest, CollAggIsolate_ConfigNull_AggregatesLikePlain) {
  // A NULL config aggregates the same way as the plain API.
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
  // userProfilerTag does not change scheduling.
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
  // An unset CTAPolicy inherits the comm policy, so the task carries that policy rather than the raw unset value.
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
  // Control: an explicit DEFAULT that matches the comm policy aggregates.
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
