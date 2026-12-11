/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// collTaskAppend: the aggIsolate and CTAPolicy it queues for a plain call and for each Config-API call.
// Calls go through taskAppend, which resolves info->collConfig.CTAPolicy (env, then per-call, then comm)
// before collTaskAppend compares it with the comm policy.

namespace {

// What taskAppend queued, reduced to what these tests read. aggIsolate and CTAPolicy come from the one task on
// the collective sorter. A Broadcast that took the batched-broadcast path queues no such task: it counts in
// nTasksBcast instead.
struct AggResult {
  bool aggIsolate;
  int CTAPolicy;
  int nTasksColl;
  int nTasksBcast;
};

// What ncclParseCollConfig hands taskAppend. This binary fakes that function, so this helper reproduces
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

// Append one collective through taskAppend on a communicator whose CTAPolicy is commPolicy, and return what it
// queued. A plain call keeps the default info.collConfig. A Config call overwrites it with the result of
// ParsedCollConfig. A null config argument here is the plain call, which is not the same as a NULL config
// handed to the Config API, although both must end up with the same config.
AggResult AppendColl(ncclFunc_t func, int commPolicy, const ncclCollConfig_t* config /* nullptr: plain call */) {
  CollTaskComm cc;
  cc.get()->config.CTAPolicy = commPolicy;
  // The batched-broadcast path queues on the root's peer entry.
  std::vector<ncclKernelPlanner::Peer> peers(static_cast<size_t>(cc.get()->nRanks));
  cc.get()->planner.peers = peers.data();
  // Built here rather than by reusing MakeCollInfo: each test file keeps its own helpers.
  ncclInfo info{};
  info.comm = cc.get();
  info.coll = func;
  info.op = ncclSum;
  info.datatype = ncclFloat32;
  info.count = static_cast<size_t>(cc.get()->nRanks);
  info.root = 0;
  info.chunkSteps = 1;
  info.sliceSteps = 1;
  if (config != nullptr) info.collConfig = *config;
  EXPECT_EQ(ncclSuccess, taskAppend(cc.get(), &info));
  AggResult r{false, NCCL_CONFIG_UNDEF_INT, cc.get()->planner.nTasksColl, cc.get()->planner.nTasksBcast};
  if (r.nTasksColl == 1) {
    const ncclTaskColl* t = ncclTaskCollSorterDequeueAll(&cc.get()->planner.collSorter);
    r.aggIsolate = t->aggIsolate;
    r.CTAPolicy = t->CTAPolicy;
  }
  return r;
}

// AppendColl for an AllReduce, which always queues exactly one task on the sorter.
AggResult AppendAllReduce(int commPolicy, const ncclCollConfig_t* config /* nullptr: plain call */) {
  AggResult r = AppendColl(ncclFuncAllReduce, commPolicy, config);
  EXPECT_EQ(1, r.nTasksColl);
  EXPECT_EQ(0, r.nTasksBcast);
  return r;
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

TEST_F(EnqueueMicrotest, CollAggIsolate_ConfigCTAPolicyZeroAndEfficiency_ZeroWinsAndIsolates) {
  // Control: ZERO takes precedence over EFFICIENCY when a per-call value sets both, and that is not the comm policy.
  ncclCollConfig_t init = NCCL_COLLCONFIG_INITIALIZER;
  init.CTAPolicy = NCCL_CTA_POLICY_ZERO | NCCL_CTA_POLICY_EFFICIENCY;
  ncclCollConfig_t cfg = ParsedCollConfig(&init);
  AggResult r = AppendAllReduce(NCCL_CTA_POLICY_DEFAULT, &cfg);
  EXPECT_TRUE(r.aggIsolate);
  EXPECT_EQ(NCCL_CTA_POLICY_ZERO, r.CTAPolicy);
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

// ---- Batched Broadcast ------------------------------------------------------

// With NCCL_ALLGATHERV_ENABLE=1 a Broadcast that sets only userProfilerTag stays on the batched-broadcast path.
// A Broadcast with any other per-call CTAPolicy takes the regular path, as does one with a resource cap.

TEST_F(EnqueueMicrotest, CollAggIsolate_BroadcastPlainCallWithBatchingOn_TakesTheBatchedPath) {
  // Control: a call with no config never needed the resolution.
  SetParam("ALLGATHERV_ENABLE", 1);
  for (int commPolicy : kCommPolicies) {
    SCOPED_TRACE(::testing::Message() << "comm CTAPolicy=" << commPolicy);
    AggResult r = AppendColl(ncclFuncBroadcast, commPolicy, nullptr);
    EXPECT_EQ(1, r.nTasksBcast);
    EXPECT_EQ(0, r.nTasksColl);
  }
}

TEST_F(EnqueueMicrotest, CollAggIsolate_BroadcastConfigWithCTAPolicyUnset_TakesTheBatchedPath) {
  // A NULL config, an untouched initializer, and a profiler tag alone all leave CTAPolicy unset, which resolves
  // to the comm policy. They must not fall off the batched path.
  SetParam("ALLGATHERV_ENABLE", 1);
  ncclCollConfig_t untouched = NCCL_COLLCONFIG_INITIALIZER;
  ncclCollConfig_t tagged = NCCL_COLLCONFIG_INITIALIZER;
  tagged.userProfilerTag = 0x1234;
  for (int commPolicy : kCommPolicies) {
    SCOPED_TRACE(::testing::Message() << "comm CTAPolicy=" << commPolicy);
    for (const ncclCollConfig_t* user : {static_cast<const ncclCollConfig_t*>(nullptr), &untouched, &tagged}) {
      ncclCollConfig_t cfg = ParsedCollConfig(user);
      AggResult r = AppendColl(ncclFuncBroadcast, commPolicy, &cfg);
      EXPECT_EQ(1, r.nTasksBcast);
      EXPECT_EQ(0, r.nTasksColl);
    }
  }
}

TEST_F(EnqueueMicrotest, CollAggIsolate_BroadcastConfigWithCTAPolicyDifferingFromComm_TakesTheRegularPath) {
  // Control: a per-call policy that differs from the comm's is a real request, so the Broadcast leaves the batch.
  SetParam("ALLGATHERV_ENABLE", 1);
  ncclCollConfig_t init = NCCL_COLLCONFIG_INITIALIZER;
  init.CTAPolicy = NCCL_CTA_POLICY_EFFICIENCY;
  ncclCollConfig_t cfg = ParsedCollConfig(&init);
  AggResult r = AppendColl(ncclFuncBroadcast, NCCL_CTA_POLICY_DEFAULT, &cfg);
  EXPECT_EQ(0, r.nTasksBcast);
  ASSERT_EQ(1, r.nTasksColl);
  EXPECT_TRUE(r.aggIsolate);
  EXPECT_EQ(NCCL_CTA_POLICY_EFFICIENCY, r.CTAPolicy);
}

TEST_F(EnqueueMicrotest, CollAggIsolate_BroadcastConfigWithCTAPolicyMatchingComm_TakesTheBatchedPath) {
  // Control: an explicit CTAPolicy equal to the comm policy is not an override.
  SetParam("ALLGATHERV_ENABLE", 1);
  ncclCollConfig_t init = NCCL_COLLCONFIG_INITIALIZER;
  init.CTAPolicy = NCCL_CTA_POLICY_EFFICIENCY;
  ncclCollConfig_t cfg = ParsedCollConfig(&init);
  AggResult r = AppendColl(ncclFuncBroadcast, NCCL_CTA_POLICY_EFFICIENCY, &cfg);
  EXPECT_EQ(1, r.nTasksBcast);
  EXPECT_EQ(0, r.nTasksColl);
}

TEST_F(EnqueueMicrotest, CollAggIsolate_BroadcastConfigWithResourceCap_TakesTheRegularPath) {
  // Control: minCTAs isolates, so the Broadcast leaves the batch whatever the comm policy is.
  SetParam("ALLGATHERV_ENABLE", 1);
  for (int commPolicy : kCommPolicies) {
    SCOPED_TRACE(::testing::Message() << "comm CTAPolicy=" << commPolicy);
    ncclCollConfig_t init = NCCL_COLLCONFIG_INITIALIZER;
    init.minCTAs = 2;
    ncclCollConfig_t cfg = ParsedCollConfig(&init);
    AggResult r = AppendColl(ncclFuncBroadcast, commPolicy, &cfg);
    EXPECT_EQ(0, r.nTasksBcast);
    ASSERT_EQ(1, r.nTasksColl);
    EXPECT_TRUE(r.aggIsolate);
  }
}

TEST_F(EnqueueMicrotest, CollAggIsolate_BroadcastConfigWithCTAPolicyUnsetAndBatchingOff_TakesTheRegularPath) {
  // Control: without NCCL_ALLGATHERV_ENABLE every Broadcast takes the regular path, and an unset CTAPolicy still
  // aggregates.
  for (int commPolicy : kCommPolicies) {
    SCOPED_TRACE(::testing::Message() << "comm CTAPolicy=" << commPolicy);
    ncclCollConfig_t init = NCCL_COLLCONFIG_INITIALIZER;
    init.userProfilerTag = 0x1234;
    ncclCollConfig_t cfg = ParsedCollConfig(&init);
    AggResult r = AppendColl(ncclFuncBroadcast, commPolicy, &cfg);
    EXPECT_EQ(0, r.nTasksBcast);
    ASSERT_EQ(1, r.nTasksColl);
    EXPECT_FALSE(r.aggIsolate);
    EXPECT_EQ(commPolicy, r.CTAPolicy);
  }
}
