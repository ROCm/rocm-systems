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

// The jobs of the cache (RdcCacheManagerImpl) as rdc.h documents them for
// rdc_job_get_stats(): a job is there once its start has worked, and a call that
// fails leaves p_job_info as it was. Built into rdc_cache_bounds_tests, which
// compiles RdcCacheManagerImpl.cc.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>

#include "rdc/rdc.h"
#include "rdc_lib/impl/RdcCacheManagerImpl.h"

namespace {

using amd::rdc::RdcCacheManagerImpl;

// Starts job `id` in the cache on GPUs 0 to gpus - 1, with one field.
rdc_status_t start(RdcCacheManagerImpl* cache, const char id[64], uint32_t gpus) {
  rdc_group_info_t group{};
  group.count = gpus;
  for (uint32_t i = 0; i < gpus; i++) {
    group.entity_ids[i] = i;
  }
  rdc_field_group_info_t fields{};
  fields.count = 1;
  fields.field_ids[0] = RDC_FI_GPU_TEMP;
  return cache->rdc_job_start_stats(id, group, fields, {});
}

TEST(JobCacheTest, AJobIsThereOnceItsStartHasWorked) {
  RdcCacheManagerImpl cache;
  const char id[64] = "job";
  ASSERT_EQ(start(&cache, id, 1), RDC_ST_OK);
  rdc_job_info_t info{};
  // Another thread or client asks while the start still sets up the job's watches and
  // events. That start can still fail and remove the job, which then never started.
  EXPECT_EQ(cache.rdc_job_get_stats(id, {}, &info), RDC_ST_NOT_FOUND);
  cache.rdc_job_start_done(id);
  ASSERT_EQ(cache.rdc_job_get_stats(id, {}, &info), RDC_ST_OK);
  EXPECT_EQ(info.num_gpus, 1u);
}

TEST(JobCacheTest, AFailedCallLeavesTheJobInfoAsItWas) {
  RdcCacheManagerImpl cache;
  const char too_big[64] = "too_big";
  ASSERT_EQ(start(&cache, too_big, RDC_MAX_NUM_GPUS_PER_JOB + 1), RDC_ST_OK);
  cache.rdc_job_start_done(too_big);

  rdc_job_info_t info;
  rdc_job_info_t before;
  memset(&info, 0xA5, sizeof(info));
  memcpy(&before, &info, sizeof(info));
  const char missing[64] = "no_such_job";
  EXPECT_EQ(cache.rdc_job_get_stats(missing, {}, &info), RDC_ST_NOT_FOUND);
  EXPECT_EQ(memcmp(&info, &before, sizeof(info)), 0) << "a job that does not exist";
  EXPECT_EQ(cache.rdc_job_get_stats(too_big, {}, &info), RDC_ST_MAX_LIMIT);
  EXPECT_EQ(memcmp(&info, &before, sizeof(info)), 0) << "a job with too many GPUs";
}

}  // namespace
