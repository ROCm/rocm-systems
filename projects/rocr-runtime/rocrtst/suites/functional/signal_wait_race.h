/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_SIGNAL_WAIT_RACE_H_
#define ROCRTST_SUITES_FUNCTIONAL_SIGNAL_WAIT_RACE_H_

#include <stdint.h>

#include "common/base_rocr.h"
#include "hsa/hsa.h"
#include "suites/test_common/test_base.h"

// @Brief: Stress test for the wake-up of several host threads that are all
// blocked on the same signal. The runtime and the thunk share one kernel event
// per signal, so the thread that stores the release value has to wake every
// registered waiter exactly once. A waiter that is still registering when the
// store lands is the narrow window this test aims at.
class SignalWaitRaceTest : public TestBase {
 public:
    SignalWaitRaceTest(void);

    // @Brief: Destructor for the SignalWaitRaceTest class
    virtual ~SignalWaitRaceTest();

    // @Brief: Setup the environment for measurement
    virtual void SetUp(void);

    // @Brief: Core measurement execution
    virtual void Run(void);

    // @Brief: Clean up and retrieve the resource
    virtual void Close(void);

    // @Brief: Display results
    virtual void DisplayResults(void) const;

    // @Brief: Display information about what this test does
    virtual void DisplayTestInfo(void);

    // @Brief: Repeatedly block many threads on one signal and release them all
    // with a single store, checking that every thread observes the release
    // within a bounded amount of time.
    void TestConcurrentWaitRace(void);

 private:
    // @Brief: Number of threads that block on the signal in each round.
    uint32_t waiter_count_;

    // @Brief: Number of create / block / release / destroy rounds.
    uint32_t round_count_;

    // @Brief: Timestamp ticks that bound a single blocked wait call.
    uint64_t wait_slice_ticks_;

    // @Brief: Rounds that completed with every waiter woken.
    uint32_t rounds_passed_;

    // @Brief: Waiters that never observed the release value.
    uint32_t missed_wakeups_;
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_SIGNAL_WAIT_RACE_H_
