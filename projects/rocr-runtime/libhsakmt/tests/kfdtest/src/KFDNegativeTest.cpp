/*
 * Copyright (C) 2024 Advanced Micro Devices, Inc. All Rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 *
 */

#include "KFDNegativeTest.hpp"
#include "Dispatch.hpp"
#include <sys/ptrace.h>
#include <sys/wait.h>
#include <errno.h>
#include <signal.h>
#include <unistd.h>
#include <initializer_list>
#include <string>
#include <vector>

void KFDNegativeTest::SetUp() {
    ROUTINE_START

    KFDBaseComponentTest::SetUp();

    ROUTINE_END
}

void KFDNegativeTest::TearDown() {
    ROUTINE_START

    KFDBaseComponentTest::TearDown();

    ROUTINE_END
}

/*
 * Reaps a forked child when it goes out of scope if the test did not do so
 * explicitly, so an early ASSERT return in the parent never leaves the child
 * running (or a zombie) and a child failure is always reported.
 */
class ChildReaper {
 public:
    /*
     * closeFds: parent-side pipe ends the reaper owns. They are closed before
     * waiting so a child blocked reading a pipe sees EOF (and exits non-zero)
     * instead of stalling until its timeout when the parent bails out early.
     */
    explicit ChildReaper(pid_t pid, std::initializer_list<int> closeFds = {})
        : m_pid(pid), m_reaped(false), m_fds(closeFds) {}
    ~ChildReaper() {
        if (!m_reaped)
            Reap();
    }

    void Reap() {
        std::string why;

        m_reaped = true;
        for (int &fd : m_fds) {
            if (fd >= 0)
                close(fd);
            fd = -1;
        }
        EXPECT_TRUE(WaitChildExit(m_pid, ChildWaitTimeoutMs(), &why)) << why;
    }

 private:
    pid_t m_pid;
    bool m_reaped;
    std::vector<int> m_fds;
};

void KFDNegativeTest::PipeResetChildBody(int readFd, int defaultGPUNode) {
    // Refresh setup for HSA device and mem buffer use in child
    KFDBaseComponentTest::TearDown();
    KFDBaseComponentTest::SetUp();

    HsaEvent *resetEvent;
    ASSERT_SUCCESS(CreateHWExceptionEvent(false, false, defaultGPUNode, &resetEvent));

    LOG() << "Child ==> Wait on parent to set reset event" << std::endl;
    char buf;
    ASSERT_TRUE(ReadPipeTimeout(readFd, &buf, ChildWaitTimeoutMs()))
        << "timed out waiting for parent";

    PM4Queue queue;
    ASSERT_SUCCESS(queue.Create(defaultGPUNode));

    PM4ReleaseMemoryPacket packet = PM4ReleaseMemoryPacket(m_FamilyId, true, 0, 0, false, false, 1);
    queue.PlaceAndSubmitPacket(packet);
    LOG() << "Child ==> Launching packet with bad header then dequeue" << std::endl;
    queue.Wait4PacketConsumption();
    queue.Destroy();

    // child expects hw exception event
    EXPECT_SUCCESS(HSAKMT_CALL(hsaKmtWaitOnEvent, g_baseTest->m_hsakmt_current_ctx, resetEvent, g_TestTimeOut));
    EXPECT_EQ(resetEvent->EventData.EventType, HSA_EVENTTYPE_HW_EXCEPTION);

    LOG() << "Child ==> Complete" << std::endl;
}

/**
 *  Basic Pipe Reset Test
 *
 *  KFD pipe reset sequence:
 *  - on HWS preemption hang KFD will scan the device and find the blocked
 *    hardware queue slot.
 *  - KFD will attempt to queue reset.
 *  - Bad packet lengths should cause queue reset to fail and the KFD will
 *    automatically fall back to pipe reset.
 *  - KFD will verify success by checking blocked hardware slot is now unnoccupied.
 *  - KFD should only signal a reset exception to processes that have had queues
 *    reset.
 */
TEST_F(KFDNegativeTest, BasicPipeReset) {
    TEST_START(TESTPROFILE_RUNALL);

    int defaultGPUNode = m_NodeInfo.HsaDefaultGPUNode();
    ASSERT_GE(defaultGPUNode, 0) << "failed to get default GPU Node";

    const HsaNodeProperties *nodeProps = m_NodeInfo.GetNodeProperties(defaultGPUNode);
    bool perQueueResetSupported = nodeProps->Capability.ui32.PerQueueResetSupported;

    if (perQueueResetSupported) {
        int pipefd[2];
        ASSERT_EQ(0, pipe(pipefd)) << "pipe() failed";

        pid_t childPid = fork();
        ASSERT_GE(childPid, 0) << "fork() failed";

        if (childPid == 0) {
            close(pipefd[1]); // so the child sees EOF if the parent dies early
            try {
                PipeResetChildBody(pipefd[0], defaultGPUNode);
            } catch (...) {
                ADD_FAILURE() << "exception in child";
            }
            ExitChildProcess();
        } else {
            // The parent keeps the read end open (the reaper closes it) so a
            // write() after the child has exited cannot raise SIGPIPE, which
            // is not ignored here and would kill the whole kfdtest binary.
            ChildReaper reaper(childPid, {pipefd[0], pipefd[1]});

            HsaEvent *resetEvent;

            ASSERT_SUCCESS(CreateHWExceptionEvent(false, false, defaultGPUNode, &resetEvent));

            char buf = 'x';
            ASSERT_EQ(1, write(pipefd[1], &buf, 1)) << "peer gone";
            LOG() << "Parent ==> Wait on child to launch bad packet" << std::endl;
            reaper.Reap();

            // parent process should not intercept reset event on child queue reset
            EXPECT_NE(HSAKMT_STATUS_SUCCESS, HSAKMT_CALL(hsaKmtWaitOnEvent, g_baseTest->m_hsakmt_current_ctx, resetEvent, 100));

            HsaMemoryBuffer destBuf(PAGE_SIZE, defaultGPUNode, false);
            destBuf.Fill(0xFF);
            HsaEvent *event;
            ASSERT_SUCCESS(CreateQueueTypeEvent(false, false, defaultGPUNode, &event));

            PM4Queue queue;
            ASSERT_SUCCESS(queue.Create(defaultGPUNode));

            LOG() << "Parent ==> Submit queue packet to verify process is healthy" << std::endl;
            queue.PlaceAndSubmitPacket(PM4WriteDataPacket(destBuf.As<unsigned int*>(), 0, 0));
            queue.Wait4PacketConsumption(event);
            EXPECT_TRUE(WaitOnValue(destBuf.As<unsigned int*>(), 0));

            HSAKMT_CALL(hsaKmtDestroyEvent, g_baseTest->m_hsakmt_current_ctx, event);
            HSAKMT_CALL(hsaKmtDestroyEvent, g_baseTest->m_hsakmt_current_ctx, resetEvent);
            EXPECT_SUCCESS(queue.Destroy());

            LOG() << "Parent ==> Complete" << std::endl;
        }
    } else {
        LOG() << "Skipping test: Family ID 0x" << m_FamilyId << " with per-queue reset support = "
              << perQueueResetSupported << std::endl;
    }

    TEST_END
}

void KFDNegativeTest::SDMAResetChildBody(int pipe1[2], int pipe2[2], int gpuNode, int totalEngines) {
    KFDBaseComponentTest::TearDown();
    KFDBaseComponentTest::SetUp();
    close(pipe1[1]); // Close write end of pipe1
    close(pipe2[0]); // Close read end of pipe2
    HsaMemoryBuffer destBuf(PAGE_SIZE, gpuNode, false);
    unsigned int *dest = destBuf.As<unsigned int*>();
    for (int i = 0; i < totalEngines; i++) {
        HsaEvent *resetEvent;
        ASSERT_SUCCESS(CreateHWExceptionEvent(false, false, gpuNode, &resetEvent));

        // wait for parent to schedule healthy queue on engine
        char buf1, buf2 ='0' + i;
        ASSERT_TRUE(ReadPipeTimeout(pipe1[0], &buf1, ChildWaitTimeoutMs()))
            << "timed out waiting for parent on engine " << i;
        ASSERT_EQ(buf1, buf2);

        // submit bad queue and destroy to trigger reset
        SDMAQueueByEngId queue(i);
        ASSERT_SUCCESS(queue.Create(gpuNode));
        queue.PlaceAndSubmitPacket(SDMAWriteDataPacket(queue.GetFamilyId(), &dest[0], 0, 6));
        Delay(50);
        LOG() << std::dec << "Reset SDMA queue on engine " << i << std::endl;
        queue.Destroy();

        // child expects hw exception event
        EXPECT_SUCCESS(HSAKMT_CALL(hsaKmtWaitOnEvent, g_baseTest->m_hsakmt_current_ctx, resetEvent, g_TestTimeOut));
        EXPECT_EQ(resetEvent->EventData.EventType, HSA_EVENTTYPE_HW_EXCEPTION);
        HSAKMT_CALL(hsaKmtDestroyEvent, g_baseTest->m_hsakmt_current_ctx, resetEvent);

        // ack reset to parent and wait for parent to check healthy queue
        ASSERT_EQ(1, write(pipe2[1], &buf2, 1)) << "peer gone";
        ASSERT_TRUE(ReadPipeTimeout(pipe1[0], &buf1, ChildWaitTimeoutMs()))
            << "timed out waiting for parent health check on engine " << i;
        ASSERT_EQ(buf1, buf2);
    }

    close(pipe1[0]);
    close(pipe2[1]);
    LOG() << "Child ==> Complete" << std::endl;
}

/**
 * Basic SDMA Reset
 *
 * To check SDMA queue reset, launch a healthy SDMA queue and a bad SDMA queue with
 * dispatches per SDMA engine.
 * Similar to compute queue reset, only processes that have bad SDMA queues should
 * be reset, leaving healthy SDMA queue unaffected.
 *
 * The test forks two processes, where for every given engine, the parent process
 * enqueues a healthy queue while the child process enqueues a bad queue that triggers
 * the reset in the following sequence:
 *
 * - Parent/child communicates test status via pipe 1 & 2
 * - Child waits on pipe 1 read for parent to enqueue a queue on SDMA engine <n> with
 *   healthy poll and write packet.
 * - Parent waits on pipe 2 read for child to enqueue a queue on SDMA engine <n> with
 *   unhealthy write packet then destroy its queue to trigger reset on HWS hang.
 * - Child waits on pipe 1 for parent to confirm healthy poll and write packet
 *   complete on SDMA engine <n>.
 * - Child should verify it recieves a reset event, while the parent should not
 *   recieve a reset event.
 * - The parent/child test re-iterates again on SDMA engine <n+1>.
 */
TEST_F(KFDNegativeTest, BasicSDMAReset) {
    TEST_START(TESTPROFILE_RUNALL);

    int gpuNode = m_NodeInfo.HsaDefaultGPUNode();
    ASSERT_GE(gpuNode, 0) << "failed to get default GPU Node";

    const HsaNodeProperties *nodeProps = m_NodeInfo.GetNodeProperties(gpuNode);
    int totalEngines = nodeProps->NumSdmaEngines + nodeProps->NumSdmaXgmiEngines;
    bool perSDMAQueueResetSupported = nodeProps->Capability2.ui32.PerSDMAQueueResetSupported;

    if (perSDMAQueueResetSupported) {
        int pipe1[2];
        int pipe2[2];
        ASSERT_EQ(0, pipe(pipe1)) << "pipe() failed";
        ASSERT_EQ(0, pipe(pipe2)) << "pipe() failed";

        LOG() << std::dec << "Running SDMA queue reset on " << totalEngines
              <<" SDMA engines" << std::endl;

        pid_t childPid = fork();
        ASSERT_GE(childPid, 0) << "fork() failed";

        if (childPid == 0) {
            try {
                SDMAResetChildBody(pipe1, pipe2, gpuNode, totalEngines);
            } catch (...) {
                ADD_FAILURE() << "exception in child";
            }
            ExitChildProcess();
        } else {
            // The parent keeps pipe1's read end open (the reaper closes it) so
            // a write() after the child has exited cannot raise SIGPIPE. It
            // must not hold pipe2's write end, so it sees EOF if the child dies.
            ChildReaper reaper(childPid, {pipe1[0], pipe1[1], pipe2[0]});
            close(pipe2[1]); // Close write end of pipe2

            // parent process should not intercept reset event on child queue reset
            HsaMemoryBuffer pollBuf(PAGE_SIZE, gpuNode, false);
            HsaMemoryBuffer destBuf(PAGE_SIZE, gpuNode, false);
            unsigned int *poll = pollBuf.As<unsigned int*>();
            unsigned int *dest = destBuf.As<unsigned int*>();
            uint32_t targetDestValue = 0x12345678;

            for (int i = 0; i < totalEngines; i++) {
               poll[0] = 0;
               dest[0] = 0;
               HsaEvent *event;
               HsaEvent *resetEvent;
               ASSERT_SUCCESS(CreateHWExceptionEvent(false, false, gpuNode, &resetEvent));
               ASSERT_SUCCESS(CreateQueueTypeEvent(false, false, gpuNode, &event));

               SDMAQueueByEngId queue(i);
               ASSERT_SUCCESS(queue.Create(gpuNode));

               // submit write on poll to maintain non-zero read/write pointer
               // in engine during reset
               queue.PlaceAndSubmitPacket(SDMAPollRegMemPacket(&poll[0], 1));
               queue.PlaceAndSubmitPacket(SDMAWriteDataPacket(queue.GetFamilyId(), &dest[0], targetDestValue));

               // wait for for child to trigger reset on engine
               char buf1 = '0' + i, buf2;
               ASSERT_EQ(1, write(pipe1[1], &buf1, 1)) << "peer gone";
               ASSERT_TRUE(ReadPipeTimeout(pipe2[0], &buf2, ChildWaitTimeoutMs()))
                   << "timed out waiting for child reset ack on engine " << i;
               ASSERT_EQ(buf1, buf2);

               // expect no reset event, then update poll to trigger write completion check
               EXPECT_NE(HSAKMT_STATUS_SUCCESS, HSAKMT_CALL(hsaKmtWaitOnEvent, g_baseTest->m_hsakmt_current_ctx, resetEvent, 100));
               poll[0] = 1;
               queue.Wait4PacketConsumption();
               EXPECT_TRUE(WaitOnValue(&dest[0], targetDestValue));
               HSAKMT_CALL(hsaKmtDestroyEvent, g_baseTest->m_hsakmt_current_ctx, event);
               HSAKMT_CALL(hsaKmtDestroyEvent, g_baseTest->m_hsakmt_current_ctx, resetEvent);
               EXPECT_SUCCESS(queue.Destroy());
               ASSERT_EQ(1, write(pipe1[1], &buf1, 1)) << "peer gone";
            }

            reaper.Reap();
            LOG() << "Parent ==> Complete" << std::endl;
        }
    } else {
        LOG() << "Skipping test: Family ID 0x" << m_FamilyId
              << " with per-sdma queue reset support = "
              << perSDMAQueueResetSupported << std::endl;
    }

    TEST_END
}

/**
 * Child Exit Status Is Checked
 *
 * Exercises WaitChildExit(), which the reset tests
 * use to turn a child failure into a parent test failure. No GPU work is
 * done: the children only call _exit()/raise()/pause().
 *
 * - child exits 0: success.
 * - child exits 1: failure reporting "status 1".
 * - child killed by a signal: failure reporting the signal.
 * - child that never exits: killed and reaped once the timeout expires.
 */
TEST_F(KFDNegativeTest, ChildExitStatusIsChecked) {
    TEST_START(TESTPROFILE_RUNALL);

    std::string why;
    pid_t pid;

    pid = fork();
    ASSERT_GE(pid, 0) << "fork() failed";
    if (pid == 0)
        _exit(0);
    EXPECT_TRUE(WaitChildExit(pid, 10000, &why)) << why;

    pid = fork();
    ASSERT_GE(pid, 0) << "fork() failed";
    if (pid == 0)
        _exit(1);
    EXPECT_FALSE(WaitChildExit(pid, 10000, &why));
    EXPECT_NE(std::string::npos, why.find("status 1")) << why;

    pid = fork();
    ASSERT_GE(pid, 0) << "fork() failed";
    if (pid == 0) {
        raise(SIGKILL);
        _exit(0);
    }
    EXPECT_FALSE(WaitChildExit(pid, 10000, &why));
    EXPECT_NE(std::string::npos, why.find("signal")) << why;

    pid = fork();
    ASSERT_GE(pid, 0) << "fork() failed";
    if (pid == 0) {
        for (;;)
            pause();
    }
    const HSAuint64 start = GetSystemTickCountInMicroSec();
    EXPECT_FALSE(WaitChildExit(pid, 1000, &why));
    const HSAuint64 elapsedMs = (GetSystemTickCountInMicroSec() - start) / 1000;
    EXPECT_LT(elapsedMs, 3000u) << why;
    int rc = kill(pid, 0);
    int err = errno;
    EXPECT_EQ(-1, rc);
    EXPECT_EQ(ESRCH, err) << "child was not reaped";

    TEST_END
}
