/*************************************************************************
 * Copyright (c) 2022-2024 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>
#include <unistd.h>
#include "CollectiveArgs.hpp"
#include "rccl/rccl.h"

#define MAX_RANKS 32
#define MAX_LOOP_COUNTER 400000000000
namespace RcclUnitTesting
{
  class TestBedChild
  {
  public:
    // These are commands that can be given to the child process
    enum
    {
      CHILD_GET_UNIQUE_ID    = 0,  // GetUniqueId()
      CHILD_INIT_COMMS       = 1,  // InitComms()
      CHILD_SET_COLL_ARGS    = 2,  // SetCollectiveArgs()
      CHILD_ALLOCATE_MEM     = 3,  // AllocateMem()
      CHILD_PREPARE_DATA     = 4,  // PrepareData()
      CHILD_EXECUTE_COLL     = 5,  // ExecuteCollectives()
      CHILD_VALIDATE_RESULTS = 6,  // ValidateResults()
      CHILD_LAUNCH_GRAPHS    = 7,  // LaunchGraphs()
      CHILD_DEALLOCATE_MEM   = 8,  // DeallocateMem()
      CHILD_DESTROY_COMMS    = 9,  // DestroyComms()
      CHILD_DESTROY_GRAPHS   = 10, // DestroyGraphs()
      CHILD_STOP             = 11, // Stop()
      CHILD_REGISTER_MEM     = 12, // RegisterMem()
      CHILD_QUERY_SYMMETRIC  = 13, // QuerySymmetricSupport()
      CHILD_DEREGISTER_MEM   = 14, // DeregisterMem()
      CHILD_WARMUP           = 15, // Warmup()
      NUM_CHILD_COMMANDS     = 16
    };

    static constexpr char const* ChildCommandNames[NUM_CHILD_COMMANDS] =
    {
      "GET_UNIQUE_ID",
      "INIT_COMMS",
      "SET_COLL_ARGS",
      "ALLOCATE_MEM",
      "PREPARE_DATA",
      "EXECUTE_COLL",
      "VALIDATE_RESULTS",
      "LAUNCH_GRAPHS",
      "DEALLOCATE_MEM",
      "DESTROY_COMMS",
      "DESTROY_GRAPHS",
      "STOP",
      "REGISTER_MEM",
      "QUERY_SYMMETRIC",
      "DEREGISTER_MEM",
      "WARMUP"
    };

    static char const* CommandName(int const command)
    {
      return (command >= 0 && command < NUM_CHILD_COMMANDS) ? ChildCommandNames[command] : "INVALID";
    }

    // Header of every reply, followed by the command's return value (if any). A
    // reply the parent missed would shift every later status onto the wrong
    // command; command and seq let the parent detect that instead.
    struct Reply
    {
      int      command;  // command being answered
      uint32_t seq;      // replies this child has sent, including this one
      int      status;   // ErrCode
    };

    // The rank, group and collective (-1 = all) a per-rank command applies to.
    // TestBed::SendToRanks sends it right after the command id.
    struct RankTarget
    {
      int globalRank;
      int groupId;
      int collId;
    };

    // argv layout of an exec'd child worker (TestBed::InitChild builds it, main() parses it)
    enum
    {
      CHILD_ARG_FLAG            = 1, // "--child"
      CHILD_ARG_ID              = 2,
      CHILD_ARG_READ_FD         = 3,
      CHILD_ARG_WRITE_FD        = 4,
      CHILD_ARG_VERBOSE         = 5,
      CHILD_ARG_PRINT_VALUES    = 6,
      CHILD_ARG_RANK_THREADING  = 7,
      CHILD_ARG_MEM_ALLOC_TYPE  = 8,
      NUM_CHILD_ARGS            = 9  // argc, including argv[0]
    };
    static constexpr char const* kChildFlag = "--child";

    // Constructor
    TestBedChild(int const childId, bool const verbose, int const printValues, bool const useRankThreading);
    TestBedChild(TestBedChild const&) = delete;
    TestBedChild& operator=(TestBedChild const&) = delete;

    // Parent side: kills and reaps a process teardown did not reap (pid > 0),
    // then closes the pipes. Whoever reaps pid must set it to -1 first.
    ~TestBedChild();

    // Worker side: runs commands from the parent over readFd / writeFd until CHILD_STOP.
    // Returns the child's exit code, for main to return.
    int StartExecutionLoop(int readFd, int writeFd, MemAllocType memAllocType);

  private:
    // TestBed drives the parent's end of the pipes; TestBedPeer gives white-box tests access.
    friend class TestBed;
    friend class TestBedPeer;

    // These variables remain constant for life of TestBedChild
    int   childId;
    pid_t pid;
    bool  verbose;
    int   printValues;
    bool  useRankThreading;

    // Pipes used to communicate between parent process
    int parentWriteFd;
    int parentReadFd;
    int childWriteFd;
    int childReadFd;
    uint32_t replySeq = 0;  // Replies sent (in the child) / read (in the parent) so far

    // These varibles may change based on commands issued by parent
    int totalRanks = 0;                                               // Total ranks
    int rankOffset = 0;                                               // Global rank offset for this child
    int numGroupCalls = 0;                                            // Toatal # of group calls to be executed
    bool useBlocking = true;                                          // RCCL communication with blocking or non-blocking option
    std::vector<int> numCollectivesInGroup;                           // # of collectives to run per group call
    std::vector<int> numStreamsPerGroup;                              // # of different streams allowed per group call
    std::vector<ncclComm_t> comms;                                    // RCCL communicators for each rank
    std::vector<int> deviceIds;                                       // Device IDs for each rank
    std::vector<std::vector<std::vector<hipStream_t>>> streams;       // Streams for executing collectives per group call
    std::vector<std::vector<std::vector<CollectiveArgs>>> collArgs;   // Info for each collective for each rank per group call
    std::vector<std::vector<std::vector<hipGraph_t>>> graphs;         // Graphs for executing collectives per group call
    std::vector<std::vector<std::vector<hipGraphExec_t>>> graphExecs; // GraphExecs for executing collectives per group call
    std::vector<std::vector<std::vector<bool>>> graphEnabled;
    MemAllocType memAllocType = MEM_ALLOC_HIP;                        // Current memory allocation mode
    bool commsFailed = false;                                         // A command failed since comms were created: abort, not finalize

    // Prepare parent/child communication pipes - to be executed by parent process.
    // Every end is close-on-exec, so no other worker's exec can inherit it.
    int InitPipes();

    // Closes every open pipe descriptor and marks it -1 - to be executed by parent process
    void ClosePipes();

    // Number of elements UT_PRINT_VALUES prints from a buffer of numElements (-1 prints all)
    size_t NumElementsToPrint(size_t numElements) const
    {
      return printValues < 0 ? numElements : std::min(numElements, static_cast<size_t>(printValues));
    }

    // Calls ncclGetUniqueId and returns it to parent
    ErrCode GetUniqueId(std::vector<char>& retValBuf);

    // Initialize RCCL communicators
    ErrCode InitComms();

    // Set CollectiveArgs
    ErrCode SetCollectiveArgs();

    // Allocate memory (input (GPU) / output (GPU) / expected (CPU))
    ErrCode AllocateMem();

    // Prepare input and expected data
    ErrCode PrepareData();

    // Execute a group of collectives
    ErrCode ExecuteCollectives();

    // Validate that output matches expected
    ErrCode ValidateResults();

    // Launch instantiated graphs
    ErrCode LaunchGraphs();

    // Release allocated memory
    ErrCode DeallocateMem();

    // Reads the parent's abort request, then calls DestroyComms()
    ErrCode DestroyCommsCommand();

    // Destroys RCCL communicators. Aborts them instead of finalizing when
    // commsFailed is set, so a broken peer cannot block the teardown barrier.
    ErrCode DestroyComms();

    // Destroys graphs
    ErrCode DestroyGraphs();

    ErrCode RegisterMem();

    // Deregister all selected ranks before their backing allocations are freed
    ErrCode DeregisterMem();

    // Returns (as int) whether every local comm reports symmetric kernel support
    ErrCode QuerySymmetricSupport(std::vector<char>& retValBuf);

    // Pool workers only (childId == pinned device): creates and destroys a 1-rank
    // comm so RCCL's device code is loaded before the worker's first real config.
    ErrCode Warmup();

    // Writes the reply header for command; false if the parent pipe is gone.
    bool SendReply(int command, ErrCode status);

    // Per-collective registration bodies for RegisterMem(): symmetric windows
    // (ncclCommWindowRegister) and user buffer registration (ncclCommRegister).
    ErrCode RegisterMemSymmetric(int localRank, CollectiveArgs& collArg);
    ErrCode RegisterMemLegacy(int localRank, CollectiveArgs& collArg);

    // Deregisters one local rank inside the caller's NCCL group.
    ErrCode DeregisterMemInternal(int groupId, int collId, int localRank);

    ErrCode DeallocateMemInternal(int groupId, int collId, int localRank);

    // Closes an NCCL group opened by the caller and returns bodyStatus unless
    // ncclGroupEnd itself fails. The group must be closed on every exit path,
    // otherwise a pooled worker carries the open group into the next config.
    // With non-blocking comms, ncclInProgress is waited out on every comm.
    ErrCode EndGroup(ErrCode bodyStatus, char const* msg);

    // Aborts and nulls every live comm of this child. Later teardown skips them.
    void AbortComms();

    // Rejects a pipe-supplied groupId that does not index the current config.
    bool IsValidGroupId(int groupId, char const* handler) const;

    // Maps a pipe-supplied globalRank onto this child's localRank. Rejects a groupId
    // or collId (-1 = all) that does not index the current config, or a rank this
    // child does not own.
    bool ResolveTarget(int globalRank, int groupId, int collId, char const* handler, int& localRank) const;

    // A handler reads its own arguments too before calling ResolveTarget, so a
    // rejected command leaves nothing in the pipe to be decoded as the next one.
    bool ResolveTarget(RankTarget const& target, char const* handler, int& localRank) const
    {
      return ResolveTarget(target.globalRank, target.groupId, target.collId, handler, localRank);
    }

    // Reads (groupId, collId, globalRanks) for a command over several local ranks,
    // and resolves every rank, after reading all of it.
    bool ReadRankListCommand(char const* handler, int& groupId, int& collId, std::vector<int>& localRanks);

    // Destroys any live graph / graph-exec handles for groupId after syncing
    // the owning devices.
    ErrCode ReleaseGraphHandles(int groupId);
  };
}
