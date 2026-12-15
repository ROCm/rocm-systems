/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *****************************************************************************/

#include <rocshmem/rocshmem.hpp>
#include <algorithm>
#include <string>
#include <vector>

#include "tester.hpp"
#include "tester_arguments.hpp"
#include "slr.hpp"

#if defined(HAVE_PMIX)
#include <pmix.h>

static pmix_proc_t pmix_myproc;
static pmix_proc_t pmix_proc;

static void init_pmix(int *rank, int *nranks)
{
    pmix_status_t rc;
    pmix_value_t *val;

    if (PMIX_SUCCESS != (rc = PMIx_Init(&pmix_myproc, NULL, 0))) {
      std::cerr << "Rank " << pmix_myproc.rank << " PMIx_Init failed: " << rc << std::endl;
      abort();
    }
#ifdef VERBOSE
    printf("Client ns %s rank %d: Running\n", pmix_myproc.nspace, pmix_myproc.rank);
#endif
    PMIX_PROC_CONSTRUCT(&pmix_proc);
    PMIX_LOAD_PROCID(&pmix_proc, pmix_myproc.nspace, PMIX_RANK_WILDCARD);

    /* get our job size */
    if (PMIX_SUCCESS != (rc = PMIx_Get(&pmix_proc, PMIX_JOB_SIZE, NULL, 0, &val))) {
      std::cerr << "Rank " << pmix_myproc.rank << " PMIx_Get universe size failed: "
                <<  rc << std::endl;
        abort();
    }

    *nranks = val->data.uint32;
    *rank   = pmix_myproc.rank;

    PMIX_VALUE_RELEASE(val);
    return;
}

static void pmix_bcast(void *buf, size_t nbytes, char *key, int root)
{
    pmix_status_t rc;
    pmix_value_t value;
    pmix_value_t *val;
    pmix_info_t *info;
    bool flag;

    if (static_cast<int>(pmix_myproc.rank) == root) {
      value.type = PMIX_BYTE_OBJECT;
      value.data.bo.bytes = (char *) (buf);
      value.data.bo.size = nbytes;

      rc = PMIx_Put(PMIX_GLOBAL, key, &value);
      if (PMIX_SUCCESS != rc) {
        std::cerr << "Rank " << pmix_myproc.rank << " PMIx_Put failed: " << rc << std::endl;
        abort();
      }

      /* push the data to our PMIx server */
      if (PMIX_SUCCESS != (rc = PMIx_Commit())) {
        std::cerr <<  "Rank " << pmix_myproc.rank << " PMIx_Commit failed: " << rc << std::endl;
        abort();
      }
    }

    /* call fence to synchronize with our peers - instruct
     * the fence operation to collect and return all "put"
     * data from our peers */
    PMIX_INFO_CREATE(info, 1);
    flag = true;
        PMIX_INFO_LOAD(info, PMIX_COLLECT_DATA, &flag, PMIX_BOOL);
    if (PMIX_SUCCESS != (rc = PMIx_Fence(&pmix_proc, 1, info, 1))) {
      std::cerr <<  "Rank " << pmix_myproc.rank << " PMIx_Fence failed: " << rc << std::endl;
      abort();
    }
    PMIX_INFO_FREE(info, 1);

    /* Read the value put by the root. Keep pmix_proc (the wildcard process
     * used by the fence) unchanged so that the broadcast can be repeated. */
    pmix_proc_t root_proc = pmix_proc;
    root_proc.rank = root;
    if (PMIX_SUCCESS != (rc = PMIx_Get(&root_proc, key, NULL, 0, &val))) {
      std::cerr <<  "Rank " << pmix_myproc.rank << " PMIx_Get failed: " << rc << std::endl;
      abort();
    }
    if (PMIX_BYTE_OBJECT != val->type) {
      std::cerr <<  "Rank " << pmix_myproc.rank << " PMIx_Get returned wrong type: " << val->type  << std::endl;
      PMIX_VALUE_RELEASE(val);
      abort();
    }

    if (static_cast<int>(pmix_myproc.rank) != root) {
      if (NULL == val->data.bo.bytes) {
        std::cerr <<  "Rank " << pmix_myproc.rank << " PMIx_Get %d returned NULL pointer\n";
        PMIX_VALUE_RELEASE(val);
        abort();
      }
      memcpy (buf, val->data.bo.bytes, val->data.bo.size);
    }
    PMIX_VALUE_RELEASE(val);

    return;
}
#endif

// SLR helper functions (mimic PMIx pattern)
static void init_slr(int *rank, int *nranks)
{
    int ret = SLR::SLR_Init();
    if (ret != SLR::SLR_SUCCESS) {
        std::cerr << "SLR_Init failed: " << ret << std::endl;
        abort();
    }

    ret = SLR::SLR_Myrank(rank);
    if (ret != SLR::SLR_SUCCESS) {
        std::cerr << "SLR_Myrank failed: " << ret << std::endl;
        abort();
    }

    ret = SLR::SLR_Numprocs(nranks);
    if (ret != SLR::SLR_SUCCESS) {
        std::cerr << "SLR_Numprocs failed: " << ret << std::endl;
        abort();
    }

#ifdef VERBOSE
    printf("SLR rank %d of %d: Running\n", *rank, *nranks);
#endif
}

static void slr_bcast(void *buf, size_t nbytes)
{
    int ret = SLR::SLR_Broadcast(buf, nbytes);
    if (ret != SLR::SLR_SUCCESS) {
        int rank;
        SLR::SLR_Myrank(&rank);
        std::cerr << "Rank " << rank << " SLR_Broadcast failed: " << ret << std::endl;
        abort();
    }
}

static void finalize_slr()
{
    int ret = SLR::SLR_Finalize();
    if (ret != SLR::SLR_SUCCESS) {
        std::cerr << "SLR_Finalize failed: " << ret << std::endl;
        abort();
    }
}

using namespace rocshmem;

int main(int argc, char *argv[]) {
  /**
   * Setup the tester arguments.
   */
  TesterArguments args(argc, argv);

  /***
   * Determine which runtime to use and select a GPU
   */
  char* slr_np = getenv("ROCSHMEM_SLR_NP");
  char* ompi_local_rank = getenv("OMPI_COMM_WORLD_LOCAL_RANK");
  bool using_slr = false;

  int num_devices = 0;

  if (slr_np != nullptr) {
    // Using SLR runtime — fork before any HIP calls; HIP contexts are not fork-safe
    using_slr = true;
    int rank, nranks;
    init_slr(&rank, &nranks);
    CHECK_HIP(hipGetDeviceCount(&num_devices));
    if (rank >= num_devices) {
      std::cerr << "Error: rank " << rank << " exceeds the number of available GPUs ("
                << num_devices << "). Aborting.\n";
      abort();
    }
    CHECK_HIP(hipSetDevice(rank));
  } else if (ompi_local_rank != nullptr) {
    // Using MPI runtime
    CHECK_HIP(hipGetDeviceCount(&num_devices));
    int device_id = atoi(ompi_local_rank);
    if (device_id >= num_devices) {
      std::cerr << "Error: OMPI_COMM_WORLD_LOCAL_RANK=" << device_id
                << " exceeds the number of available GPUs (" << num_devices
                << "). Aborting.\n";
      abort();
    }
    CHECK_HIP(hipSetDevice(device_id));
  } else {
    printf("Could not determine runtime: set ROCSHMEM_SLR_NP for SLR or use Open MPI `mpiexec`\n");
    abort();
  }

  /**
   * Number of init -> tests -> finalize rounds in this process
   * (ROCSHMEM_TEST_INIT_ROUNDS, default 1). More than one round exercises
   * rocshmem_init* after rocshmem_finalize.
   */
  int rounds = 1;
  if (char *env = getenv("ROCSHMEM_TEST_INIT_ROUNDS")) {
    rounds = std::max(1, atoi(env));
  }
  bool test_uuid = false;
  if (char *env = getenv("ROCSHMEM_TEST_UUID")) {
    test_uuid = (atoi(env) != 0);
  }

  enum class InitPath { SLR_UNIQUEID, PMIX_UNIQUEID, MPI };
  InitPath path = InitPath::MPI;
  if (using_slr) {
    path = InitPath::SLR_UNIQUEID;
  }
#ifdef HAVE_PMIX
  else if (test_uuid) {
    path = InitPath::PMIX_UNIQUEID;
  }
#endif

  /*
   * Re-initialization over MPI requires MPI to outlive rocshmem_finalize, so
   * with several rounds the driver owns MPI. A single round keeps the
   * original behavior: rocshmem_init() initializes MPI itself.
   */
  bool driver_owns_mpi = (path == InitPath::MPI && rounds > 1);
#if defined(HAVE_EXTERNAL_MPI)
  if (driver_owns_mpi) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
  }
#else
  if (driver_owns_mpi) {
    std::cout << "SKIPPED: ROCSHMEM_TEST_INIT_ROUNDS > 1 over MPI requires "
                 "a build with external MPI\n";
    return 125;
  }
#endif

#ifdef HAVE_PMIX
  int pmix_rank = 0, pmix_nranks = 0;
  if (path == InitPath::PMIX_UNIQUEID) {
    init_pmix(&pmix_rank, &pmix_nranks);
  }
#endif

  for (int round = 0; round < rounds; ++round) {
    /**
     * Must initialize rocshmem to access arguments needed by the tester.
     */
#if defined(HAVE_EXTERNAL_MPI)
    MPI_Comm round_comm = MPI_COMM_NULL;
#endif
    const char *method = "rocshmem_init";

    if (path == InitPath::SLR_UNIQUEID) {
      // Using SLR runtime
      int ret;
      int rank, nranks;
      rocshmem_uniqueid_t uid;
      rocshmem_init_attr_t attr;

      // Get rank and nranks from SLR
      SLR::SLR_Myrank(&rank);
      SLR::SLR_Numprocs(&nranks);

      if (rank == 0) {
        ret = rocshmem_get_uniqueid(&uid);
        if (ret != ROCSHMEM_SUCCESS) {
          std::cout << rank << ": Error in rocshmem_get_uniqueid. Aborting.\n";
          abort();
        }
      }

      // Broadcast uniqueid from rank 0 to all ranks using SLR
      slr_bcast(&uid, sizeof(rocshmem_uniqueid_t));

      ret = rocshmem_set_attr_uniqueid_args(rank, nranks, &uid, &attr);
      if (ret != ROCSHMEM_SUCCESS) {
        std::cout << rank << ": Error in rocshmem_set_attr_uniqueid_args. Aborting.\n";
        abort();
      }

      ret = rocshmem_init_attr(ROCSHMEM_INIT_WITH_UNIQUEID, &attr);
      if (ret != ROCSHMEM_SUCCESS) {
        std::cout << rank << ": Error in rocshmem_init_attr. Aborting.\n";
        abort();
      }
      method = "rocshmem_init_attr(UNIQUEID)";
    }
#ifdef HAVE_PMIX
    else if (path == InitPath::PMIX_UNIQUEID) {
      int ret;
      rocshmem_uniqueid_t uid;
      rocshmem_init_attr_t attr;

      if (pmix_rank == 0) {
        ret = rocshmem_get_uniqueid (&uid);
        if (ret != ROCSHMEM_SUCCESS) {
          std::cout << pmix_rank << ": Error in rocshmem_get_uniqueid. Aborting.\n";
          abort();
        }
      }

      // A fresh key per round: each round broadcasts a new unique ID.
      std::string key = "rocshmem-uuid-" + std::to_string(round);
      pmix_bcast(&uid, sizeof(rocshmem_uniqueid_t), key.data(), 0);

      // Close PMIx before potentially doing MPI_Init inside rocshmem_init
      if (round == rounds - 1) {
        PMIx_Finalize(NULL, 0);
      }

      ret = rocshmem_set_attr_uniqueid_args(pmix_rank, pmix_nranks, &uid, &attr);
      if (ret != ROCSHMEM_SUCCESS) {
        std::cout << pmix_rank << ": Error in rocshmem_set_attr_uniqueid_args. Aborting.\n";
        abort();
      }

      ret = rocshmem_init_attr(ROCSHMEM_INIT_WITH_UNIQUEID, &attr);
      if (ret != ROCSHMEM_SUCCESS) {
        std::cout << pmix_rank << ": Error in rocshmem_init_attr. Aborting.\n";
        abort();
      }
      method = "rocshmem_init_attr(UNIQUEID)";

#ifdef VERBOSE
      std::cout << pmix_rank << ": rocshmem_init_attr SUCCESS\n";
#endif
    }
#endif
    else {
      // Using MPI runtime
#if defined(HAVE_EXTERNAL_MPI)
      if (driver_owns_mpi && (round % 2 == 1)) {
        // Alternate with initialization from an application communicator.
        MPI_Comm_dup(MPI_COMM_WORLD, &round_comm);
        rocshmem_init_attr_t attr{};
        attr.mpi_comm = &round_comm;
        if (rocshmem_init_attr(ROCSHMEM_INIT_WITH_MPI_COMM, &attr) !=
            ROCSHMEM_SUCCESS) {
          std::cout << "Error in rocshmem_init_attr(MPI_COMM). Aborting.\n";
          abort();
        }
        method = "rocshmem_init_attr(MPI_COMM)";
      } else
#endif
      {
        rocshmem_init();
      }
    }

    if (rounds > 1 && rocshmem_my_pe() == 0) {
      std::cout << "Init round " << round + 1 << "/" << rounds << ": "
                << method << "\n";
    }

    /**
     * Now grab the arguments from rocshmem.
     */
    args.get_arguments();

    /**
     * Using the arguments we just constructed, call the tester factory
     * method to get the tester (specified by the arguments).
     */
    std::vector<Tester *> tests = Tester::create(args);

    /**
     * Run the tests
     */
    for (auto test : tests) {
      test->execute();

      /**
       * The tester factory method news the tester to create it so we clean
       * up the memory here.
       */
      delete test;
    }

    /**
     * The rocshmem library needs to be cleaned up with this call. It pairs
     * with the init function above.
     */
    rocshmem_finalize();

#if defined(HAVE_EXTERNAL_MPI)
    if (round_comm != MPI_COMM_NULL) {
      MPI_Comm_free(&round_comm);
    }
#endif
  }

#if defined(HAVE_EXTERNAL_MPI)
  if (driver_owns_mpi) {
    MPI_Finalize();
  }
#endif

  /**
   * Finalize SLR if it was used
   */
  if (using_slr) {
    finalize_slr();
  }

  return 0;
}
