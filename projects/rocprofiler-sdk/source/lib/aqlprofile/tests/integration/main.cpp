// MIT License
//
// Copyright (c) 2023-2025 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <assert.h>
#include <cstddef>
#include <cstdlib>
#include <dlfcn.h>
#include <set>
#include "counter.hpp"
#include "counter_defs.hpp"
#include "input.hpp"
#include "spm.hpp"
#include "workload.hpp"
#include "hip/hip_runtime.h"
#include "lib/aqlprofile/aqlprofile.hpp"

// Helper macro to detect RDNA3 (gfx11xx) architectures
// These architectures default to Real16 mode and require .set fake16 for legacy F16 instructions
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) ||                        \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) ||                        \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx1170__) ||                        \
    defined(__gfx1171__) || defined(__gfx1200__) || defined(__gfx1201__)
#    define GFX11_RDNA3_ARCH 1
#endif

constexpr uint32_t kDefaultDataSize = 64 * 4;

#define HIP_API_CALL(CALL)                                                                         \
    do                                                                                             \
    {                                                                                              \
        hipError_t _hip_err = (CALL);                                                              \
        if(_hip_err != hipSuccess)                                                                 \
        {                                                                                          \
            std::cerr << __FILE__ << ':' << __LINE__                                               \
                      << " HIP error: " << hipGetErrorString(_hip_err) << std::endl;               \
            abort();                                                                               \
        }                                                                                          \
    } while(0)

//#define ATTEMPT_GMI
#define DOT2_ARCH

class hipMemory
{
public:
    hipMemory(size_t size)
    {
        HIP_API_CALL(hipMalloc(&ptr, size * sizeof(float)));
        HIP_API_CALL(hipMemset(ptr, 0, size * sizeof(float)));
    }
    ~hipMemory()
    {
        if(ptr) HIP_API_CALL(hipFree(ptr));
    }

    hipMemory(hipMemory& other) = delete;
    hipMemory& operator=(hipMemory& other) = delete;

    float* ptr = nullptr;
};

class Stream
{
public:
    Stream() { HIP_API_CALL(hipStreamCreate(&stream)); }
    ~Stream() { HIP_API_CALL(hipStreamDestroy(stream)); }

    Stream(Stream& other) = delete;
    Stream& operator=(Stream& other) = delete;

    void synchronize() const { HIP_API_CALL(hipStreamSynchronize(stream)); }

    hipStream_t stream;
};

class HIPWorkload : public IWorkload
{
public:
    HIPWorkload(AgentInfo& agent, const std::vector<std::string>& counters, uint32_t data_size)
    : data_size_(data_size)
    , src(data_size)
    , dst(data_size)
    {
        col = std::make_unique<Collection>(agent, counters);
    }
    ~HIPWorkload() override         = default;
    virtual std::string_view name() = 0;

    std::map<std::string, int64_t> collect(Queue& queue)
    {
        assert(col);
        return col->iterate(queue, *this);
    }

    void printcounters(Queue& queue)
    {
        std::cout << "Name: " << name() << std::endl;
        for(auto& [name, v] : collect(queue))
            std::cout << " - " << name << ": " << v << std::endl;
    }

    std::unique_ptr<Collection> col{nullptr};
    const uint32_t              data_size_;
    hipMemory                   src;
    hipMemory                   dst;
    Stream                      stream{};
};

__global__ void
copy_kernel(float* a, const float* b, uint32_t data_size)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx < data_size) a[idx] = b[idx];
}

__global__ void
atomic_kernel(float* a, const float* b, uint32_t data_size)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx < data_size) atomicAdd(a + threadIdx.x, b[idx]);
}

__global__ void
iops_kernel_trans()
{
    // 2 F32 Trans OPS
    asm volatile("v_cos_f32 v3, v3; v_cos_f32 v4, v4");
}

__global__ void
iops_kernel1()
{
    asm volatile("v_fma_f32 v3, v1, v2, v3");  // 2 F32 OPs

    asm volatile("v_add_f64 v[0:1], v[2:3], v[4:5]");          // 1 F64 OP
    asm volatile("v_fma_f64 v[0:1], v[2:3], v[4:5], v[6:7]");  // 2 F64 OP
    asm volatile("v_fma_f64 v[0:1], v[2:3], v[4:5], v[6:7]");  // 2 F64 OP
}

__global__ void
iops_kernel2()
{
    // Fallback - removed dot2_f32_f16 instruction
    asm volatile("v_add_f32 v4, v5, v6");                      // 1 F32 OP
    asm volatile("v_fma_f64 v[0:1], v[0:1], v[2:3], v[4:5]");  // 2 F64 OPs
}

class CopyWorkload : public HIPWorkload
{
public:
    CopyWorkload(AgentInfo& agent, const std::vector<std::string>& counters, uint32_t data_size)
    : HIPWorkload(agent, counters, data_size)
    {}
    void run() override
    {
        copy_kernel<<<data_size_ / 64, 64, 0, stream.stream>>>(dst.ptr, src.ptr, data_size_);
        stream.synchronize();
    }
    std::string_view name() override { return "CopyWorkload"; };
};

class SPMCopyWorkload : public IWorkload
{
public:
    explicit SPMCopyWorkload(uint32_t data_size)
    : data_size_(data_size)
    , src(data_size)
    , dst(data_size)
    {}

    void run() override
    {
        copy_kernel<<<data_size_ / 64, 64, 0, stream.stream>>>(dst.ptr, src.ptr, data_size_);
        stream.synchronize();
    }

private:
    const uint32_t data_size_;
    hipMemory      src;
    hipMemory      dst;
    Stream         stream{};
};

class AtomicWorkload : public HIPWorkload
{
public:
    AtomicWorkload(AgentInfo& agent, const std::vector<std::string>& counters, uint32_t data_size)
    : HIPWorkload(agent, counters, data_size)
    {}
    void run() override
    {
        atomic_kernel<<<data_size_ / 64, 64, 0, stream.stream>>>(dst.ptr, src.ptr, data_size_);
        stream.synchronize();
    }
    std::string_view name() override { return "AtomicWorkload"; };
};

class IOPSWorkload1 : public HIPWorkload
{
public:
    IOPSWorkload1(AgentInfo& agent, const std::vector<std::string>& counters, uint32_t data_size)
    : HIPWorkload(agent, counters, data_size)
    {}
    void run() override
    {
        iops_kernel1<<<data_size_ / 64, 64, 0, stream.stream>>>();
        stream.synchronize();
    }
    std::string_view name() override { return "IOPSWorkload1"; };
};

class IOPSWorkload2 : public HIPWorkload
{
public:
    IOPSWorkload2(AgentInfo& agent, const std::vector<std::string>& counters, uint32_t data_size)
    : HIPWorkload(agent, counters, data_size)
    {}
    void run() override
    {
        iops_kernel2<<<data_size_ / 64, 64, 0, stream.stream>>>();
        stream.synchronize();
    }
    std::string_view name() override { return "IOPSWorkload2"; };
};

class IOPSWorkload3 : public HIPWorkload
{
public:
    IOPSWorkload3(AgentInfo& agent, const std::vector<std::string>& counters, uint32_t data_size)
    : HIPWorkload(agent, counters, data_size)
    {}
    void run() override
    {
        iops_kernel_trans<<<data_size_ / 64, 64, 0, stream.stream>>>();
        stream.synchronize();
    }
    std::string_view name() override { return "Trans IOPSWorkload"; };
};

class GMIWorkload : public HIPWorkload
{
public:
    GMIWorkload(AgentInfo& agent, const std::vector<std::string>& counters, uint32_t data_size)
    : HIPWorkload(agent, counters, data_size)
    {}
    void run() override
    {
        auto policies = std::vector<unsigned>{
            hipHostMallocDefault, hipHostMallocCoherent, hipHostMallocNonCoherent};
        for(auto& policy : policies)
        {
            float* srchost;
            float* dsthost;
            HIP_API_CALL(hipHostMalloc(&srchost, data_size_ * sizeof(float), policy));
            HIP_API_CALL(hipHostMalloc(&dsthost, data_size_ * sizeof(float), policy));

            for(size_t i = 0; i < data_size_; i++)
                srchost[i] = float(i);

            copy_kernel<<<data_size_ / 64, 64, 0, stream.stream>>>(dsthost, srchost, data_size_);
            stream.synchronize();
            atomic_kernel<<<data_size_ / 64, 64, 0, stream.stream>>>(srchost, dsthost, data_size_);
            stream.synchronize();
            copy_kernel<<<data_size_ / 64, 64, 0, stream.stream>>>(dst.ptr, src.ptr, data_size_);
            stream.synchronize();

            HIP_API_CALL(hipHostFree(srchost));
            HIP_API_CALL(hipHostFree(dsthost));
        }
    }
    std::string_view name() override { return "GMIWorkload"; };
};

bool
job_matches_architecture(const TestInput::Job& job, std::string_view gfxip)
{
    if(job.architectures.empty()) return true;
    int best_score = 0;
    for(const auto& arch : job.architectures)
        best_score = std::max(best_score, architecture_match_score(gfxip, arch));
    return best_score > 0;
}

int
job_match_score(const TestInput::Job& job, std::string_view gfxip)
{
    if(job.architectures.empty()) return 0;
    int best_score = 0;
    for(const auto& arch : job.architectures)
        best_score = std::max(best_score, architecture_match_score(gfxip, arch));
    return best_score;
}

bool
same_job_config(const TestInput::Job& lhs, const TestInput::Job& rhs)
{
    return lhs.workloads == rhs.workloads && lhs.data_size == rhs.data_size &&
           lhs.spm_interval == rhs.spm_interval && lhs.spm_sample_mode == rhs.spm_sample_mode &&
           lhs.spm_timeout == rhs.spm_timeout && lhs.spm_dump_segments == rhs.spm_dump_segments &&
           lhs.pmc_counters == rhs.pmc_counters && lhs.spm_counters == rhs.spm_counters;
}

bool
job_is_best_match(const std::vector<TestInput::Job>& jobs, size_t index, std::string_view gfxip)
{
    const int score = job_match_score(jobs[index], gfxip);
    if(score == 0) return false;

    int best_score = score;
    for(size_t i = 0; i < jobs.size(); ++i)
    {
        if(i == index) continue;
        if(!same_job_config(jobs[index], jobs[i])) continue;
        best_score = std::max(best_score, job_match_score(jobs[i], gfxip));
    }
    return score == best_score;
}

const std::vector<std::string>&
yaml_job_workloads(const TestInput::Job& job)
{
    return job.workloads;
}

void
printcounters(const std::map<std::string, int64_t>& map)
{
    for(const auto& [name, v] : map)
        std::cout << " - " << name << ": " << v << std::endl;
}

std::vector<std::string>
yaml_job_pmc_counters(const TestInput::Job& job)
{
    return job.pmc_counters;
}

std::vector<std::string>
yaml_job_spm_counters(const TestInput::Job& job)
{
    return job.spm_counters;
}

SpmOptions
get_spm_options(const TestInput::Job& job)
{
    SpmOptions options{};
    if(job.spm_interval) options.sample_interval = *job.spm_interval;
    if(job.spm_sample_mode)
    {
        options.sample_mode = (*job.spm_sample_mode == "REFCLK")
                                  ? AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_REFCLK
                                  : AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_SCLK;
    }
    if(job.spm_timeout) options.timeout = *job.spm_timeout;
    if(job.spm_dump_segments) options.dump_segments = *job.spm_dump_segments;
    return options;
}

uint32_t
get_data_size(const TestInput::Job& job)
{
    return job.data_size.value_or(kDefaultDataSize);
}

void
run_spm_smoke_test(Queue&                          queue,
                   AgentInfo&                      agent,
                   const std::vector<std::string>& counters,
                   const SpmOptions&               options,
                   uint32_t                        data_size)
{
    SPMCopyWorkload workload(data_size);
    SPMPacket       spm(agent, counters, options);

    std::cout << "Name: SPM smoke" << std::endl;
    auto results = spm.collect(queue, workload);
    printcounters(results);

    for(const auto& [name, value] : results)
    {
        if(value <= 0)
        {
            std::cerr << "SPM " << name << " did not increment" << std::endl;
            exit(-1);
        }
    }
}

void
run_yaml_job(Queue& queue, AgentInfo& agent, const TestInput::Job& job, TestMode mode)
{
    if(!job_matches_architecture(job, agent.gfxip)) return;

    const auto pmc_counters = yaml_job_pmc_counters(job);
    const auto spm_counters = yaml_job_spm_counters(job);
    const auto data_size    = get_data_size(job);

    for(const auto& workload_name : yaml_job_workloads(job))
    {
        if(mode != TestMode::Spm && !pmc_counters.empty())
        {
            if(workload_name == "copy")
            {
                CopyWorkload workload(agent, pmc_counters, data_size);
                workload.printcounters(queue);
            }
            else if(workload_name == "atomic")
            {
                AtomicWorkload workload(agent, pmc_counters, data_size);
                workload.printcounters(queue);
            }
            else if(workload_name == "iops1")
            {
                IOPSWorkload1 workload(agent, pmc_counters, data_size);
                workload.printcounters(queue);
            }
            else if(workload_name == "iops2")
            {
                IOPSWorkload2 workload(agent, pmc_counters, data_size);
                workload.printcounters(queue);
            }
            else if(workload_name == "iops3")
            {
                IOPSWorkload3 workload(agent, pmc_counters, data_size);
                workload.printcounters(queue);
            }
            else if(workload_name == "gmi")
            {
                GMIWorkload workload(agent, pmc_counters, data_size);
                workload.printcounters(queue);
            }
            else
            {
                std::cerr << "Unsupported jobs[*].workload=" << workload_name << std::endl;
                exit(-1);
            }
        }

        if(mode != TestMode::Pmc && !spm_counters.empty())
        {
            run_spm_smoke_test(queue, agent, spm_counters, get_spm_options(job), data_size);
        }
    }
}

int
main(int argc, char** argv)
{
    parse_command_line(argc, argv);
    set_counter_definitions_path(get_counter_definitions_path());
    CHECK_HSA(hsa_init());

    const char* tools_lib = std::getenv("HSA_TOOLS_LIB");
    if(tools_lib == nullptr || tools_lib[0] == '\0')
    {
        std::cerr << "HSA_TOOLS_LIB is not set" << std::endl;
        exit(-1);
    }

    using get_hsa_api_table_t = HsaApiTable* (*) ();
    auto* get_hsa_api_table =
        reinterpret_cast<get_hsa_api_table_t>(dlsym(RTLD_DEFAULT, "AqlprofileV2GetHsaApiTable"));

    if(get_hsa_api_table == nullptr)
    {
        void* handle = dlopen(tools_lib, RTLD_NOW | RTLD_NOLOAD | RTLD_GLOBAL);
        if(handle == nullptr)
        {
            std::cerr << "Failed to open HSA tool from HSA_TOOLS_LIB: " << tools_lib << std::endl;
            exit(-1);
        }

        get_hsa_api_table =
            reinterpret_cast<get_hsa_api_table_t>(dlsym(handle, "AqlprofileV2GetHsaApiTable"));
    }

    if(get_hsa_api_table == nullptr)
    {
        std::cerr << "Failed to locate AqlprofileV2GetHsaApiTable in HSA tool" << std::endl;
        exit(-1);
    }

    auto* hsa_api_table = get_hsa_api_table();
    if(hsa_api_table == nullptr)
    {
        std::cerr << "HSA tool did not publish HSA API table" << std::endl;
        exit(-1);
    }

    rocprofiler::aqlprofile::hsa_rsrc_factory_init(hsa_api_table);
    AgentInfo::iterate_agents();

    auto           agent = AgentInfo::gpu_agents.at(0);
    const TestMode mode  = get_test_mode();

    if(const auto defs_path = get_counter_definitions_path(); defs_path)
    {
        std::set<std::string>    seen{};
        std::vector<std::string> combined_pmc{};
        std::vector<std::string> combined_spm{};

        if(const auto input = get_test_input_yaml(); input)
        {
            for(const auto& job : input->jobs)
            {
                if(!job_matches_architecture(job, agent->gfxip)) continue;

                for(const auto& counter : yaml_job_pmc_counters(job))
                {
                    if(seen.insert(counter).second) combined_pmc.push_back(counter);
                }

                for(const auto& counter : yaml_job_spm_counters(job))
                {
                    if(seen.insert(counter).second) combined_spm.push_back(counter);
                }
            }
        }

        if(!combined_pmc.empty())
            load_counter_definitions(*agent, parse_counter_selections(combined_pmc, false), false);
        if(!combined_spm.empty())
            load_counter_definitions(*agent, parse_counter_selections(combined_spm, true), true);
    }

    {
        Queue queue(agent);
        if(const auto input = get_test_input_yaml(); input)
        {
            for(size_t i = 0; i < input->jobs.size(); ++i)
            {
                const auto& job = input->jobs[i];
                if(!job_is_best_match(input->jobs, i, agent->gfxip)) continue;
                const bool has_pmc = !yaml_job_pmc_counters(job).empty();
                const bool has_spm = !yaml_job_spm_counters(job).empty();
                if((mode == TestMode::Pmc && !has_pmc) || (mode == TestMode::Spm && !has_spm))
                    continue;
                run_yaml_job(queue, *agent, job, mode);
            }
        }
    }

    CHECK_HSA(hsa_shut_down());
    return 0;
}
