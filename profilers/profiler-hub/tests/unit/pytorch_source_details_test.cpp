// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// S8: the per-event details of pytorch_source (plan rows KE-01 .. KE-35, no KE-26).
//
// Every fake-driven row builds a loaded_trace_t by hand from the fixture text of
// plan 3.3, derives its store and gives it to the source through a fake_store_loader.
// Each assembled fixture also has a binding test: the fixture's JSON is written to a
// file, loaded with the production loader and compared with the hand-built trace, so a
// builder that drifts from the file shows up there and not as a wrong detail. KE-34 and
// KE-35 read the real files and use the production store loader.

#include "kineto_fixture.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO
#    include "common/thread_pool.hpp"
#    include "fakes/fake_store_loader.hpp"
#    include "fakes/trace_builder.hpp"
#    include "formats/pytorch/kineto_loader.hpp"
#    include "formats/pytorch/kineto_production.hpp"
#    include "formats/pytorch/pytorch_source.hpp"
#    include "formats/pytorch/pytorch_store.hpp"

namespace profiler_hub::test
{
namespace
{

using pytorch::pytorch_source;
using rt::event_type_t;

// ---------------------------------------------------------------------------------------
// The JSON text of the fixtures (plan 3.3), pasted as the plan gives it.
// ---------------------------------------------------------------------------------------

std::string
json_nest()
{
    return R"JSON({"schemaVersion":1,"traceEvents":[{"ph":"X","cat":"cpu_op","name":"A","pid":10,"tid":11,"ts":0,"dur":100},{"ph":"X","cat":"cpu_op","name":"B","pid":10,"tid":11,"ts":10,"dur":40},{"ph":"X","cat":"cpu_op","name":"C","pid":10,"tid":11,"ts":20,"dur":10},{"ph":"X","cat":"cpu_op","name":"D","pid":10,"tid":11,"ts":60,"dur":30},{"ph":"X","cat":"cpu_op","name":"E","pid":10,"tid":11,"ts":100,"dur":20},{"ph":"X","cat":"cuda_profiler_range","name":"R","pid":10,"tid":11,"ts":200,"dur":5,"args":{"smsp__x":3,"Input Dims":[[1]],"other":9}}]})JSON";
}

std::string
json_copy()
{
    return R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"G0"}],"traceEvents":[{"ph":"X","cat":"cpu_op","name":"op","pid":10,"tid":11,"ts":1,"dur":100},{"ph":"X","cat":"gpu_memcpy","name":"HtoD","pid":0,"tid":7,"ts":10,"dur":5,"args":{"device":0,"stream":7,"kind":"HtoD","bytes":4096,"src":"0x7f00","dst":65536}},{"ph":"X","cat":"gpu_memcpy","name":"DtoH","pid":0,"tid":7,"ts":20,"dur":5,"args":{"device":0,"stream":7,"kind":"DtoH","bytes":"512","src":65536,"dst":"0x7f10"}},{"ph":"X","cat":"gpu_memcpy","name":"DtoD","pid":0,"tid":7,"ts":30,"dur":5,"args":{"device":0,"stream":7,"kind":"DtoD","size":128}},{"ph":"X","cat":"gpu_memcpy","name":"nokind","pid":0,"tid":7,"ts":40,"dur":5,"args":{"device":0,"stream":7,"bytes":64}},{"ph":"X","cat":"gpu_memcpy","name":"bare","pid":0,"tid":7,"ts":50,"dur":5,"args":{"device":0,"stream":7}},{"ph":"X","cat":"gpu_memcpy","name":"badbytes","pid":0,"tid":7,"ts":60,"dur":5,"args":{"device":0,"stream":7,"kind":"HtoD","bytes":-1,"size":99,"src":"zz"}}]})JSON";
}

std::string
json_flow()
{
    return R"JSON({"schemaVersion":1,"traceEvents":[{"ph":"X","cat":"cpu_op","name":"outer","pid":10,"tid":11,"ts":100,"dur":100},{"ph":"X","cat":"cpu_op","name":"inner","pid":10,"tid":11,"ts":110,"dur":20},{"ph":"X","cat":"cpu_op","name":"target","pid":10,"tid":12,"ts":300,"dur":10},{"ph":"s","cat":"fwdbwd","name":"flow","id":5,"pid":10,"tid":11,"ts":105},{"ph":"f","cat":"fwdbwd","name":"flow","id":5,"pid":10,"tid":12,"ts":305},{"ph":"s","cat":"fwdbwd","name":"flow","id":6,"pid":10,"tid":11,"ts":115},{"ph":"s","cat":"fwdbwd","name":"flow","id":"abc","pid":10,"tid":11,"ts":105},{"ph":"s","cat":"ac2g","name":"flow","id":8,"pid":10,"tid":11,"ts":105},{"ph":"s","cat":"fwdbwd","name":"flow","id":9,"pid":10,"tid":11,"ts":500}]})JSON";
}

std::string
json_mem4()
{
    return R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"G0"}],"traceEvents":[{"ph":"X","cat":"cpu_op","name":"op","pid":10,"tid":11,"ts":1,"dur":200},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":120.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":140.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":0,"Bytes":-4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":150.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":0,"Bytes":0,"Device Id":0,"Device Type":1,"Addr":1}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":160.0,"s":"t","args":{"Total Reserved":100,"Total Allocated":50,"Bytes":8,"Device Id":-1,"Device Type":1,"Addr":2}}]})JSON";
}

std::string
json_memcpu4()
{
    return R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"G0"}],"traceEvents":[{"ph":"X","cat":"cpu_op","name":"op","pid":10,"tid":11,"ts":1,"dur":200},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":120.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":140.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":0,"Bytes":-4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":150.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":0,"Bytes":0,"Device Id":0,"Device Type":1,"Addr":1}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":160.0,"s":"t","args":{"Total Reserved":100,"Total Allocated":50,"Bytes":8,"Device Id":-1,"Device Type":1,"Addr":2}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":170.0,"s":"t","args":{"Total Reserved":1000,"Total Allocated":500,"Bytes":16,"Device Id":0,"Device Type":0,"Addr":3}}]})JSON";
}

std::string
json_mempartial()
{
    return R"JSON({"schemaVersion":1,"traceEvents":[{"ph":"X","cat":"cpu_op","name":"op","pid":10,"tid":11,"ts":100.0,"dur":100.0},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":120.0,"s":"t","args":{"Total Allocated":100,"Bytes":100,"Device Id":0,"Device Type":1,"Addr":1}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":130.0,"s":"t","args":{"Bytes":50,"Device Id":0,"Device Type":1,"Addr":2}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":140.0,"s":"t","args":{"Total Allocated":-5,"Total Reserved":-1,"Bytes":-50,"Device Id":0,"Device Type":1,"Addr":2}}]})JSON";
}

std::string
json_gpu_plus()
{
    return R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"Fake GPU","totalGlobalMem":1}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":50.0,"args":{"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":110.0,"dur":10.0,"args":{"correlation":7,"External id":1,"bytes":4}},{"ph":"X","cat":"kernel","name":"vec_add","pid":0,"tid":7,"ts":130.0,"dur":20.0,"args":{"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,1,1],"block":[64,2,1],"shared memory":128}}]})JSON";
}

std::string
json_gpu_ext()
{
    return R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"Fake GPU","totalGlobalMem":1}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":50.0,"args":{"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5}},{"ph":"X","cat":"cuda_runtime","name":"hipExtModuleLaunchKernel","pid":10,"tid":11,"ts":110.0,"dur":10.0,"args":{"correlation":7,"External id":1,"bytes":4}},{"ph":"X","cat":"kernel","name":"vec_add","pid":0,"tid":7,"ts":130.0,"dur":20.0,"args":{"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,1,1],"block":[64,2,1],"shared memory":128}}]})JSON";
}

std::string
json_gpu_wrap()
{
    return R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"Fake GPU","totalGlobalMem":1}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":50.0,"args":{"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":110.0,"dur":10.0,"args":{"correlation":7,"External id":1,"bytes":4}},{"ph":"X","cat":"kernel","name":"vec_add","pid":0,"tid":7,"ts":130.0,"dur":20.0,"args":{"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4294967296,1,1],"block":[4294967296,1,1],"shared memory":128}}]})JSON";
}

std::string
json_gpu_nolaunch()
{
    return R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"Fake GPU","totalGlobalMem":1}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":50.0,"args":{"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5}},{"ph":"X","cat":"kernel","name":"vec_add","pid":0,"tid":7,"ts":130.0,"dur":20.0,"args":{"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,1,1],"block":[64,2,1],"shared memory":128}}]})JSON";
}

std::string
json_gpu_noblock()
{
    return R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"Fake GPU","totalGlobalMem":1}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":50.0,"args":{"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":110.0,"dur":10.0,"args":{"correlation":7,"External id":1,"bytes":4}},{"ph":"X","cat":"kernel","name":"vec_add","pid":0,"tid":7,"ts":130.0,"dur":20.0,"args":{"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,1,1],"shared memory":128}}]})JSON";
}

std::string
json_gpu_forms()
{
    return R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"Fake GPU","totalGlobalMem":1}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":50.0,"args":{"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":110.0,"dur":10.0,"args":{"correlation":7,"External id":1,"bytes":4}},{"ph":"X","cat":"kernel","name":"vec_add","pid":0,"tid":7,"ts":130.0,"dur":20.0,"args":{"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,"0x10",3.0],"block":[1],"shared memory":128}}]})JSON";
}

std::string
json_gpu_badblock()
{
    return R"JSON({"schemaVersion": 1, "deviceProperties": [{"id": 0, "name": "Fake GPU", "totalGlobalMem": 1}], "traceEvents": [{"ph": "M", "name": "process_name", "pid": 10, "tid": 0, "args": {"name": "python3"}}, {"ph": "M", "name": "thread_name", "pid": 10, "tid": 11, "args": {"name": "main"}}, {"ph": "X", "cat": "cpu_op", "name": "aten::add", "pid": 10, "tid": 11, "ts": 100.0, "dur": 50.0, "args": {"External id": 1, "Input Dims": [[2, 3]], "Input type": ["float"], "Python id": 5}}, {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 10, "tid": 11, "ts": 110.0, "dur": 10.0, "args": {"correlation": 7, "External id": 1, "bytes": 4}}, {"ph": "X", "cat": "kernel", "name": "vec_add", "pid": 0, "tid": 7, "ts": 130.0, "dur": 20.0, "args": {"device": 0, "stream": 7, "correlation": 7, "External id": 1, "grid": [2, 2, 2], "block": [-1, "x", "12abc"], "shared memory": 128}}]})JSON";
}

std::string
json_module()
{
    return R"JSON({"schemaVersion":1,"traceEvents":[{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":5.0,"args":{"Module Hierarchy":"a.b"}}]})JSON";
}

// F-CORR: shared correlations across kernels, copies and an allocation, and a flow with
// args.
std::string
json_corr()
{
    return R"JSON({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"G0"}],"traceEvents":[{"ph":"X","cat":"cuda_runtime","name":"cudaGraphLaunch","pid":10,"tid":11,"ts":100,"dur":10,"args":{"correlation":11}},{"ph":"s","cat":"fwdbwd","name":"flow","id":21,"pid":10,"tid":11,"ts":105,"args":{"note":"x","n":2}},{"ph":"X","cat":"kernel","name":"gA","pid":0,"tid":7,"ts":120,"dur":5,"args":{"device":0,"stream":7,"correlation":11,"grid":[1,1,1],"block":[1,1,1]}},{"ph":"X","cat":"kernel","name":"gB","pid":0,"tid":7,"ts":130,"dur":5,"args":{"device":0,"stream":7,"correlation":11,"grid":[1,1,1],"block":[1,1,1]}},{"ph":"X","cat":"gpu_memcpy","name":"c1","pid":0,"tid":7,"ts":140,"dur":5,"args":{"device":0,"stream":7,"kind":"HtoD","bytes":4,"correlation":12}},{"ph":"X","cat":"gpu_memcpy","name":"c2","pid":0,"tid":7,"ts":150,"dur":5,"args":{"device":0,"stream":7,"kind":"HtoD","bytes":4,"correlation":12}},{"ph":"X","cat":"kernel","name":"kX","pid":0,"tid":7,"ts":160,"dur":5,"args":{"device":0,"stream":7,"correlation":13,"grid":[1,1,1],"block":[1,1,1]}},{"ph":"X","cat":"gpu_memcpy","name":"cX","pid":0,"tid":7,"ts":170,"dur":5,"args":{"device":0,"stream":7,"kind":"HtoD","bytes":4,"correlation":13}},{"ph":"X","cat":"kernel","name":"kY","pid":0,"tid":7,"ts":180,"dur":5,"args":{"device":0,"stream":7,"correlation":14,"grid":[1,1,1],"block":[1,1,1]}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":300,"s":"t","args":{"Bytes":8,"Device Id":0,"Device Type":1,"Addr":1,"correlation":14}},{"ph":"X","cat":"cpu_op","name":"bwd","pid":10,"tid":11,"ts":400,"dur":10},{"ph":"f","cat":"fwdbwd","name":"flow","id":21,"pid":10,"tid":11,"ts":405}]})JSON";
}

// ---------------------------------------------------------------------------------------
// The same fixtures as builders. Every value is typed from the JSON above.
// ---------------------------------------------------------------------------------------

constexpr const char* k_base_kernel_args =
    R"({"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,1,1],"block":[64,2,1],"shared memory":128})";
constexpr const char* k_wrap_kernel_args =
    R"({"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4294967296,1,1],"block":[4294967296,1,1],"shared memory":128})";
constexpr const char* k_noblock_kernel_args =
    R"({"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,1,1],"shared memory":128})";
constexpr const char* k_forms_kernel_args =
    R"({"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,"0x10",3.0],"block":[1],"shared memory":128})";
constexpr const char* k_badblock_kernel_args =
    R"({"device":0,"stream":7,"correlation":7,"External id":1,"grid":[2,2,2],"block":[-1,"x","12abc"],"shared memory":128})";

// F-GPU+ and its variants: aten::add, an optional launch call and the kernel.
loaded_trace_t
gpu_plus_trace(const std::string& launch_name, const std::string& kernel_args)
{
    trace_assembler a;
    a.add_event(
        { .name   = "aten::add",
          .cat    = "cpu_op",
          .pid    = 10,
          .tid    = 11,
          .ts_ns  = 100'000,
          .dur_ns = 50'000,
          .ext    = 1,
          .args =
              R"({"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5})" });
    if(!launch_name.empty())
    {
        a.add_event({ .name   = launch_name,
                      .cat    = "cuda_runtime",
                      .pid    = 10,
                      .tid    = 11,
                      .ts_ns  = 110'000,
                      .dur_ns = 10'000,
                      .corr   = 7,
                      .ext    = 1,
                      .args   = R"({"correlation":7,"External id":1,"bytes":4})" });
    }
    a.add_event({ .name   = "vec_add",
                  .cat    = "kernel",
                  .pid    = 0,
                  .tid    = 7,
                  .ts_ns  = 130'000,
                  .dur_ns = 20'000,
                  .device = 0,
                  .stream = 7,
                  .corr   = 7,
                  .ext    = 1,
                  .args   = kernel_args });
    auto t                     = a.take();
    t.schema_version           = 1;
    t.thread_names[{ 10, 11 }] = "main";
    t.process_names[10]        = "python3";
    t.device_names[0]          = "Fake GPU";
    t.device_json[0]           = R"({"id":0,"name":"Fake GPU","totalGlobalMem":1})";
    t.diag.total               = launch_name.empty() ? 4 : 5;
    t.diag.x_events            = launch_name.empty() ? 2 : 3;
    t.diag.meta_events         = 2;
    return t;
}

loaded_trace_t
nest_trace()
{
    trace_assembler a;
    a.add_event({ .name   = "A",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 0,
                  .dur_ns = 100'000 });
    a.add_event({ .name   = "B",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 10'000,
                  .dur_ns = 40'000 });
    a.add_event({ .name   = "C",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 20'000,
                  .dur_ns = 10'000 });
    a.add_event({ .name   = "D",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 60'000,
                  .dur_ns = 30'000 });
    a.add_event({ .name   = "E",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 100'000,
                  .dur_ns = 20'000 });
    a.add_event({ .name   = "R",
                  .cat    = "cuda_profiler_range",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 200'000,
                  .dur_ns = 5'000,
                  .args   = R"({"smsp__x":3,"Input Dims":[[1]],"other":9})" });
    auto t           = a.take();
    t.schema_version = 1;
    t.diag.total     = 6;
    t.diag.x_events  = 6;
    return t;
}

loaded_trace_t
copy_trace()
{
    trace_assembler a;
    a.add_event({ .name   = "op",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 1'000,
                  .dur_ns = 100'000 });
    a.add_event(
        { .name   = "HtoD",
          .cat    = "gpu_memcpy",
          .pid    = 0,
          .tid    = 7,
          .ts_ns  = 10'000,
          .dur_ns = 5'000,
          .device = 0,
          .stream = 7,
          .args =
              R"({"device":0,"stream":7,"kind":"HtoD","bytes":4096,"src":"0x7f00","dst":65536})" });
    a.add_event(
        { .name   = "DtoH",
          .cat    = "gpu_memcpy",
          .pid    = 0,
          .tid    = 7,
          .ts_ns  = 20'000,
          .dur_ns = 5'000,
          .device = 0,
          .stream = 7,
          .args =
              R"({"device":0,"stream":7,"kind":"DtoH","bytes":"512","src":65536,"dst":"0x7f10"})" });
    a.add_event({ .name   = "DtoD",
                  .cat    = "gpu_memcpy",
                  .pid    = 0,
                  .tid    = 7,
                  .ts_ns  = 30'000,
                  .dur_ns = 5'000,
                  .device = 0,
                  .stream = 7,
                  .args   = R"({"device":0,"stream":7,"kind":"DtoD","size":128})" });
    a.add_event({ .name   = "nokind",
                  .cat    = "gpu_memcpy",
                  .pid    = 0,
                  .tid    = 7,
                  .ts_ns  = 40'000,
                  .dur_ns = 5'000,
                  .device = 0,
                  .stream = 7,
                  .args   = R"({"device":0,"stream":7,"bytes":64})" });
    a.add_event({ .name   = "bare",
                  .cat    = "gpu_memcpy",
                  .pid    = 0,
                  .tid    = 7,
                  .ts_ns  = 50'000,
                  .dur_ns = 5'000,
                  .device = 0,
                  .stream = 7,
                  .args   = R"({"device":0,"stream":7})" });
    a.add_event(
        { .name   = "badbytes",
          .cat    = "gpu_memcpy",
          .pid    = 0,
          .tid    = 7,
          .ts_ns  = 60'000,
          .dur_ns = 5'000,
          .device = 0,
          .stream = 7,
          .args =
              R"({"device":0,"stream":7,"kind":"HtoD","bytes":-1,"size":99,"src":"zz"})" });
    auto t            = a.take();
    t.schema_version  = 1;
    t.device_names[0] = "G0";
    t.device_json[0]  = R"({"id":0,"name":"G0"})";
    t.diag.total      = 7;
    t.diag.x_events   = 7;
    return t;
}

loaded_trace_t
flow_trace()
{
    trace_assembler a;
    a.add_event({ .name   = "outer",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 100'000,
                  .dur_ns = 100'000 });
    a.add_event({ .name   = "inner",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 110'000,
                  .dur_ns = 20'000 });
    a.add_event({ .name   = "target",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 12,
                  .ts_ns  = 300'000,
                  .dur_ns = 10'000 });
    auto t           = a.take();
    t.schema_version = 1;
    // The file has six flow records; the string id and the ac2g one are not kept.
    t.flows.push_back({ 's', 5, 105'000, 10, 11, "fwdbwd", 0, 0 });
    t.flows.push_back({ 'f', 5, 305'000, 10, 12, "fwdbwd", 0, 0 });
    t.flows.push_back({ 's', 6, 115'000, 10, 11, "fwdbwd", 0, 0 });
    t.flows.push_back({ 's', 9, 500'000, 10, 11, "fwdbwd", 0, 0 });
    t.diag.total    = 9;
    t.diag.x_events = 3;
    t.diag.flow_s   = 5;
    t.diag.flow_f   = 1;
    return t;
}

// F-MEM-4, and with a CPU instant at 170 us F-MEM-CPU4.
loaded_trace_t
mem_trace(bool with_cpu)
{
    trace_assembler a;
    a.add_event({ .name   = "op",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 1'000,
                  .dur_ns = 200'000 });
    a.add_memory(
        120'000,
        R"({"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000})",
        { .device_type = 1,
          .device_id   = 0,
          .bytes       = 4096,
          .address     = 1000,
          .allocated   = 4096,
          .reserved    = 8192 });
    a.add_memory(
        140'000,
        R"({"Total Reserved":8192,"Total Allocated":0,"Bytes":-4096,"Device Id":0,"Device Type":1,"Addr":1000})",
        { .device_type = 1,
          .device_id   = 0,
          .bytes       = -4096,
          .address     = 1000,
          .allocated   = 0,
          .reserved    = 8192 });
    a.add_memory(
        150'000,
        R"({"Total Reserved":8192,"Total Allocated":0,"Bytes":0,"Device Id":0,"Device Type":1,"Addr":1})",
        { .device_type = 1,
          .device_id   = 0,
          .bytes       = 0,
          .address     = 1,
          .allocated   = 0,
          .reserved    = 8192 });
    a.add_memory(
        160'000,
        R"({"Total Reserved":100,"Total Allocated":50,"Bytes":8,"Device Id":-1,"Device Type":1,"Addr":2})",
        { .device_type = 1,
          .device_id   = -1,
          .bytes       = 8,
          .address     = 2,
          .allocated   = 50,
          .reserved    = 100 });
    if(with_cpu)
    {
        a.add_memory(
            170'000,
            R"({"Total Reserved":1000,"Total Allocated":500,"Bytes":16,"Device Id":0,"Device Type":0,"Addr":3})",
            { .device_type = 0,
              .device_id   = 0,
              .bytes       = 16,
              .address     = 3,
              .allocated   = 500,
              .reserved    = 1000 });
    }
    auto t               = a.take();
    t.schema_version     = 1;
    t.device_names[0]    = "G0";
    t.device_json[0]     = R"({"id":0,"name":"G0"})";
    t.diag.total         = with_cpu ? 6 : 5;
    t.diag.x_events      = 1;
    t.diag.memory_events = with_cpu ? 5 : 4;
    return t;
}

loaded_trace_t
mem_partial_trace()
{
    trace_assembler a;
    a.add_event({ .name   = "op",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 100'000,
                  .dur_ns = 100'000 });
    a.add_memory(
        120'000,
        R"({"Total Allocated":100,"Bytes":100,"Device Id":0,"Device Type":1,"Addr":1})",
        { .device_type = 1,
          .device_id   = 0,
          .bytes       = 100,
          .address     = 1,
          .allocated   = 100,
          .reserved    = -1 });
    a.add_memory(130'000,
                 R"({"Bytes":50,"Device Id":0,"Device Type":1,"Addr":2})",
                 { .device_type = 1,
                   .device_id   = 0,
                   .bytes       = 50,
                   .address     = 2,
                   .allocated   = -1,
                   .reserved    = -1 });
    a.add_memory(
        140'000,
        R"({"Total Allocated":-5,"Total Reserved":-1,"Bytes":-50,"Device Id":0,"Device Type":1,"Addr":2})",
        { .device_type = 1,
          .device_id   = 0,
          .bytes       = -50,
          .address     = 2,
          .allocated   = -5,
          .reserved    = -1 });
    auto t               = a.take();
    t.schema_version     = 1;
    t.diag.total         = 4;
    t.diag.x_events      = 1;
    t.diag.memory_events = 3;
    return t;
}

// KE-12: one cpu_op whose only arg is a string-valued Module Hierarchy.
loaded_trace_t
module_trace()
{
    trace_assembler a;
    a.add_event({ .name   = "aten::add",
                  .cat    = "cpu_op",
                  .pid    = 10,
                  .tid    = 11,
                  .ts_ns  = 100'000,
                  .dur_ns = 5'000,
                  .args   = R"({"Module Hierarchy":"a.b"})" });
    auto t           = a.take();
    t.schema_version = 1;
    t.diag.total     = 1;
    t.diag.x_events  = 1;
    return t;
}

// ---------------------------------------------------------------------------------------
// Reading what a caller gets back
// ---------------------------------------------------------------------------------------

std::string_view
type_name(event_type_t type)
{
    switch(type)
    {
        case event_type_t::region: return "region";
        case event_type_t::kernel_dispatch: return "kernel";
        case event_type_t::memory_copy: return "copy";
        case event_type_t::memory_allocate: return "alloc";
        case event_type_t::sample: return "sample";
        case event_type_t::pmc_event: return "pmc";
        case event_type_t::hip_event: return "hip";
    }
    return "?";
}

// "[id:type:name, ...]" of the events correlated_events returned.
std::string
correlated_text(const rt::timeline_event_list_t& events)
{
    std::string out = "[";
    for(const auto& e : events)
    {
        if(out.size() > 1) out += ", ";
        out += std::to_string(e.unique_identifier.id) + ":" +
               std::string{ type_name(e.unique_identifier.type) } + ":" +
               std::string{ e.display_name };
    }
    return out + "]";
}

// "[id:name, ...]" of a call stack, innermost first.
std::string
stack_text(const rt::call_stack_t& stack)
{
    std::string out = "[";
    for(const auto& frame : stack)
    {
        if(out.size() > 1) out += ", ";
        if(!frame.program_counter)
        {
            out += "<no pc>";
            continue;
        }
        out += std::to_string(frame.program_counter->event_id) + ":" +
               frame.program_counter->function;
    }
    return out + "]";
}

// "position:name=value" of each arg, joined with "|".
std::string
args_text(const std::vector<rt::arg_data_t>& args)
{
    std::string out;
    for(const auto& a : args)
    {
        if(!out.empty()) out += "|";
        out += std::to_string(a.position) + ":" + a.name + "=" + a.value;
    }
    return out;
}

std::size_t
count_of(const std::string& text, std::string_view needle)
{
    std::size_t n = 0;
    for(auto at = text.find(needle); at != std::string::npos;
        at      = text.find(needle, at + 1))
    {
        ++n;
    }
    return n;
}

// ---------------------------------------------------------------------------------------
// The source a row reads
// ---------------------------------------------------------------------------------------

constexpr const char* k_fake_path = "/x/y.json";

std::unique_ptr<pytorch_source>
load_source(const std::string& path, std::shared_ptr<const pytorch::store_loader> loader)
{
    const source_request_t request{
        path,
        "uuid-1",
        rt::trace_format_t{ rt::trace_schema_t::pytorch_kineto, version_t{ 1, 0, 0 } }
    };
    auto source = std::make_unique<pytorch_source>(request, std::move(loader));
    common::thread_pool workers{ 1 };
    catalog_cache_t     cache;
    source->load_catalog(workers, cache);
    return source;
}

// An event as a caller holds it after reading its track: the id and type, and the track
// the source says it is on.
rt::timeline_event_t
event_of(pytorch_source& source, event_type_t type, std::size_t id)
{
    rt::timeline_event_t event{};
    event.unique_identifier = { id, type };
    event.track             = source.track_of(event);
    return event;
}

class KinetoSourceDetails : public KinetoFixture
{
protected:
    // A source over a store derived from @p trace, through a fake store loader.
    pytorch_source& open(loaded_trace_t trace)
    {
        m_loader = std::make_shared<fake_store_loader>(
            fake_store_script_t{}.returning(pytorch::derive_store(std::move(trace))));
        m_source = load_source(k_fake_path, m_loader);
        return *m_source;
    }

    // A source over a real file of tests/data/kineto, through the production loader.
    pytorch_source& open_file(std::string_view name)
    {
        m_source =
            load_source(data_path(name).string(), pytorch::production_store_loader());
        return *m_source;
    }

    // A source over a file at @p path, through the production loader.
    pytorch_source& open_path(const std::string& path)
    {
        m_source = load_source(path, pytorch::production_store_loader());
        return *m_source;
    }

    rt::timeline_event_t event(event_type_t type, std::size_t id)
    {
        return event_of(*m_source, type, id);
    }

    void TearDown() override
    {
        if(m_loader)
        {
            EXPECT_EQ(m_loader->stats()->load_calls, 1u);
            EXPECT_EQ(m_loader->stats()->paths, std::vector<std::string>{ k_fake_path });
        }
        KinetoFixture::TearDown();
    }

private:
    std::shared_ptr<fake_store_loader> m_loader;
    std::unique_ptr<pytorch_source>    m_source;
};

constexpr std::size_t k_absent = 999;

// ---------------------------------------------------------------------------------------
// KE-01 .. KE-07: correlated events and call stacks
// ---------------------------------------------------------------------------------------

TEST_F(KinetoSourceDetails, CorrelatedLaunchToKernel)  // KE-01
{
    auto& source = open(gpu_plus_trace("cudaLaunchKernel", k_base_kernel_args));
    EXPECT_EQ(correlated_text(source.correlated_events(event(event_type_t::region, 2))),
              "[1:kernel:vec_add]");
    EXPECT_EQ(correlated_text(
                  source.correlated_events(event(event_type_t::kernel_dispatch, 1))),
              "[2:region:cudaLaunchKernel]");
}

TEST_F(KinetoSourceDetails, CorrelatedRules)  // KE-02
{
    auto& source = open(f_table_trace());
    EXPECT_EQ(correlated_text(source.correlated_events(event(event_type_t::region, 2))),
              "[1:kernel:kA]");
    EXPECT_EQ(correlated_text(source.correlated_events(event(event_type_t::region, 4))),
              "[2:kernel:kB]");
    EXPECT_EQ(correlated_text(
                  source.correlated_events(event(event_type_t::kernel_dispatch, 1))),
              "[2:region:cudaLaunchKernel]");
    EXPECT_EQ(correlated_text(
                  source.correlated_events(event(event_type_t::kernel_dispatch, 2))),
              "[4:region:cudaLaunchKernel]");
    EXPECT_TRUE(source.correlated_events(event(event_type_t::memory_copy, 1)).empty());
    EXPECT_TRUE(source.correlated_events(event(event_type_t::region, 1)).empty());
}

TEST_F(KinetoSourceDetails, CorrelatedNone)  // KE-03
{
    auto& source = open(f_table_trace());
    EXPECT_TRUE(source.correlated_events(event(event_type_t::region, k_absent)).empty());
    EXPECT_TRUE(
        source.correlated_events(event(event_type_t::kernel_dispatch, 3)).empty());
    EXPECT_TRUE(source.correlated_events(event(static_cast<event_type_t>(9), 1)).empty());
    EXPECT_TRUE(
        source.correlated_events(event(event_type_t::memory_allocate, 1)).empty());
    EXPECT_TRUE(source.correlated_events(event(event_type_t::hip_event, 1)).empty());
}

TEST_F(KinetoSourceDetails, CallStackNest)  // KE-04
{
    auto&             source     = open(nest_trace());
    const std::string expected[] = { "[1:A]",      "[2:B, 1:A]", "[3:C, 2:B, 1:A]",
                                     "[4:D, 1:A]", "[5:E]",      "[6:R]" };
    for(std::size_t id = 1; id <= 6; ++id)
    {
        EXPECT_EQ(stack_text(source.call_stack(event(event_type_t::region, id))),
                  expected[id - 1])
            << "region " << id;
    }
}

TEST_F(KinetoSourceDetails, CallStackLaunch)  // KE-05
{
    auto& source = open(gpu_plus_trace("cudaLaunchKernel", k_base_kernel_args));
    EXPECT_EQ(stack_text(source.call_stack(event(event_type_t::region, 2))),
              "[2:cudaLaunchKernel, 1:aten::add]");
}

TEST_F(KinetoSourceDetails, CallStackNotForOthers)  // KE-06
{
    auto& source = open(f_table_trace());
    EXPECT_TRUE(source.call_stack(event(event_type_t::kernel_dispatch, 1)).empty());
    EXPECT_TRUE(source.call_stack(event(event_type_t::memory_copy, 1)).empty());
    EXPECT_TRUE(source.call_stack(event(event_type_t::memory_allocate, 1)).empty());
    EXPECT_TRUE(source.call_stack(event(event_type_t::hip_event, 1)).empty());
    EXPECT_TRUE(source.call_stack(event(event_type_t::region, k_absent)).empty());
}

TEST_F(KinetoSourceDetails, CallStackFlowNest)  // KE-07
{
    auto& source = open(flow_trace());
    EXPECT_EQ(stack_text(source.call_stack(event(event_type_t::region, 2))),
              "[2:inner, 1:outer]");
    EXPECT_EQ(stack_text(source.call_stack(event(event_type_t::region, 1))), "[1:outer]");
    EXPECT_EQ(stack_text(source.call_stack(event(event_type_t::region, 3))),
              "[3:target]");
}

// ---------------------------------------------------------------------------------------
// KE-08 .. KE-15: region details
//
// region_data_t has no scope member, so the scope a region is read in (host span, runtime
// call, profiler range) shows only in which named args it keeps; the rows assert that.
// ---------------------------------------------------------------------------------------

TEST_F(KinetoSourceDetails, RegionPlainOp)  // KE-08
{
    auto&      source  = open(nest_trace());
    const auto details = source.region_details(event(event_type_t::region, 1));
    ASSERT_TRUE(details.has_value());
    EXPECT_EQ(details->name, "A");
    EXPECT_EQ(details->extdata, "{}");
    EXPECT_TRUE(details->args.empty());
}

TEST_F(KinetoSourceDetails, RegionProfilerRange)  // KE-09
{
    auto&      source  = open(nest_trace());
    const auto details = source.region_details(event(event_type_t::region, 6));
    ASSERT_TRUE(details.has_value());
    EXPECT_EQ(details->name, "R");
    EXPECT_EQ(details->extdata, R"({"smsp__x":3,"Input Dims":[[1]],"other":9})");
    EXPECT_EQ(args_text(details->args), "0:smsp__x=3|1:Input Dims=[[1]]");
    for(const auto& arg : details->args)
    {
        EXPECT_TRUE(arg.type.empty()) << arg.name;
    }
}

TEST_F(KinetoSourceDetails, RegionWithArgs)  // KE-10
{
    auto&      source  = open(gpu_plus_trace("cudaLaunchKernel", k_base_kernel_args));
    const auto details = source.region_details(event(event_type_t::region, 1));
    ASSERT_TRUE(details.has_value());
    EXPECT_EQ(details->name, "aten::add");
    EXPECT_EQ(
        details->extdata,
        R"({"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5})");
    EXPECT_EQ(args_text(details->args),
              "0:Input Dims=[[2,3]]|1:Input type=[\"float\"]|2:Python id=5");
    ASSERT_TRUE(details->event);
    EXPECT_EQ(details->event->correlation_id, 1u);
}

TEST_F(KinetoSourceDetails, RegionRuntimeCall)  // KE-11
{
    auto&      source  = open(gpu_plus_trace("cudaLaunchKernel", k_base_kernel_args));
    const auto details = source.region_details(event(event_type_t::region, 2));
    ASSERT_TRUE(details.has_value());
    EXPECT_EQ(details->name, "cudaLaunchKernel");
    EXPECT_EQ(details->extdata, R"({"correlation":7,"External id":1,"bytes":4})");
    EXPECT_EQ(args_text(details->args), "0:bytes=4");
    ASSERT_TRUE(details->event);
    EXPECT_EQ(details->event->stack_id, 7u);
    EXPECT_EQ(details->event->parent_stack_id, 7u);
    EXPECT_EQ(details->event->correlation_id, 1u);
    EXPECT_EQ(details->event->event_category, "cuda_runtime");
}

TEST_F(KinetoSourceDetails, RegionStringArgRaw)  // KE-12
{
    auto&      source  = open(module_trace());
    const auto details = source.region_details(event(event_type_t::region, 1));
    ASSERT_TRUE(details.has_value());
    ASSERT_EQ(details->args.size(), 1u);
    EXPECT_EQ(details->args[0].name, "Module Hierarchy");
    EXPECT_EQ(details->args[0].value, "a.b");
}

TEST_F(KinetoSourceDetails, RegionNone)  // KE-13
{
    auto& source = open(f_table_trace());
    EXPECT_FALSE(
        source.region_details(event(event_type_t::region, k_absent)).has_value());
    EXPECT_FALSE(
        source.region_details(event(event_type_t::kernel_dispatch, 1)).has_value());
}

TEST_F(KinetoSourceDetails, RegionExtdataWithFlows)  // KE-14
{
    auto&      source = open(flow_trace());
    const auto outer  = source.region_details(event(event_type_t::region, 1));
    const auto inner  = source.region_details(event(event_type_t::region, 2));
    const auto target = source.region_details(event(event_type_t::region, 3));
    ASSERT_TRUE(outer.has_value());
    ASSERT_TRUE(inner.has_value());
    ASSERT_TRUE(target.has_value());
    EXPECT_EQ(outer->extdata,
              R"({"flows":[{"category":"fwdbwd","id":5,"end":"start"}]})");
    EXPECT_EQ(inner->extdata,
              R"({"flows":[{"category":"fwdbwd","id":6,"end":"start"}]})");
    EXPECT_EQ(target->extdata,
              R"({"flows":[{"category":"fwdbwd","id":5,"end":"finish"}]})");
}

TEST_F(KinetoSourceDetails, FlowsDropped)  // KE-15 (O-4)
{
    auto&       source = open(flow_trace());
    std::string all;
    std::size_t flows = 0;
    for(std::size_t id = 1; id <= 3; ++id)
    {
        const auto details = source.region_details(event(event_type_t::region, id));
        ASSERT_TRUE(details.has_value()) << "region " << id;
        all += details->extdata;
        flows += count_of(details->extdata, "\"category\"");
    }
    EXPECT_EQ(all.find("abc"), std::string::npos);
    EXPECT_EQ(all.find("ac2g"), std::string::npos);
    EXPECT_EQ(all.find("\"id\":9"), std::string::npos);
    EXPECT_EQ(flows, 3u);
}

// ---------------------------------------------------------------------------------------
// KE-16 .. KE-24: kernel details
// ---------------------------------------------------------------------------------------

TEST_F(KinetoSourceDetails, KernelDetailsGpuPlus)  // KE-16
{
    auto&      source = open(gpu_plus_trace("cudaLaunchKernel", k_base_kernel_args));
    const auto d =
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 1));
    ASSERT_TRUE(d.has_value());
    EXPECT_EQ(d->grid_size_x, 256u);
    EXPECT_EQ(d->grid_size_y, 2u);
    EXPECT_EQ(d->grid_size_z, 1u);
    EXPECT_EQ(d->workgroup_size_x, 64u);
    EXPECT_EQ(d->workgroup_size_y, 2u);
    EXPECT_EQ(d->workgroup_size_z, 1u);
    ASSERT_TRUE(d->group_segment_size.has_value());
    EXPECT_EQ(*d->group_segment_size, 128u);
    EXPECT_EQ(d->name, "vec_add");
    ASSERT_TRUE(d->event);
    EXPECT_EQ(d->event->stack_id, 7u);
    EXPECT_EQ(d->event->parent_stack_id, 7u);
    EXPECT_EQ(d->event->correlation_id, 1u);
    EXPECT_EQ(d->event->event_category, "kernel");
    ASSERT_TRUE(d->process_info);
    EXPECT_EQ(d->process_info->id, 1u);
    // A stream track has no thread: the C API shows thread row 0.
    EXPECT_TRUE(!d->thread_info || d->thread_info->id == 0u);
    ASSERT_TRUE(d->agent_info);
    EXPECT_EQ(d->agent_info->id, 1u);
    EXPECT_EQ(d->agent_info->name, "GPU 0");
    EXPECT_EQ(d->agent_info->product_name, "Fake GPU");
}

TEST_F(KinetoSourceDetails, KernelNoMultiplyForExt)  // KE-17 (O-2)
{
    auto& source = open(gpu_plus_trace("hipExtModuleLaunchKernel", k_base_kernel_args));
    const auto d =
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 1));
    ASSERT_TRUE(d.has_value());
    EXPECT_EQ(d->grid_size_x, 4u);
    EXPECT_EQ(d->grid_size_y, 1u);
    EXPECT_EQ(d->grid_size_z, 1u);
    EXPECT_EQ(d->workgroup_size_x, 64u);
    EXPECT_EQ(d->workgroup_size_y, 2u);
    EXPECT_EQ(d->workgroup_size_z, 1u);
}

TEST_F(KinetoSourceDetails, KernelNoLaunchMultiplies)  // KE-18
{
    auto&      source = open(gpu_plus_trace("", k_base_kernel_args));
    const auto d =
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 1));
    ASSERT_TRUE(d.has_value());
    EXPECT_EQ(d->grid_size_x, 256u);
    EXPECT_EQ(d->grid_size_y, 2u);
    EXPECT_EQ(d->grid_size_z, 1u);
    EXPECT_TRUE(
        source.correlated_events(event(event_type_t::kernel_dispatch, 1)).empty());
}

TEST_F(KinetoSourceDetails, KernelNoBlock)  // KE-19
{
    auto&      source = open(gpu_plus_trace("cudaLaunchKernel", k_noblock_kernel_args));
    const auto d =
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 1));
    ASSERT_TRUE(d.has_value());
    EXPECT_EQ(d->grid_size_x, 4u);
    EXPECT_EQ(d->grid_size_y, 1u);
    EXPECT_EQ(d->grid_size_z, 1u);
    EXPECT_EQ(d->workgroup_size_x, 0u);
    EXPECT_EQ(d->workgroup_size_y, 0u);
    EXPECT_EQ(d->workgroup_size_z, 0u);
}

TEST_F(KinetoSourceDetails, KernelNumberForms)  // KE-20
{
    auto&      source = open(gpu_plus_trace("cudaLaunchKernel", k_forms_kernel_args));
    const auto d =
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 1));
    ASSERT_TRUE(d.has_value());
    EXPECT_EQ(d->grid_size_x, 4u);
    EXPECT_EQ(d->grid_size_y, 16u);
    EXPECT_EQ(d->grid_size_z, 3u);
    EXPECT_EQ(d->workgroup_size_x, 1u);
    EXPECT_EQ(d->workgroup_size_y, 1u);
    EXPECT_EQ(d->workgroup_size_z, 1u);
}

TEST_F(KinetoSourceDetails, KernelNumberRejects)  // KE-21
{
    auto&      source = open(gpu_plus_trace("cudaLaunchKernel", k_badblock_kernel_args));
    const auto d =
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 1));
    ASSERT_TRUE(d.has_value());
    EXPECT_EQ(d->grid_size_x, 2u);
    EXPECT_EQ(d->grid_size_y, 2u);
    EXPECT_EQ(d->grid_size_z, 2u);
    EXPECT_EQ(d->workgroup_size_x, 0u);
    EXPECT_EQ(d->workgroup_size_y, 0u);
    EXPECT_EQ(d->workgroup_size_z, 0u);
}

// Expected red until the fix for D-3 (plan 6): the uint64 product of grid and block
// wraps to 0 today.
TEST_F(KinetoSourceDetails, KernelGridWrap)  // KE-22 (KD-3)
{
    auto&      source = open(gpu_plus_trace("cudaLaunchKernel", k_wrap_kernel_args));
    const auto d =
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 1));
    ASSERT_TRUE(d.has_value());
    EXPECT_GE(d->grid_size_x, 4294967296ull);
}

TEST_F(KinetoSourceDetails, KernelDetailsOfTable)  // KE-23
{
    auto&      source = open(f_table_trace());
    const auto k1 =
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 1));
    const auto k2 =
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 2));
    const auto k3 =
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 3));
    const auto k4 =
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 4));
    ASSERT_TRUE(k1.has_value());
    ASSERT_TRUE(k2.has_value());
    ASSERT_TRUE(k3.has_value());
    ASSERT_TRUE(k4.has_value());

    EXPECT_EQ(k1->name, "kA");
    EXPECT_EQ(k1->grid_size_x, 64u);
    EXPECT_EQ(k1->grid_size_y, 1u);
    EXPECT_EQ(k1->grid_size_z, 1u);
    EXPECT_EQ(k1->workgroup_size_x, 32u);
    EXPECT_EQ(k1->workgroup_size_y, 1u);
    EXPECT_EQ(k1->workgroup_size_z, 1u);
    ASSERT_TRUE(k1->group_segment_size.has_value());
    EXPECT_EQ(*k1->group_segment_size, 16u);
    ASSERT_TRUE(k1->event);
    EXPECT_EQ(k1->event->stack_id, 1u);
    EXPECT_EQ(k1->event->correlation_id, 0u);

    EXPECT_EQ(k2->name, "kB");
    EXPECT_EQ(k2->grid_size_x, 1u);
    EXPECT_EQ(k2->grid_size_y, 1u);
    EXPECT_EQ(k2->grid_size_z, 1u);
    EXPECT_EQ(k2->workgroup_size_x, 1u);
    EXPECT_EQ(k2->workgroup_size_y, 1u);
    EXPECT_EQ(k2->workgroup_size_z, 1u);

    EXPECT_EQ(k3->name, "kA");
    EXPECT_EQ(k3->grid_size_x, 1u);
    EXPECT_EQ(k3->grid_size_y, 1u);
    EXPECT_EQ(k3->grid_size_z, 1u);
    EXPECT_EQ(k3->workgroup_size_x, 1u);
    EXPECT_EQ(k3->workgroup_size_y, 1u);
    EXPECT_EQ(k3->workgroup_size_z, 1u);
    ASSERT_TRUE(k3->event);
    EXPECT_EQ(k3->event->stack_id, 0u);

    EXPECT_EQ(k4->name, "kC");
    EXPECT_EQ(k4->grid_size_x, 64u);
    EXPECT_EQ(k4->grid_size_y, 1u);
    EXPECT_EQ(k4->grid_size_z, 1u);
    EXPECT_EQ(k4->workgroup_size_x, 8u);
    EXPECT_EQ(k4->workgroup_size_y, 1u);
    EXPECT_EQ(k4->workgroup_size_z, 1u);
    ASSERT_TRUE(k4->agent_info);
    EXPECT_EQ(k4->agent_info->id, 2u);
}

TEST_F(KinetoSourceDetails, KernelDetailsNone)  // KE-24
{
    auto& source = open(f_table_trace());
    EXPECT_FALSE(
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, k_absent))
            .has_value());
    EXPECT_FALSE(
        source.kernel_dispatch_details(event(event_type_t::region, 1)).has_value());
    EXPECT_FALSE(
        source.kernel_dispatch_details(event(event_type_t::memory_copy, 1)).has_value());
}

// ---------------------------------------------------------------------------------------
// KE-25 .. KE-28: copy details
//
// An address the file does not give is an empty optional here; the C API shows it as 0.
// ---------------------------------------------------------------------------------------

TEST_F(KinetoSourceDetails, CopyDirections)  // KE-25
{
    auto&      source = open(copy_trace());
    const auto htod   = source.memory_copy_details(event(event_type_t::memory_copy, 1));
    const auto dtoh   = source.memory_copy_details(event(event_type_t::memory_copy, 2));
    const auto dtod   = source.memory_copy_details(event(event_type_t::memory_copy, 3));
    ASSERT_TRUE(htod.has_value());
    ASSERT_TRUE(dtoh.has_value());
    ASSERT_TRUE(dtod.has_value());

    EXPECT_EQ(htod->size, 4096u);
    ASSERT_TRUE(htod->dst_address.has_value());
    EXPECT_EQ(*htod->dst_address, 65536u);
    ASSERT_TRUE(htod->src_address.has_value());
    EXPECT_EQ(*htod->src_address, 32512u);
    ASSERT_TRUE(htod->dst_agent_id);
    EXPECT_EQ(htod->dst_agent_id->id, 1u);
    EXPECT_EQ(htod->dst_agent_id->name, "GPU 0");
    EXPECT_EQ(htod->dst_agent_id->product_name, "G0");
    EXPECT_FALSE(htod->src_agent_id);

    EXPECT_EQ(dtoh->size, 512u);
    ASSERT_TRUE(dtoh->dst_address.has_value());
    EXPECT_EQ(*dtoh->dst_address, 32528u);
    ASSERT_TRUE(dtoh->src_address.has_value());
    EXPECT_EQ(*dtoh->src_address, 65536u);
    ASSERT_TRUE(dtoh->src_agent_id);
    EXPECT_EQ(dtoh->src_agent_id->id, 1u);
    EXPECT_FALSE(dtoh->dst_agent_id);

    EXPECT_EQ(dtod->size, 128u);
    EXPECT_FALSE(dtod->dst_address.has_value());
    EXPECT_FALSE(dtod->src_address.has_value());
    ASSERT_TRUE(dtod->dst_agent_id);
    EXPECT_EQ(dtod->dst_agent_id->id, 1u);
    EXPECT_FALSE(dtod->src_agent_id);
}

TEST_F(KinetoSourceDetails, CopyBadBytes)  // KE-27
{
    auto&      source = open(copy_trace());
    const auto d      = source.memory_copy_details(event(event_type_t::memory_copy, 6));
    ASSERT_TRUE(d.has_value());
    EXPECT_EQ(d->size, 99u);
    EXPECT_FALSE(d->src_address.has_value());
    ASSERT_TRUE(d->dst_agent_id);
    EXPECT_EQ(d->dst_agent_id->id, 1u);
}

TEST_F(KinetoSourceDetails, CopyDetailsNone)  // KE-28
{
    auto& source = open(f_table_trace());
    EXPECT_FALSE(
        source.memory_copy_details(event(event_type_t::memory_copy, 99)).has_value());
    EXPECT_FALSE(
        source.memory_copy_details(event(event_type_t::kernel_dispatch, 1)).has_value());
}

// ---------------------------------------------------------------------------------------
// KE-29 .. KE-33: allocation details
// ---------------------------------------------------------------------------------------

TEST_F(KinetoSourceDetails, AllocKinds)  // KE-29
{
    auto&      source = open(mem_trace(false));
    const auto a1 = source.memory_alloc_details(event(event_type_t::memory_allocate, 1));
    const auto a2 = source.memory_alloc_details(event(event_type_t::memory_allocate, 2));
    const auto a3 = source.memory_alloc_details(event(event_type_t::memory_allocate, 3));
    const auto a4 = source.memory_alloc_details(event(event_type_t::memory_allocate, 4));
    ASSERT_TRUE(a1.has_value());
    ASSERT_TRUE(a2.has_value());
    ASSERT_TRUE(a3.has_value());
    ASSERT_TRUE(a4.has_value());

    EXPECT_EQ(a1->type, "ALLOC");
    EXPECT_EQ(a1->size, 4096u);
    ASSERT_TRUE(a1->address.has_value());
    EXPECT_EQ(*a1->address, 1000u);
    ASSERT_TRUE(a1->agent_info);
    EXPECT_EQ(a1->agent_info->id, 1u);
    EXPECT_EQ(a1->agent_info->product_name, "G0");

    EXPECT_EQ(a2->type, "FREE");
    EXPECT_EQ(a2->size, 4096u);
    ASSERT_TRUE(a2->address.has_value());
    EXPECT_EQ(*a2->address, 1000u);

    EXPECT_EQ(a3->type, "");
    EXPECT_EQ(a3->size, 0u);
    ASSERT_TRUE(a3->address.has_value());
    EXPECT_EQ(*a3->address, 1u);
    ASSERT_TRUE(a3->agent_info);
    EXPECT_EQ(a3->agent_info->id, 1u);

    EXPECT_EQ(a4->type, "ALLOC");
    EXPECT_EQ(a4->size, 8u);
    ASSERT_TRUE(a4->address.has_value());
    EXPECT_EQ(*a4->address, 2u);
    EXPECT_FALSE(a4->agent_info);
}

TEST_F(KinetoSourceDetails, AllocCpuAgent)  // KE-30
{
    auto&      source = open(mem_trace(true));
    const auto d = source.memory_alloc_details(event(event_type_t::memory_allocate, 5));
    ASSERT_TRUE(d.has_value());
    EXPECT_EQ(d->type, "ALLOC");
    EXPECT_EQ(d->size, 16u);
    ASSERT_TRUE(d->address.has_value());
    EXPECT_EQ(*d->address, 3u);
    ASSERT_TRUE(d->agent_info);
    EXPECT_EQ(d->agent_info->id, 2u);
    EXPECT_EQ(d->agent_info->name, "CPU 0");
    EXPECT_EQ(d->agent_info->product_name, "");
}

TEST_F(KinetoSourceDetails, AllocPartial)  // KE-31
{
    auto&      source = open(mem_partial_trace());
    const auto a1 = source.memory_alloc_details(event(event_type_t::memory_allocate, 1));
    const auto a2 = source.memory_alloc_details(event(event_type_t::memory_allocate, 2));
    const auto a3 = source.memory_alloc_details(event(event_type_t::memory_allocate, 3));
    ASSERT_TRUE(a1.has_value());
    ASSERT_TRUE(a2.has_value());
    ASSERT_TRUE(a3.has_value());

    EXPECT_EQ(a1->type, "ALLOC");
    EXPECT_EQ(a1->size, 100u);
    ASSERT_TRUE(a1->address.has_value());
    EXPECT_EQ(*a1->address, 1u);

    EXPECT_EQ(a2->type, "ALLOC");
    EXPECT_EQ(a2->size, 50u);
    ASSERT_TRUE(a2->address.has_value());
    EXPECT_EQ(*a2->address, 2u);

    EXPECT_EQ(a3->type, "FREE");
    EXPECT_EQ(a3->size, 50u);
    ASSERT_TRUE(a3->address.has_value());
    EXPECT_EQ(*a3->address, 2u);

    for(const auto* d : { &a1, &a2, &a3 })
    {
        ASSERT_TRUE((*d)->agent_info);
        EXPECT_EQ((*d)->agent_info->id, 1u);
        EXPECT_EQ((*d)->agent_info->product_name, "");
    }
}

TEST_F(KinetoSourceDetails, AllocDetailsOfTable)  // KE-32
{
    auto&      source = open(f_table_trace());
    const auto a1 = source.memory_alloc_details(event(event_type_t::memory_allocate, 1));
    const auto a2 = source.memory_alloc_details(event(event_type_t::memory_allocate, 2));
    const auto a3 = source.memory_alloc_details(event(event_type_t::memory_allocate, 3));
    ASSERT_TRUE(a1.has_value());
    ASSERT_TRUE(a2.has_value());
    ASSERT_TRUE(a3.has_value());
    ASSERT_TRUE(a1->agent_info);
    ASSERT_TRUE(a2->agent_info);
    ASSERT_TRUE(a3->agent_info);
    EXPECT_EQ(a1->agent_info->id, 1u);
    EXPECT_EQ(a1->agent_info->name, "GPU 0");
    EXPECT_EQ(a1->agent_info->product_name, "G0");
    EXPECT_EQ(a2->agent_info->id, 1u);
    EXPECT_EQ(a2->agent_info->name, "GPU 0");
    EXPECT_EQ(a2->agent_info->product_name, "G0");
    EXPECT_EQ(a3->agent_info->id, 2u);
    EXPECT_EQ(a3->agent_info->name, "GPU 1");
    EXPECT_EQ(a3->agent_info->product_name, "G1");
}

TEST_F(KinetoSourceDetails, AllocDetailsNone)  // KE-33
{
    auto& source = open(f_table_trace());
    EXPECT_FALSE(source.memory_alloc_details(event(event_type_t::memory_allocate, 99))
                     .has_value());
    EXPECT_FALSE(source.memory_alloc_details(event(event_type_t::region, 1)).has_value());
}

// ---------------------------------------------------------------------------------------
// KE-34, KE-35: real files
// ---------------------------------------------------------------------------------------

TEST_F(KinetoSourceDetails, RealG1Details)  // KE-34
{
    {
        auto&      source = open_file("g1_linear_relu.json.gz");
        const auto d =
            source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 1));
        ASSERT_TRUE(d.has_value());
        EXPECT_EQ(d->grid_size_x, 16384u);
        EXPECT_EQ(d->grid_size_y, 1u);
        EXPECT_EQ(d->grid_size_z, 1u);
        EXPECT_EQ(d->workgroup_size_x, 64u);
        EXPECT_EQ(d->workgroup_size_y, 1u);
        EXPECT_EQ(d->workgroup_size_z, 1u);
    }
    auto&      source = open_file("amd_trace.json.gz");
    const auto d      = source.memory_copy_details(event(event_type_t::memory_copy, 1));
    ASSERT_TRUE(d.has_value());
    EXPECT_EQ(d->size, 0u);
    // The copy's kind is not a member of the details; it is in the args text.
    EXPECT_NE(d->extdata.find(R"("kind":"HtoD")"), std::string::npos) << d->extdata;
    ASSERT_TRUE(d->dst_agent_id);
    EXPECT_EQ(d->dst_agent_id->id, 3u);
    EXPECT_FALSE(d->src_agent_id);
}

// Expected red until the fix for D-19 (plan 6): the kernels of this older-writer trace
// carry no grid or block of their own, and the source reads only those.
TEST_F(KinetoSourceDetails, AmdTraceGeometryFromLaunch)  // KE-35 (KD-19)
{
    auto&      source = open_file("amd_trace.json.gz");
    const auto d =
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 1));
    ASSERT_TRUE(d.has_value());
    EXPECT_NE(d->name.find("direct_copy"), std::string::npos) << d->name;
    // The first kernel (correlation 118) is launched by a hipLaunchKernel call with grid
    // [3,1,1] and block [128,1,1]: 3 x 128 = 384 work-items on x.
    EXPECT_EQ(d->grid_size_x, 384u);
    EXPECT_EQ(d->grid_size_y, 1u);
    EXPECT_EQ(d->grid_size_z, 1u);
    EXPECT_EQ(d->workgroup_size_x, 128u);
    EXPECT_EQ(d->workgroup_size_y, 1u);
    EXPECT_EQ(d->workgroup_size_z, 1u);
}

// ---------------------------------------------------------------------------------------
// KE-36 .. KE-40: shared correlations and flow-end args, over F-CORR as a real file
// ---------------------------------------------------------------------------------------

// The (id, type, name) of each event correlated_events returned; the order is not pinned.
std::multiset<std::string>
correlated_set(const rt::timeline_event_list_t& events)
{
    std::multiset<std::string> out;
    for(const auto& e : events)
    {
        out.insert(std::to_string(e.unique_identifier.id) + ":" +
                   std::string{ type_name(e.unique_identifier.type) } + ":" +
                   std::string{ e.display_name });
    }
    return out;
}

using strings_t = std::multiset<std::string>;

TEST_F(KinetoSourceDetails, CorrelatedKernelToKernel)  // KE-36
{
    auto& source =
        open_path(write_text(per_test_dir(), "f_corr.json", json_corr()).string());
    EXPECT_EQ(
        correlated_set(source.correlated_events(event(event_type_t::kernel_dispatch, 1))),
        (strings_t{ "1:region:cudaGraphLaunch", "2:kernel:gB" }));
    EXPECT_EQ(
        correlated_set(source.correlated_events(event(event_type_t::kernel_dispatch, 2))),
        (strings_t{ "1:region:cudaGraphLaunch", "1:kernel:gA" }));
    EXPECT_EQ(correlated_set(source.correlated_events(event(event_type_t::region, 1))),
              (strings_t{ "1:kernel:gA", "2:kernel:gB" }));
}

TEST_F(KinetoSourceDetails, CorrelatedCopyToCopy)  // KE-37
{
    auto& source =
        open_path(write_text(per_test_dir(), "f_corr.json", json_corr()).string());
    EXPECT_EQ(
        correlated_set(source.correlated_events(event(event_type_t::memory_copy, 1))),
        (strings_t{ "2:copy:c2" }));
    EXPECT_EQ(
        correlated_set(source.correlated_events(event(event_type_t::memory_copy, 2))),
        (strings_t{ "1:copy:c1" }));
}

TEST_F(KinetoSourceDetails, CorrelatedAcrossGpuTypesEmpty)  // KE-38
{
    auto& source =
        open_path(write_text(per_test_dir(), "f_corr.json", json_corr()).string());

    // The partners are loaded and share the correlation, so an empty result is the rule
    // and not a missing event.
    const auto kx =
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 3));
    ASSERT_TRUE(kx.has_value());
    EXPECT_EQ(kx->name, "kX");
    const auto cx = source.memory_copy_details(event(event_type_t::memory_copy, 3));
    ASSERT_TRUE(cx.has_value());
    EXPECT_EQ(cx->name, "cX");
    const auto ky =
        source.kernel_dispatch_details(event(event_type_t::kernel_dispatch, 4));
    ASSERT_TRUE(ky.has_value());
    EXPECT_EQ(ky->name, "kY");
    ASSERT_TRUE(
        source.memory_alloc_details(event(event_type_t::memory_allocate, 1)).has_value());

    EXPECT_TRUE(
        source.correlated_events(event(event_type_t::kernel_dispatch, 3)).empty());
    EXPECT_TRUE(source.correlated_events(event(event_type_t::memory_copy, 3)).empty());
    EXPECT_TRUE(
        source.correlated_events(event(event_type_t::kernel_dispatch, 4)).empty());
}

TEST_F(KinetoSourceDetails, CorrelatedFromAllocEmpty)  // KE-39
{
    auto& source =
        open_path(write_text(per_test_dir(), "f_corr.json", json_corr()).string());
    ASSERT_TRUE(
        source.memory_alloc_details(event(event_type_t::memory_allocate, 1)).has_value());
    EXPECT_TRUE(
        source.correlated_events(event(event_type_t::memory_allocate, 1)).empty());
}

TEST_F(KinetoSourceDetails, RegionExtdataFlowArgs)  // KE-40
{
    auto& source =
        open_path(write_text(per_test_dir(), "f_corr.json", json_corr()).string());
    const auto r1 = source.region_details(event(event_type_t::region, 1));
    ASSERT_TRUE(r1.has_value());
    EXPECT_EQ(
        r1->extdata,
        R"({"correlation":11,"flows":[{"category":"fwdbwd","id":21,"end":"start","args":{"note":"x","n":2}}]})");
    const auto r2 = source.region_details(event(event_type_t::region, 2));
    ASSERT_TRUE(r2.has_value());
    EXPECT_EQ(r2->extdata, R"({"flows":[{"category":"fwdbwd","id":21,"end":"finish"}]})");
}

// ---------------------------------------------------------------------------------------
// Binding tests (no plan row): each hand-built fixture above equals what the production
// loader makes of the fixture's JSON.
// ---------------------------------------------------------------------------------------

class KinetoSourceDetailsBinding : public KinetoFixture
{
protected:
    void expect_bound(const std::string&    name,
                      const std::string&    json,
                      const loaded_trace_t& built)
    {
        const auto path   = write_text(per_test_dir(), name + ".json", json);
        const auto loaded = pytorch::load_kineto(path.string(),
                                                 {},
                                                 pytorch::production_file_system(),
                                                 pytorch::production_gzip_codec());
        EXPECT_TRUE(traces_equal(built, loaded)) << name;
    }
};

TEST_F(KinetoSourceDetailsBinding, GpuPlus)
{
    expect_bound("f_gpu_plus",
                 json_gpu_plus(),
                 gpu_plus_trace("cudaLaunchKernel", k_base_kernel_args));
}

TEST_F(KinetoSourceDetailsBinding, GpuExt)
{
    expect_bound("f_gpu_ext",
                 json_gpu_ext(),
                 gpu_plus_trace("hipExtModuleLaunchKernel", k_base_kernel_args));
}

TEST_F(KinetoSourceDetailsBinding, GpuWrap)
{
    expect_bound("f_gpu_wrap",
                 json_gpu_wrap(),
                 gpu_plus_trace("cudaLaunchKernel", k_wrap_kernel_args));
}

TEST_F(KinetoSourceDetailsBinding, GpuNoLaunch)
{
    expect_bound(
        "f_gpu_nolaunch", json_gpu_nolaunch(), gpu_plus_trace("", k_base_kernel_args));
}

TEST_F(KinetoSourceDetailsBinding, GpuNoBlock)
{
    expect_bound("f_gpu_noblock",
                 json_gpu_noblock(),
                 gpu_plus_trace("cudaLaunchKernel", k_noblock_kernel_args));
}

TEST_F(KinetoSourceDetailsBinding, GpuForms)
{
    expect_bound("f_gpu_forms",
                 json_gpu_forms(),
                 gpu_plus_trace("cudaLaunchKernel", k_forms_kernel_args));
}

TEST_F(KinetoSourceDetailsBinding, GpuBadBlock)
{
    expect_bound("f_gpu_badblock",
                 json_gpu_badblock(),
                 gpu_plus_trace("cudaLaunchKernel", k_badblock_kernel_args));
}

TEST_F(KinetoSourceDetailsBinding, Nest)
{
    expect_bound("f_nest", json_nest(), nest_trace());
}

TEST_F(KinetoSourceDetailsBinding, Copy)
{
    expect_bound("f_copy", json_copy(), copy_trace());
}

TEST_F(KinetoSourceDetailsBinding, Flow)
{
    expect_bound("f_flow", json_flow(), flow_trace());
}

TEST_F(KinetoSourceDetailsBinding, Mem4)
{
    expect_bound("f_mem4", json_mem4(), mem_trace(false));
}

TEST_F(KinetoSourceDetailsBinding, MemCpu4)
{
    expect_bound("f_memcpu4", json_memcpu4(), mem_trace(true));
}

TEST_F(KinetoSourceDetailsBinding, MemPartial)
{
    expect_bound("f_mempartial", json_mempartial(), mem_partial_trace());
}

TEST_F(KinetoSourceDetailsBinding, Module)
{
    expect_bound("f_module", json_module(), module_trace());
}

}  // namespace
}  // namespace profiler_hub::test

#endif  // PROFILER_HUB_ENABLE_PYTORCH_KINETO
