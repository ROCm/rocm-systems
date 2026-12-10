import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class GinDispatchContractTest(unittest.TestCase):
    def test_all_compiled_backend_masks_preserve_valid_dispatch(self):
        compiler = next((path for name in ("clang++", "clang++-21", "clang++-18")
                         if (path := shutil.which(name))), None)
        if compiler is None:
            self.skipTest("Clang is required for the device compiler's assume builtin")
        include = Path(__file__).resolve().parents[4] / "src/include/nccl_device"
        header = (include / "gin/gin_device_common.h").read_text()
        dispatch = header.rsplit("#ifdef __CUDACC__", 1)[1].rsplit("\n#endif", 2)[0]
        backend_enum = re.search(
            r"typedef enum \{.*?\} ncclNetDeviceType;",
            (include / "net_device.h").read_text(), re.DOTALL
        ).group()
        preamble = """
#include <cassert>
#include <type_traits>
#define NCCL_DEVICE_INLINE inline
#define __popc __builtin_popcount
ENUM
struct ncclGinCtx { unsigned backendMask; ncclNetDeviceType backend; };
template <unsigned mask> struct ncclGinCtx_M : ncclGinCtx {};
struct Argument {
  int calls = 0;
  int expected = 0;
  Argument() = default;
  Argument(const Argument&) = delete;
};
template <ncclNetDeviceType backend> struct Value {
  static int call(ncclGinCtx, Argument& argument) {
    ++argument.calls;
    assert(backend == argument.expected);
    return backend;
  }
};
template <ncclNetDeviceType backend> struct Reference {
  static Argument& call(ncclGinCtx, Argument& argument) {
    ++argument.calls;
    assert(backend == argument.expected);
    return argument;
  }
};
template <ncclNetDeviceType backend> struct ConstReference {
  static const Argument& call(ncclGinCtx, const Argument& argument) {
    assert(backend == argument.expected);
    return argument;
  }
};
template <ncclNetDeviceType backend> struct Forward {
  static void call(ncclGinCtx, Argument& left, const Argument& constant, Argument&& right) {
    assert(backend == left.expected && &left == &constant && &left == &right);
    ++left.calls;
  }
};
""".replace("ENUM", backend_enum)
        chunks = [preamble]
        names = ("PROXY", "GDAKI", "GPI", "EFA_GDA", "ROCSHMEM_GDA", "ANVIL_SDMA")
        for configuration in range(64):
            mask = configuration << 2
            chunks.append(f"namespace configuration_{configuration} {{\n")
            chunks.append("#undef NCCL_GIN_BACKEND_MASK_ALL\n")
            chunks.append(f"#define NCCL_GIN_BACKEND_MASK_ALL {mask}u\n")
            for index, name in enumerate(names):
                chunks.append(f"#undef NCCL_GIN_{name}_ENABLE\n")
                chunks.append(f"#define NCCL_GIN_{name}_ENABLE {(configuration >> index) & 1}\n")
            chunks.append(dispatch)
            if mask == 0:
                chunks.append("""
static_assert(std::is_same<decltype(ncclGinCallImpl<Value>(0, {}, *static_cast<Argument*>(nullptr))),
                           void>::value, "all-disabled dispatch must still compile");
void run() {}
""")
            else:
                chunks.append("""
template <typename Context> void check(Context context, unsigned expected) {
  Argument argument;
  argument.expected = expected;
  assert(ncclGinCall<Value>(context, argument) == static_cast<int>(expected));
  static_assert(std::is_same<decltype(ncclGinCall<Reference>(context, argument)), Argument&>::value, "reference");
  assert(&ncclGinCall<Reference>(context, argument) == &argument);
  const Argument& constant = argument;
  static_assert(std::is_same<decltype(ncclGinCall<ConstReference>(context, constant)), const Argument&>::value,
                "const reference");
  assert(&ncclGinCall<ConstReference>(context, constant) == &argument);
  ncclGinCall<Forward>(context, argument, constant, static_cast<Argument&&>(argument));
  assert(argument.calls == 3);
}
void run() {
  for (unsigned raw = 1; raw < 256; ++raw) {
    for (unsigned extra : {0u, 1u << 31}) {
      unsigned mask = raw | extra;
      for (unsigned backend = 0; backend < 8; ++backend) {
        bool singleton = (mask & (mask - 1)) == 0;
        unsigned selected = singleton ? __builtin_ctz(mask) : backend;
        if ((mask & NCCL_GIN_BACKEND_MASK_ALL & (1u << selected)) == 0) continue;
        check(ncclGinCtx{mask, static_cast<ncclNetDeviceType>(backend)}, selected);
      }
    }
  }
  for (unsigned backend = 0; backend < 8; ++backend) {
    if (!(NCCL_GIN_BACKEND_MASK_ALL & (1u << backend))) continue;
    ncclGinCtx_M<NCCL_GIN_BACKEND_MASK_ALL> context{};
    context.backend = static_cast<ncclNetDeviceType>(backend);
    check(context, backend);
  }
}
""")
            chunks.append("}\n")
        chunks.append("int main() {\n")
        chunks.extend(f"configuration_{configuration}::run();\n" for configuration in range(64))
        chunks.append("}\n")
        source = "#include <initializer_list>\n" + "".join(chunks)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            probe = root / "dispatch.cpp"
            probe.write_text(source)
            for standard in ("c++14", "c++17"):
                with self.subTest(standard=standard):
                    binary = root / standard
                    compile_result = subprocess.run(
                        [compiler, f"-std={standard}", "-O2", "-Wall", "-Wextra", "-Werror",
                         "-Wno-c++17-extensions", "-Wno-unused-parameter", "-fsanitize=address,undefined",
                         str(probe), "-o", str(binary)], capture_output=True, text=True)
                    self.assertEqual(compile_result.returncode, 0, compile_result.stderr)
                    subprocess.run([str(binary)], check=True, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
