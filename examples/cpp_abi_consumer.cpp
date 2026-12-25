// SPDX-License-Identifier: Apache-2.0
// P5 glibc C++ consumer: dlopen/dlsym, RAII handle wrappers, STL containers,
// error path (invalid model), valid inference, MemoryReport, clean teardown.
#include <dlfcn.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "edge_runtime.h"

namespace {
template <typename T, typename FreeFn>
struct Handle {
    T *pointer = nullptr;
    FreeFn free_fn = nullptr;
    Handle() = default;
    Handle(T *value, FreeFn function) : pointer(value), free_fn(function) {}
    ~Handle() {
        if (pointer != nullptr && free_fn != nullptr) {
            free_fn(pointer);
        }
    }
    Handle(const Handle &) = delete;
    Handle &operator=(const Handle &) = delete;
    Handle(Handle &&other) noexcept : pointer(other.pointer), free_fn(other.free_fn) {
        other.pointer = nullptr;
    }
    Handle &operator=(Handle &&other) noexcept {
        if (this != &other) {
            if (pointer != nullptr && free_fn != nullptr) free_fn(pointer);
            pointer = other.pointer;
            free_fn = other.free_fn;
            other.pointer = nullptr;
        }
        return *this;
    }
    explicit operator bool() const { return pointer != nullptr; }
};
}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::cerr << "usage: cpp_abi_consumer <libedge_runtime_c.so.4> <data-root>\n";
        return 2;
    }
    const std::string library_path = argv[1];
    const std::string root = argv[2];
    void *library = dlopen(library_path.c_str(), RTLD_NOW);
    if (library == nullptr) {
        std::cerr << "DLOPEN_FAIL " << dlerror() << "\n";
        return 3;
    }
    auto symbol = [&](const char *name) {
        void *value = dlsym(library, name);
        if (value == nullptr) {
            std::cerr << "DLSYM_FAIL " << name << ": " << dlerror() << "\n";
            std::exit(4);
        }
        return value;
    };
    using RuntimeNew = EdgeRuntime *(*)(EdgeError **);
    using LoadModel = EdgeModel *(*)(const EdgeRuntime *, const char *, EdgeError **);
    using SessionNew = EdgeSession *(*)(const EdgeRuntime *, const EdgeModel *, size_t, size_t, int, EdgeError **);
    using SetInput = int (*)(EdgeSession *, const char *, uint8_t, const uint64_t *, size_t, const uint8_t *,
                             size_t, EdgeError **);
    using SessionRun = EdgeResult *(*)(EdgeSession *, EdgeError **);
    using OutputF32 = int (*)(const EdgeResult *, const char *, const float **, const uint64_t **, size_t *,
                              size_t *, EdgeError **);
    using MemoryReportFn = int (*)(const EdgeSession *, const EdgeResult *, EdgeMemoryReport *, EdgeError **);
    auto abi_version = reinterpret_cast<uint32_t (*)()>(symbol("edge_abi_version"));
    auto runtime_version = reinterpret_cast<const char *(*)()>(symbol("edge_runtime_version"));
    auto runtime_arch = reinterpret_cast<const char *(*)()>(symbol("edge_runtime_arch"));
    auto runtime_new = reinterpret_cast<RuntimeNew>(symbol("edge_runtime_new"));
    auto load_onnx_file = reinterpret_cast<LoadModel>(symbol("edge_runtime_load_onnx_file"));
    auto session_new_ex = reinterpret_cast<SessionNew>(symbol("edge_session_new_ex"));
    auto set_input = reinterpret_cast<SetInput>(symbol("edge_session_set_input"));
    auto session_run = reinterpret_cast<SessionRun>(symbol("edge_session_run"));
    auto output_f32 = reinterpret_cast<OutputF32>(symbol("edge_result_output_f32"));
    auto memory_report = reinterpret_cast<MemoryReportFn>(symbol("edge_session_memory_report"));
    auto error_code = reinterpret_cast<const char *(*)(const EdgeError *)>(symbol("edge_error_code"));
    auto error_message = reinterpret_cast<const char *(*)(const EdgeError *)>(symbol("edge_error_message"));
    auto runtime_free = reinterpret_cast<void (*)(EdgeRuntime *)>(symbol("edge_runtime_free"));
    auto model_free = reinterpret_cast<void (*)(EdgeModel *)>(symbol("edge_model_free"));
    auto session_free = reinterpret_cast<void (*)(EdgeSession *)>(symbol("edge_session_free"));
    auto result_free = reinterpret_cast<void (*)(EdgeResult *)>(symbol("edge_result_free"));
    auto error_free = reinterpret_cast<void (*)(EdgeError *)>(symbol("edge_error_free"));

    std::cout << "CPP_ABI version=" << runtime_version() << " abi=" << abi_version()
              << " arch=" << runtime_arch() << "\n";
    if (abi_version() != EDGE_ABI_VERSION) {
        std::cerr << "ABI_MISMATCH header=" << EDGE_ABI_VERSION << " library=" << abi_version() << "\n";
        dlclose(library);
        return 5;
    }

    EdgeError *raw_error = nullptr;
    using RuntimeHandle = Handle<EdgeRuntime, decltype(runtime_free)>;
    using ErrorHandle = Handle<EdgeError, decltype(error_free)>;
    using ModelHandle = Handle<EdgeModel, decltype(model_free)>;
    using SessionHandle = Handle<EdgeSession, decltype(session_free)>;
    using ResultHandle = Handle<EdgeResult, decltype(result_free)>;
    RuntimeHandle runtime(runtime_new(&raw_error), runtime_free);
    if (!runtime) {
        std::cerr << "RUNTIME_NEW_FAIL " << (raw_error ? error_message(raw_error) : "null") << "\n";
        return 6;
    }

    // Error path: missing model must fail safely and leave the runtime usable.
    const std::string bad_path = root + "/models/does-not-exist.onnx";
    {
        ErrorHandle error(raw_error, error_free);
        raw_error = nullptr;
        ModelHandle invalid(load_onnx_file(runtime.pointer, bad_path.c_str(), &raw_error), model_free);
        if (invalid) {
            std::cerr << "EXPECTED_MODEL_LOAD_FAILURE_MISSING\n";
            dlclose(library);
            return 7;
        }
        ErrorHandle load_error(raw_error, error_free);
        raw_error = nullptr;
        if (!load_error) {
            std::cerr << "EXPECTED_EDGE_ERROR_MISSING\n";
            dlclose(library);
            return 8;
        }
        std::string bad_code = error_code(load_error.pointer);
        std::string bad_message = error_message(load_error.pointer);
        std::cout << "CPP_ERROR_PATH code=" << bad_code << " message=" << bad_message << "\n";
    }

    const std::string model_path = root + "/models/tiny_mlp.onnx";
    ModelHandle model(load_onnx_file(runtime.pointer, model_path.c_str(), &raw_error), model_free);
    if (!model) {
        std::cerr << "MODEL_LOAD_FAIL " << (raw_error ? error_message(raw_error) : "null") << "\n";
        dlclose(library);
        return 9;
    }
    SessionHandle session(session_new_ex(runtime.pointer, model.pointer, 1, 0, 0, &raw_error), session_free);
    if (!session) {
        std::cerr << "SESSION_NEW_FAIL " << (raw_error ? error_message(raw_error) : "null") << "\n";
        dlclose(library);
        return 10;
    }
    std::vector<float> input = {0.2f, -0.4f, 0.7f, 0.1f};
    const uint64_t shape[2] = {1, 4};
    if (set_input(session.pointer, "x", 1, shape, 2, reinterpret_cast<const uint8_t *>(input.data()),
                  input.size() * sizeof(float), &raw_error) != 0) {
        std::cerr << "SET_INPUT_FAIL " << (raw_error ? error_message(raw_error) : "null") << "\n";
        dlclose(library);
        return 11;
    }
    ResultHandle result(session_run(session.pointer, &raw_error), result_free);
    if (!result) {
        std::cerr << "RUN_FAIL " << (raw_error ? error_message(raw_error) : "null") << "\n";
        dlclose(library);
        return 12;
    }
    const float *data = nullptr;
    const uint64_t *out_shape = nullptr;
    size_t rank = 0, length = 0;
    if (output_f32(result.pointer, "y", &data, &out_shape, &rank, &length, &raw_error) != 0) {
        std::cerr << "OUTPUT_FAIL " << (raw_error ? error_message(raw_error) : "null") << "\n";
        dlclose(library);
        return 13;
    }
    std::vector<float> output(data, data + length);
    double sum = 0.0;
    for (float value : output) sum += static_cast<double>(value);
    const std::vector<float> expected = {0.2624485f, 0.4804634f, 0.2570881f};
    float max_abs = 0.0f;
    for (size_t index = 0; index < output.size() && index < expected.size(); ++index) {
        float diff = output[index] - expected[index];
        if (diff < 0) diff = -diff;
        if (diff > max_abs) max_abs = diff;
    }
    EdgeMemoryReport report{};
    const int mem_code = memory_report(session.pointer, result.pointer, &report, &raw_error);
    const bool passed = output.size() == 3 && sum > 0.999 && sum < 1.001 && max_abs < 1e-4 && mem_code == 0 &&
                        report.observed_peak_with_worker_stacks_bytes == 424;
    std::cout << "CPP_OUTPUT len=" << output.size() << " sum=" << sum << " max_abs=" << max_abs
              << " mem_code=" << mem_code << " model_const=" << report.model_constant_bytes
              << " workspace_peak=" << report.workspace_peak_in_use_bytes
              << " observed_peak=" << report.observed_peak_with_worker_stacks_bytes << "\n";
    std::cout << "CPP_LIFECYCLE_OK passed=" << (passed ? 1 : 0) << "\n";
    // Explicit reverse-order teardown, then dlclose while the library is still loaded.
    // Nulling the handles prevents the RAII destructors from double-freeing.
    result_free(result.pointer);
    result.pointer = nullptr;
    session_free(session.pointer);
    session.pointer = nullptr;
    model_free(model.pointer);
    model.pointer = nullptr;
    runtime_free(runtime.pointer);
    runtime.pointer = nullptr;
    dlclose(library);
    return passed ? 0 : 14;
}
