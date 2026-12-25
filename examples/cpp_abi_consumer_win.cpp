// SPDX-License-Identifier: Apache-2.0
// C++17 consumer for Windows: links the ABI 5 import library (no dlopen).
// Build (Developer Command Prompt, from the extracted source tree):
//   cl /nologo /W4 /EHsc /Iinclude examples\cpp_abi_consumer_win.cpp edge_runtime_c.dll.lib /Fe:cpp_abi_consumer_win.exe
// Run (edge_runtime_c.dll beside the exe; data root as argv[1], containing models/tiny_mlp.onnx):
//   cpp_abi_consumer_win.exe .\models
#include "edge_runtime.h"

#include <cstdio>
#include <string>

namespace {
void printError(const char *where, EdgeError *err) {
    if (err) {
        std::fprintf(stderr, "%s: %s: %s\n", where, edge_error_code(err), edge_error_message(err));
    } else {
        std::fprintf(stderr, "%s: unknown error\n", where);
    }
}
} // namespace

int main(int argc, char **argv) {
    const std::string dataRoot = argc > 1 ? argv[1] : ".";
    EdgeError *err = nullptr;
    EdgeRuntime *runtime = edge_runtime_new(&err);
    if (!runtime) { printError("runtime", err); edge_error_free(err); return 1; }

    std::printf("C++ ABI consumer: runtime %s abi=%u arch=%s backend=%s device=%s\n",
                edge_runtime_version(), edge_abi_version(), edge_runtime_arch(),
                edge_runtime_backend_name(), edge_runtime_device_name());

    const std::string modelPath = dataRoot + "/models/tiny_mlp.onnx";
    EdgeModel *model = edge_runtime_load_onnx_file(runtime, modelPath.c_str(), &err);
    if (!model) { printError("load_onnx_file", err); edge_error_free(err); edge_runtime_free(runtime); return 2; }

    // Signature: runtime, model, threads, workspace_limit_bytes, simd_mode (0 auto, 1 scalar), out_error.
    EdgeSession *session = edge_session_new_ex(runtime, model, 1, 0, 0, &err);
    if (!session) {
        printError("session_new_ex", err); edge_error_free(err);
        edge_model_free(model); edge_runtime_free(runtime); return 3;
    }

    // Runtime may be freed before sessions finish.
    edge_runtime_free(runtime);

    const uint64_t shape[2] = {1, 4};
    const float input[4] = {0.2f, -0.4f, 0.7f, 0.1f};
    if (edge_session_set_input(session, "x", EDGE_DTYPE_F32, shape, 2,
                               reinterpret_cast<const uint8_t *>(input), sizeof(input), &err) != 0) {
        printError("set_input", err); edge_error_free(err);
        edge_session_free(session); edge_model_free(model); return 4;
    }

    EdgeResult *result = edge_session_run(session, &err);
    if (!result) {
        printError("run", err); edge_error_free(err);
        edge_session_free(session); edge_model_free(model); return 5;
    }

    const size_t outputs = edge_result_output_count(result);
    std::printf("outputs=%zu\n", outputs);
    for (size_t i = 0; i < outputs; ++i) {
        const char *name = nullptr;
        size_t nameLen = 0;
        if (edge_result_output_name(result, i, &name, &nameLen, &err) != 0) {
            printError("output_name", err); edge_error_free(err); break;
        }
        const float *data = nullptr;
        const uint64_t *outShape = nullptr;
        size_t rank = 0, len = 0;
        if (edge_result_output_f32(result, name, &data, &outShape, &rank, &len, &err) != 0) {
            // Not every output is F32; print name and stop this output.
            edge_error_free(err); err = nullptr;
            std::printf("output[%zu]=%s (non-F32 or unavailable)\n", i, name ? name : "?");
            continue;
        }
        std::printf("output[%zu]=%s count=%zu", i, name ? name : "?", len);
        for (size_t j = 0; j < len; ++j) std::printf(" %.6f", data[j]);
        std::printf("\n");
    }
    edge_result_free(result);

    // ABI 5 free functions are idempotent on stale/double-free tokens.
    edge_session_free(session);
    edge_session_free(session);
    edge_model_free(model);
    const size_t live = edge_live_handle_count();
    std::printf("C++_ABI_CONSUMER_OK live_handles=%zu\n", live);
    return live == 0 ? 0 : 6;
}
