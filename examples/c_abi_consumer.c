// SPDX-License-Identifier: Apache-2.0
/* P2-CONTINUE C ABI consumer for Linux ARM64 / RISC-V (linked against staticlib). */
#include "edge_runtime.h"

extern int printf(const char *format, ...);
extern int snprintf(char *buffer, size_t size, const char *format, ...);

static const char *error_text(const EdgeError *error) {
    return error == NULL ? "no error" : edge_error_code(error);
}

int main(int argc, char **argv) {
    const char *root = argc > 1 ? argv[1] : ".";
    char path[512];
    const char *version = edge_runtime_version();
    EdgeError *error = NULL;
    printf("C_ABI version=%s backend=%s device=%s\n", version, edge_runtime_backend_name(),
           edge_runtime_device_name());
    EdgeRuntime *runtime = edge_runtime_new(&error);
    if (runtime == NULL) {
        printf("C_ABI_FAIL runtime: %s\n", error_text(error));
        edge_error_free(error);
        return 1;
    }
    snprintf(path, sizeof(path), "%s/models/tiny_mlp.onnx", root);
    EdgeModel *model = edge_runtime_load_onnx_file(runtime, path, &error);
    if (model == NULL) {
        printf("C_ABI_FAIL load: %s\n", error_text(error));
        edge_error_free(error);
        edge_runtime_free(runtime);
        return 2;
    }
    EdgeSession *session = edge_session_new_ex(runtime, model, 1, 0, 0, &error);
    if (session == NULL) {
        printf("C_ABI_FAIL session: %s\n", error_text(error));
        edge_error_free(error);
        edge_model_free(model);
        edge_runtime_free(runtime);
        return 3;
    }
    uint64_t shape[2] = {1, 4};
    float input[4] = {0.2f, -0.4f, 0.7f, 0.1f};
    if (edge_session_set_input(session, "x", EDGE_DTYPE_F32, shape, 2, (const uint8_t *)input,
                               sizeof(input), &error) != 0) {
        printf("C_ABI_FAIL set_input: %s\n", error_text(error));
        edge_error_free(error);
        edge_session_free(session);
        edge_model_free(model);
        edge_runtime_free(runtime);
        return 4;
    }
    EdgeResult *result = edge_session_run(session, &error);
    if (result == NULL) {
        printf("C_ABI_FAIL run: %s\n", error_text(error));
        edge_error_free(error);
        edge_session_free(session);
        edge_model_free(model);
        edge_runtime_free(runtime);
        return 5;
    }
    const float *output = NULL;
    const uint64_t *output_shape = NULL;
    size_t rank = 0;
    size_t length = 0;
    int code = edge_result_output_f32(result, "y", &output, &output_shape, &rank, &length, &error);
    if (code != 0) {
        printf("C_ABI_FAIL output: %s\n", error_text(error));
        edge_error_free(error);
        edge_result_free(result);
        edge_session_free(session);
        edge_model_free(model);
        edge_runtime_free(runtime);
        return 6;
    }
    const float expected[3] = {0.2624485f, 0.4804634f, 0.2570881f};
    float max_abs = 0.0f;
    float sum = 0.0f;
    size_t index;
    for (index = 0; index < length; ++index) {
        float difference = output[index] - expected[index];
        if (difference < 0.0f) {
            difference = -difference;
        }
        if (difference > max_abs) {
            max_abs = difference;
        }
        sum += output[index];
    }
    int passed = length == 3 && rank == 2 && output_shape[0] == 1 && output_shape[1] == 3 &&
                 max_abs <= 0.0001f && (sum > 0.9999f && sum < 1.0001f);
    printf("C_ABI_OUTPUT shape=%llux%llu len=%zu values=[%.7f,%.7f,%.7f] sum=%.7f max_abs=%.8f "
           "nodes=%zu elapsed_ns=%llu passed=%d\n",
           (unsigned long long)output_shape[0], (unsigned long long)output_shape[1], length,
           length > 0 ? output[0] : 0.0f, length > 1 ? output[1] : 0.0f,
           length > 2 ? output[2] : 0.0f, sum, max_abs, edge_result_nodes_executed(result),
           (unsigned long long)edge_result_elapsed_ns(result), passed);
    edge_result_free(result);
    edge_session_free(session);
    edge_model_free(model);
    edge_runtime_free(runtime);
    return passed ? 0 : 7;
}

