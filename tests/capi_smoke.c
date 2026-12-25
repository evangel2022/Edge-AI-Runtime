// SPDX-License-Identifier: Apache-2.0
#include "edge_runtime.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int report_error(const EdgeError *error, const char *where) {
    if (error == NULL) {
        fprintf(stderr, "%s failed without an error object\n", where);
        return 1;
    }
    fprintf(stderr, "%s failed [%s]: %s\n", where, edge_error_code(error),
            edge_error_message(error));
    return 1;
}

int main(int argc, char **argv) {
    const char *model_path = argc > 1 ? argv[1] : "models/tiny_mlp.onnx";
    EdgeError *error = NULL;
    EdgeRuntime *runtime = NULL;
    EdgeModel *model = NULL;
    EdgeSession *session = NULL;
    EdgeResult *result = NULL;
    int exit_code = 1;
    const float input[4] = {0.2f, -0.4f, 0.7f, 0.1f};
    const uint64_t input_shape[2] = {1, 4};
    const float *data = NULL;
    const uint64_t *output_shape = NULL;
    size_t rank = 0;
    size_t length = 0;
    double sum = 0.0;
    size_t index;

    printf("C API %s backend=%s device=%s\n", edge_runtime_version(),
           edge_runtime_backend_name(), edge_runtime_device_name());
    runtime = edge_runtime_new(&error);
    if (runtime == NULL) {
        report_error(error, "edge_runtime_new");
        goto cleanup;
    }
    model = edge_runtime_load_onnx_file(runtime, model_path, &error);
    if (model == NULL) {
        report_error(error, "edge_runtime_load_onnx_file");
        goto cleanup;
    }
    session = edge_session_new(runtime, model, 1, 0, &error);
    if (session == NULL) {
        report_error(error, "edge_session_new");
        goto cleanup;
    }
    if (edge_session_set_input(session, "x", EDGE_DTYPE_F32, input_shape, 2,
                               (const uint8_t *)input, sizeof(input), &error) != 0) {
        report_error(error, "edge_session_set_input");
        goto cleanup;
    }
    result = edge_session_run(session, &error);
    if (result == NULL) {
        report_error(error, "edge_session_run");
        goto cleanup;
    }
    if (edge_result_output_f32(result, "y", &data, &output_shape, &rank, &length,
                               &error) != 0) {
        report_error(error, "edge_result_output_f32");
        goto cleanup;
    }
    if (rank != 2 || output_shape[0] != 1 || output_shape[1] != 3 || length != 3) {
        fprintf(stderr, "unexpected output metadata: rank=%zu len=%zu\n", rank, length);
        goto cleanup;
    }
    for (index = 0; index < length; ++index) {
        sum += (double)data[index];
    }
    printf("inference: nodes=%zu elapsed_ns=%llu output=[%.7f, %.7f, %.7f] sum=%.7f\n",
           edge_result_nodes_executed(result),
           (unsigned long long)edge_result_elapsed_ns(result), data[0], data[1],
           data[2], sum);
    if (edge_result_nodes_executed(result) != 6 ||
        edge_result_elapsed_ns(result) == 0 ||
        edge_result_workspace_peak_bytes(result) == 0 ||
        !(fabs(sum - 1.0) < 1e-5)) {
        fprintf(stderr, "runtime output/statistics failed sanity checks\n");
        goto cleanup;
    }
    exit_code = 0;

cleanup:
    if (error != NULL) {
        edge_error_free(error);
    }
    if (result != NULL) {
        edge_result_free(result);
    }
    if (session != NULL) {
        edge_session_free(session);
    }
    if (model != NULL) {
        edge_model_free(model);
    }
    if (runtime != NULL) {
        edge_runtime_free(runtime);
    }
    return exit_code;
}

