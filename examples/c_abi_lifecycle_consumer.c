// SPDX-License-Identifier: Apache-2.0
/* P6 ABI 5 lifecycle example: double free, stale handle use, recovery, live count.
 * Build against edge_runtime.h (ABI 5) and libedge_runtime_c.so.5 / import lib.
 * Usage: c-abi-lifecycle <lib-path-or-ignored-for-static> <data-root>
 * The dynamic build takes the .so path; the static build ignores argv[1] and
 * uses the linked library. For dlopen we reuse c_abi_dlopen_consumer instead. */
#include "edge_runtime.h"

extern int printf(const char *format, ...);
extern int snprintf(char *buffer, unsigned long size, const char *format, ...);
extern int strcmp(const char *left, const char *right);
extern char *strstr(const char *haystack, const char *needle);

int main(int argc, char **argv) {
    if (argc < 3) {
        printf("usage: c-abi-lifecycle <library-or-ignored> <data-root>\n");
        return 2;
    }
    const char *root = argv[2];
    char model_path[1024];
    snprintf(model_path, sizeof(model_path), "%s/models/tiny_mlp.onnx", root);
    EdgeError *error = NULL;
    EdgeRuntime *runtime = edge_runtime_new(&error);
    if (!runtime) { printf("runtime_new failed\n"); return 3; }
    EdgeModel *model = edge_runtime_load_onnx_file(runtime, model_path, &error);
    if (!model) { printf("load failed\n"); edge_runtime_free(runtime); return 4; }
    EdgeSession *session = edge_session_new_ex(runtime, model, 1, 0, 0, &error);
    if (!session) { printf("session failed\n"); edge_model_free(model); edge_runtime_free(runtime); return 5; }
    const float input[4] = {0.2f, -0.4f, 0.7f, 0.1f};
    const uint64_t shape[2] = {1, 4};
    if (edge_session_set_input(session, "x", 1, shape, 2, (const uint8_t *)input, sizeof(input), &error) != 0) {
        printf("set_input failed\n"); return 6;
    }
    EdgeResult *result = edge_session_run(session, &error);
    if (!result) { printf("run failed\n"); return 7; }
    const float *data = NULL; const uint64_t *out_shape = NULL; size_t rank = 0, len = 0;
    int rc = edge_result_output_f32(result, "y", &data, &out_shape, &rank, &len, &error);
    float sum = 0.0f;
    if (rc == 0) for (size_t i = 0; i < len; ++i) sum += data[i];
    printf("LIFECYCLE_OK abi=%u version=%s len=%zu sum=%.7f\n", edge_abi_version(), edge_runtime_version(), len, sum);

    /* Idempotent frees (second free must be a no-op, never a second free). */
    edge_result_free(result);
    edge_result_free(result);
    edge_session_free(session);
    edge_session_free(session);
    edge_model_free(model);
    edge_model_free(model);
    edge_runtime_free(runtime);
    edge_runtime_free(runtime);

    /* Stale session and result handles must fail deterministically, no crash. */
    error = NULL;
    EdgeResult *stale_result = edge_session_run(session, &error);
    int stale_result_null = (stale_result == NULL);
    char stale_code[64] = "NONE";
    char stale_message[256] = "NONE";
    if (error != NULL) {
        const char *code = edge_error_code(error);
        const char *message = edge_error_message(error);
        if (code != NULL) snprintf(stale_code, sizeof(stale_code), "%s", code);
        if (message != NULL) snprintf(stale_message, sizeof(stale_message), "%s", message);
        edge_error_free(error);
        edge_error_free(error); /* double free error handle */
    } else {
        edge_result_free(stale_result);
    }
    int stale_simd = edge_session_simd_active(session);
    size_t stale_outputs = edge_result_output_count(result);
    size_t live_after_cleanup = edge_live_handle_count();
    int passed = stale_result_null && strcmp(stale_code, "INVALID_ARGUMENT") == 0 &&
                 strstr(stale_message, "invalid") != NULL && stale_simd == -1 &&
                 stale_outputs == 0 && live_after_cleanup == 0;
    printf("LIFECYCLE_STALE result_null=%d code=%s simd=%d outputs=%zu live_handles=%zu\n",
           stale_result_null, stale_code, stale_simd, stale_outputs, live_after_cleanup);
    printf("LIFECYCLE_SAFE passed=%d\n", passed);
    return passed ? 0 : 8;
}
