// SPDX-License-Identifier: Apache-2.0
/* P3 dynamic-library C consumer: dlopen + dlsym + full inference lifecycle. */
#include "edge_runtime.h"

extern int printf(const char *format, ...);
extern int snprintf(char *buffer, size_t size, const char *format, ...);
extern void *dlopen(const char *filename, int flags);
extern void *dlsym(void *handle, const char *symbol);
extern char *dlerror(void);
extern int dlclose(void *handle);
#define RTLD_NOW_LOCAL 2
#define RTLD_LOCAL_LOCAL 0

static const char *fail_stage = "init";

static void *need(void *handle, const char *name) {
    fail_stage = name;
    void *pointer = dlsym(handle, name);
    return pointer;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        printf("usage: c-abi-dlopen <libedge_runtime_c.so> [data-dir]\n");
        return 2;
    }
    const char *root = argc > 2 ? argv[2] : ".";
    void *library = dlopen(argv[1], RTLD_NOW_LOCAL | RTLD_LOCAL_LOCAL);
    if (library == NULL) {
        printf("DLOPEN_FAIL %s\n", dlerror());
        return 3;
    }
    typedef const char *(*str_fn)(void);
    typedef uint32_t (*abi_fn)(void);
    typedef int (*simd_fn)(const EdgeSession *);
    typedef EdgeRuntime *(*runtime_new_fn)(EdgeError **);
    typedef void (*runtime_free_fn)(EdgeRuntime *);
    typedef EdgeModel *(*load_fn)(const EdgeRuntime *, const char *, EdgeError **);
    typedef void (*model_free_fn)(EdgeModel *);
    typedef EdgeSession *(*session_new_fn)(const EdgeRuntime *, const EdgeModel *, size_t, size_t, uint32_t, EdgeError **);
    typedef void (*session_free_fn)(EdgeSession *);
    typedef int (*set_input_fn)(EdgeSession *, const char *, uint8_t, const uint64_t *, size_t, const uint8_t *, size_t, EdgeError **);
    typedef EdgeResult *(*run_fn)(EdgeSession *, EdgeError **);
    typedef void (*result_free_fn)(EdgeResult *);
    typedef void (*error_free_fn)(EdgeError *);
    typedef int (*output_f32_fn)(const EdgeResult *, const char *, const float **, const uint64_t **, size_t *, size_t *, EdgeError **);
    typedef size_t (*nodes_fn)(const EdgeResult *);
    typedef int (*memory_fn)(const EdgeSession *, const EdgeResult *, EdgeMemoryReport *, EdgeError **);

    str_fn version = (str_fn)need(library, "edge_runtime_version");
    abi_fn abi_version = (abi_fn)need(library, "edge_abi_version");
    str_fn arch = (str_fn)need(library, "edge_runtime_arch");
    str_fn backend = (str_fn)need(library, "edge_runtime_backend_name");
    str_fn device = (str_fn)need(library, "edge_runtime_device_name");
    simd_fn simd_active = (simd_fn)need(library, "edge_session_simd_active");
    runtime_new_fn runtime_new = (runtime_new_fn)need(library, "edge_runtime_new");
    runtime_free_fn runtime_free = (runtime_free_fn)need(library, "edge_runtime_free");
    load_fn load_model = (load_fn)need(library, "edge_runtime_load_onnx_file");
    model_free_fn model_free = (model_free_fn)need(library, "edge_model_free");
    session_new_fn session_new = (session_new_fn)need(library, "edge_session_new_ex");
    session_free_fn session_free = (session_free_fn)need(library, "edge_session_free");
    set_input_fn set_input = (set_input_fn)need(library, "edge_session_set_input");
    run_fn run = (run_fn)need(library, "edge_session_run");
    result_free_fn result_free = (result_free_fn)need(library, "edge_result_free");
    error_free_fn error_free = (error_free_fn)need(library, "edge_error_free");
    output_f32_fn output_f32 = (output_f32_fn)need(library, "edge_result_output_f32");
    nodes_fn nodes_executed = (nodes_fn)need(library, "edge_result_nodes_executed");
    memory_fn memory_report = (memory_fn)need(library, "edge_session_memory_report");
    if (dlerror() != NULL) {
        printf("DLSYM_FAIL stage=%s\n", fail_stage);
        dlclose(library);
        return 4;
    }
    printf("DLOPEN_OK path=%s version=%s abi=%u arch=%s backend=%s device=%s\n",
           argv[1], version(), abi_version(), arch(), backend(), device());
    if (abi_version() != EDGE_ABI_VERSION) {
        printf("DLOPEN_FAIL abi mismatch\n");
        dlclose(library);
        return 5;
    }
    EdgeError *error = NULL;
    EdgeRuntime *runtime = runtime_new(&error);
    char path[512];
    snprintf(path, sizeof(path), "%s/models/tiny_mlp.onnx", root);
    EdgeModel *model = runtime == NULL ? NULL : load_model(runtime, path, &error);
    EdgeSession *session = model == NULL ? NULL : session_new(runtime, model, 1, 0, 0, &error);
    uint64_t shape[2] = {1, 4};
    float input[4] = {0.2f, -0.4f, 0.7f, 0.1f};
    int set_ok = session == NULL ? -1 : set_input(session, "x", EDGE_DTYPE_F32, shape, 2,
                                                   (const uint8_t *)input, sizeof(input), &error);
    EdgeResult *result = set_ok == 0 ? run(session, &error) : NULL;
    const float *output = NULL;
    const uint64_t *out_shape = NULL;
    size_t rank = 0, length = 0;
    int out_ok = result == NULL ? -1 : output_f32(result, "y", &output, &out_shape, &rank, &length, &error);
    if (runtime == NULL || model == NULL || session == NULL || set_ok != 0 || result == NULL || out_ok != 0) {
        printf("DLOPEN_FAIL lifecycle err=%p\n", (void *)error);
        if (error != NULL) error_free(error);
        if (result != NULL) result_free(result);
        if (session != NULL) session_free(session);
        if (model != NULL) model_free(model);
        if (runtime != NULL) runtime_free(runtime);
        dlclose(library);
        return 6;
    }
    const float expected[3] = {0.2624485f, 0.4804634f, 0.2570881f};
    float max_abs = 0.0f, sum = 0.0f;
    size_t i;
    for (i = 0; i < length; ++i) {
        float diff = output[i] - expected[i];
        if (diff < 0.0f) diff = -diff;
        if (diff > max_abs) max_abs = diff;
        sum += output[i];
    }
    EdgeMemoryReport report;
    int mem_ok = memory_report(session, result, &report, &error);
    int passed = length == 3 && rank == 2 && out_shape[0] == 1 && out_shape[1] == 3 &&
                 max_abs <= 0.0001f && sum > 0.9999f && sum < 1.0001f && mem_ok == 0 &&
                 report.input_bytes == 16 && report.output_bytes == 12;
    printf("DLOPEN_OUTPUT len=%zu values=[%.7f,%.7f,%.7f] sum=%.7f max_abs=%.8f nodes=%zu "
           "simd_active=%d mem_ok=%d model_const=%zu input=%zu output=%zu workspace_peak=%zu "
           "worker_threads=%zu observed_peak=%zu passed=%d\n",
           length, output[0], output[1], output[2], sum, max_abs, nodes_executed(result),
           simd_active(session), mem_ok, report.model_constant_bytes, report.input_bytes,
           report.output_bytes, report.workspace_peak_in_use_bytes, report.worker_threads,
           report.observed_peak_with_worker_stacks_bytes, passed);
    result_free(result);
    session_free(session);
    model_free(model);
    runtime_free(runtime);
    dlclose(library);
    if (!passed) return 7;
    printf("DLOPEN_LIFECYCLE_OK\n");
    return 0;
}

