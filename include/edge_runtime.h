// SPDX-License-Identifier: Apache-2.0
/*
 * Edge AI Runtime C API 0.7 (ABI generation 5; source-compatible with the
 * 0.1-0.6 function signatures; handles are now registered opaque tokens)
 *
 * Link against edge_runtime_c.dll.lib (MSVC), libedge_runtime_c.so, or load the
 * shared library with dlopen/LoadLibrary and resolve the exported symbols.
 * All returned buffers are borrowed from their owning handle.
 */
#ifndef EDGE_RUNTIME_H
#define EDGE_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EdgeRuntime EdgeRuntime;
typedef struct EdgeModel EdgeModel;
typedef struct EdgeSession EdgeSession;
typedef struct EdgeResult EdgeResult;
typedef struct EdgeError EdgeError;

/* Values accepted by edge_session_set_input's dtype_code. */
enum EdgeDTypeCode {
    EDGE_DTYPE_F32 = 1,
    EDGE_DTYPE_I32 = 2,
    EDGE_DTYPE_I64 = 3,
    EDGE_DTYPE_U8 = 4
};

/* P1 SIMD selection for edge_session_new_ex. */
enum EdgeSimdMode {
    EDGE_SIMD_AUTO = 0,
    EDGE_SIMD_SCALAR = 1
};

/* P6 ABI generation 5. Runtime version 0.9.0. All function signatures are
 * unchanged, but handles are now unique registered tokens checked against a
 * process-wide table instead of raw pointers (never dereferenced). This fixes
 * double free, stale/dangling handle and free-vs-inflight races. Linux shared
 * libraries use SONAME/SOVERSION libedge_runtime_c.so.5; a legacy ABI 4
 * libedge_runtime_c.so.4 is kept for pre-0.7 binaries. */
#define EDGE_ABI_VERSION 5u

/* P6 lifecycle/concurrency contract (ABI 5):
 * - Runtime/model/session/result/error values are opaque tokens, not addresses.
 *   Never dereference them, never fabricate them.
 * - Free functions are idempotent and safe on NULL/stale/unknown handles.
 *   Calls using a stale/unknown/wrong-type handle fail deterministically
 *   (NULL/-1/0 or error INVALID_ARGUMENT); error_code/message on an invalid
 *   non-null error token return static "INVALID_HANDLE" strings.
 * - edge_session_free removes the handle immediately, closes the session and
 *   waits for an in-flight same-session call to finish before returning;
 *   resources are released when the last in-flight reference drops. Calls that
 *   already obtained the handle before free may complete. Freeing is safe on
 *   null/stale/double-free handles.
 * - Same-session concurrent API calls are rejected deterministically:
 *   run/set_input return EXECUTION_ERROR "session is busy..."; simd_active and
 *   memory_report return -1; clear_inputs is a no-op. Use one session per
 *   thread for parallel inference; independent sessions run in parallel.
 * - Freeing a result invalidates output pointers previously returned from it;
 *   do not use those pointers after edge_result_free. Error/message/output
 *   pointers stay valid only while their owning handle is alive.
 * - edge_live_handle_count() returns the total number of registered handles
 *   (diagnostics/leak checks). */

/* P3 categorized memory report (see docs/p3 or MEMORY_OPTIMIZATION_REPORT.md). */
typedef struct EdgeMemoryReport {
    size_t model_constant_bytes;
    size_t input_bytes;
    size_t output_bytes;
    size_t workspace_peak_in_use_bytes;
    size_t workspace_reserved_bytes;
    size_t workspace_configured_limit_bytes;
    size_t worker_threads;
    size_t estimated_worker_stack_bytes;
    size_t observed_peak_with_worker_stacks_bytes;
} EdgeMemoryReport;

const char *edge_runtime_version(void);
const char *edge_runtime_backend_name(void);
const char *edge_runtime_device_name(void);
uint32_t edge_abi_version(void);
const char *edge_runtime_arch(void);

/* Every fallible function returns NULL or -1 on failure and, when out_error is
 * non-null, writes a new error handle that the caller must free. */
EdgeRuntime *edge_runtime_new(EdgeError **out_error);
void edge_runtime_free(EdgeRuntime *runtime);
EdgeModel *edge_runtime_load_onnx_file(const EdgeRuntime *runtime, const char *path,
                                       EdgeError **out_error);
EdgeModel *edge_runtime_load_onnx_bytes(const EdgeRuntime *runtime, const uint8_t *data,
                                        size_t data_len, EdgeError **out_error);
void edge_model_free(EdgeModel *model);

EdgeSession *edge_session_new(const EdgeRuntime *runtime, const EdgeModel *model,
                              size_t threads, size_t workspace_limit_bytes,
                              EdgeError **out_error);
/* P1 extension: same as edge_session_new plus explicit SIMD mode. */
EdgeSession *edge_session_new_ex(const EdgeRuntime *runtime, const EdgeModel *model,
                                 size_t threads, size_t workspace_limit_bytes,
                                 uint32_t simd_mode, EdgeError **out_error);
void edge_session_free(EdgeSession *session);

/* dtype_code is an EdgeDTypeCode. shape has rank u64 entries; data contains
 * shape product * element size little-endian bytes. Passing zero bytes with a
 * zero-element shape is valid (the data pointer may be NULL). Replaces an
 * existing pending input with the same name. Returns 0 on success, -1 on error. */
int edge_session_set_input(EdgeSession *session, const char *name, uint8_t dtype_code,
                           const uint64_t *shape, size_t rank, const uint8_t *data,
                           size_t data_len, EdgeError **out_error);
void edge_session_clear_inputs(EdgeSession *session);
EdgeResult *edge_session_run(EdgeSession *session, EdgeError **out_error);
int edge_session_simd_active(const EdgeSession *session);
int edge_session_memory_report(const EdgeSession *session, const EdgeResult *result,
                               EdgeMemoryReport *out_report, EdgeError **out_error);
size_t edge_live_handle_count(void);

void edge_error_free(EdgeError *error);
const char *edge_error_code(const EdgeError *error);
const char *edge_error_message(const EdgeError *error);

void edge_result_free(EdgeResult *result);
size_t edge_result_output_count(const EdgeResult *result);
int edge_result_output_name(const EdgeResult *result, size_t index, const char **out_name,
                            size_t *out_name_len, EdgeError **out_error);

/* Returned pointers stay valid until edge_result_free(result). Each accessor
 * returns -1 if the handle is invalid, the output name is unknown, or the dtype
 * does not match. */
int edge_result_output_f32(const EdgeResult *result, const char *name, const float **out_data,
                           const uint64_t **out_shape, size_t *out_rank, size_t *out_len,
                           EdgeError **out_error);
int edge_result_output_i32(const EdgeResult *result, const char *name, const int32_t **out_data,
                           const uint64_t **out_shape, size_t *out_rank, size_t *out_len,
                           EdgeError **out_error);
int edge_result_output_i64(const EdgeResult *result, const char *name, const int64_t **out_data,
                           const uint64_t **out_shape, size_t *out_rank, size_t *out_len,
                           EdgeError **out_error);
int edge_result_output_u8(const EdgeResult *result, const char *name, const uint8_t **out_data,
                          const uint64_t **out_shape, size_t *out_rank, size_t *out_len,
                          EdgeError **out_error);

uint64_t edge_result_elapsed_ns(const EdgeResult *result);
uint64_t edge_result_kernel_elapsed_ns(const EdgeResult *result);
size_t edge_result_nodes_executed(const EdgeResult *result);
size_t edge_result_workspace_peak_bytes(const EdgeResult *result);
uint64_t edge_result_workspace_allocations(const EdgeResult *result);
uint64_t edge_result_workspace_reuses(const EdgeResult *result);
size_t edge_result_output_copies(const EdgeResult *result);

#ifdef __cplusplus
}
#endif

#endif /* EDGE_RUNTIME_H */
