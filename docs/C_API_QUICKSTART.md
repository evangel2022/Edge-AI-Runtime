# C API Quick Start (ABI 5)

Header: `include/edge_runtime.h` · ABI generation: **5** · Version: **0.9.0** · 36 exports.
Legacy ABI 4 (`libedge_runtime_c.so.4`, 35 exports) exists only for pre-0.7 binaries.

## 1. Link / load

- **Windows MSVC:** link `edge_runtime_c.dll.lib` (import library) or `edge_runtime_c.lib`
  (staticlib); ship `edge_runtime_c.dll` beside the executable (or on `PATH`).
- **Linux:** link `libedge_runtime_c.so.5` / `-ledge_runtime_c` (or staticlib `libedge_runtime_c.a`);
  at runtime use the SONAME `libedge_runtime_c.so.5`; `.so` is an unversioned alias.
- **dlopen/LoadLibrary:** load the shared library and resolve the `edge_*` symbols; always check
  `edge_abi_version() == 5`.
- Legacy ABI 4: only for old binaries; its handles are raw pointers and unsafe for double-free/stale
  use. Do not use ABI 4 for new integrations.

## 2. Minimal C program

```c
#include "edge_runtime.h"
#include <stdio.h>

int main(void) {
    EdgeError *err = NULL;
    EdgeRuntime *rt = edge_runtime_new(&err);
    if (rt == NULL) {
        fprintf(stderr, "runtime: %s\n", err ? edge_error_code(err) : "unknown");
        edge_error_free(err);
        return 1;
    }
    printf("Edge AI Runtime %s (ABI %u, %s/%s)\n",
           edge_runtime_version(), edge_abi_version(),
           edge_runtime_backend_name(), edge_runtime_device_name());
    edge_runtime_free(rt);
    return 0;
}
```

Build (Windows MSVC):
```
cl /nologo /W4 /Iinclude hello.c edge_runtime_c.dll.lib /Fe:hello.exe
hello.exe
```
Build (Linux):
```
cc -std=c11 -Iinclude hello.c -L<libdir> -ledge_runtime_c -Wl,-rpath,<libdir> -o hello
./hello
```

## 3. Inference lifecycle (outline)

1. `edge_runtime_new(&err)` → runtime handle.
2. `edge_runtime_load_onnx_file(rt, path, &err)` or `edge_runtime_load_onnx_bytes(...)` → model.
3. `edge_session_new_ex(rt, model, threads, workspace_limit_bytes, simd_mode, &err)` → session
   (`threads` 1..=256; `workspace_limit_bytes` 0 = default; `simd_mode` 0 = auto, 1 = scalar).
   `edge_session_new` is the legacy signature retained in ABI 5.
4. `edge_session_set_input(session, name, dtype_code, dims, ndim, data, bytes, &err)` for each input
   (`EDGE_DTYPE_F32/I32/I64/U8`; see `tests/` for fixture shapes).
5. `edge_session_run(session, &err)` → `EdgeResult *`.
6. `edge_result_output_count`, `edge_result_output_name`, `edge_result_output_f32/i32/i64/u8`
   (borrowed buffers); `edge_result_free(result)`.
7. Free in a safe order: `edge_session_free(session)` (may wait for an in-flight run on that session),
   `edge_model_free(model)`, `edge_runtime_free(runtime)`; all frees are idempotent on NULL/stale
   handles. Runtime/model may be freed before a session; the session remains usable.

Complete examples with error checks: `examples/c_abi_consumer.c`,
`examples/c_abi_dlopen_consumer.c`, `examples/c_abi_lifecycle_consumer.c`,
`examples/cpp_abi_consumer_win.cpp`, `examples/cpp_abi_consumer.cpp` (Linux).

## 4. ABI 5 handle/lifetime rules (must follow)

- Handles are **opaque registered tokens**, not pointers. Never dereference, cast to a pointer, or
  fabricate a handle.
- `*_free` functions are **idempotent** and safe on NULL/stale/unknown handles. Using a stale,
  unknown or wrong-type handle in other calls fails deterministically with NULL/-1/0 or
  `INVALID_ARGUMENT`; do not rely on those values beyond error handling.
- `edge_session_free` removes the handle immediately, closes the session and waits for an in-flight
  same-session call before returning; an already-entered call may complete.
- Same-session concurrent API calls are rejected deterministically (`EXECUTION_ERROR`, session busy);
  independent sessions may run concurrently. This is not a multi-tenant scheduler.
- Result and error buffers are **borrowed** from their owning handle; use them before the owning
  handle is freed. Error objects must be freed with `edge_error_free`.
- `edge_live_handle_count()` returns the number of live registered handles; use it in tests/leak
  checks.

## 5. Error handling

APIs take `EdgeError **err` (may be NULL if you do not need details). On failure, check the return
value and inspect `edge_error_code()` / `edge_error_message()`; free the error with
`edge_error_free`. Do not free error objects with `free()`.

## 6. Data types and limits

Supported input dtypes: F32, I32, I64, U8 (per operator). Shapes are static; unsupported dtypes,
shapes, operators or features return errors rather than being silently ignored. Model/data limits and
current operator coverage are in `docs/KNOWN_LIMITATIONS.md`.
