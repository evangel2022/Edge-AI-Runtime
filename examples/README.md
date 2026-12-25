# Examples

These are minimal consumers of Edge AI Runtime v0.9.0 (ABI 5). All require `include/edge_runtime.h`.
The tiny example model `tiny_mlp.onnx` + `tiny_mlp_input.etnf` are provided in this folder for a
quick first run (they are also available under `models/` in the source tree). Input x is 4×F32:
`{0.2, -0.4, 0.7, 0.1}`; expected softmax output `[0.2624485, 0.4804634, 0.2570881]`.

| File | Platform | Purpose |
|---|---|---|
| `c_abi_consumer.c` | C11, static/shared | Loads `examples/tiny_mlp.onnx`, sets 4×F32 input, runs inference and reads outputs |
| `c_abi_dlopen_consumer.c` | Linux/glibc or musl | `dlopen`/`dlsym` load of `libedge_runtime_c.so.5` and full inference lifecycle |
| `c_abi_lifecycle_consumer.c` | C11 | ABI 5 double-free/stale/forged/busy/lifecycle checks |
| `cpp_abi_consumer.cpp` | Linux C++17 | `dlopen` + RAII wrappers and STL containers (glibc `.so.4`/`.so.5`) |
| `cpp_abi_consumer_win.cpp` | Windows C++17 | Links `edge_runtime_c.dll.lib`; RAII, inference, idempotent free, `edge_live_handle_count` |

Windows (Developer Command Prompt, from the extracted source tree):

```bat
cargo build --release -p edge-capi
cl /nologo /W4 /EHsc /Iinclude examples\cpp_abi_consumer_win.cpp target\release\edge_runtime_c.dll.lib /Fe:examples\cpp_abi_consumer_win.exe
copy target\release\edge_runtime_c.dll examples\
examples\cpp_abi_consumer_win.exe .\examples
```

(`cpp_abi_consumer_win.exe` expects `<data-root>/models/tiny_mlp.onnx`; pass the source root or
create an equivalent layout. Installed packages place `examples/tiny_mlp.onnx` directly in
`examples/`; see README for the installed-prefix example.)

Linux (from an extracted prebuilt package, where libraries are in `$PREFIX/lib`):

```sh
cc -std=c11 -I"$PREFIX/include" examples/c_abi_consumer.c -L"$PREFIX/lib" -ledge_runtime_c -Wl,-rpath,"$PREFIX/lib" -lm -lpthread -ldl -o /tmp/c-abi-consumer
/tmp/c-abi-consumer .
```

The C++ Linux consumer (`cpp_abi_consumer.cpp`) uses `dlopen` and `libstdc++`; see its usage text.
Do not use these examples with untrusted models; see `SECURITY.md`.
