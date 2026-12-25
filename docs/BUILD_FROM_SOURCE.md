# Build from Source

This document describes building Edge AI Runtime **0.9.0 / ABI 5** from the public source tree for Edge AI Runtime v0.9.0 (Apache License 2.0; Copyright 2026 Lei Meng).
No third-party Rust crates are required.

## 1. Prerequisites

- Rust stable **1.85 or newer** (validated with Rust/Cargo 1.100.0); `rustfmt` and `clippy` components.
- Windows: MSVC Build Tools (C++ linker/CRT); Linux: GNU `gcc`/`clang`/`make` (C examples and
  optional C11 kernels), `ar` for staticlib inspection.
- Python 3 (CPython 3.14 validated) only for optional Python fixture/ABI tests; packages in
  `requirements-lock.txt` (`numpy`, `onnx`, `onnxruntime`, etc.). The runtime itself does not need
  Python.
- No global PATH, registry or system toolchain changes are required. Use an isolated Rust toolchain
  if you prefer.

## 2. Rust workspace

```powershell
# from the extracted source root (contains Cargo.toml)
cargo build --release -p edge-cli -p edge-cross -p edge-capi
cargo test --workspace -- --test-threads=1
```

```sh
# Linux/macOS-style shell (Linux is the supported target; macOS not validated)
cargo build --release -p edge-cli -p edge-cross -p edge-capi
cargo test --workspace -- --test-threads=1
```

Artifacts on Windows: `target/release/edge-cli.exe`, `edge-cross.exe`, `edge_runtime_c.dll`,
`edge_runtime_c.dll.lib`, `edge_runtime_c.lib`. On Linux: `target/release/edge-cli`, `edge-cross`,
`libedge_runtime_c.so`, `libedge_runtime_c.a`.

The workspace contains: `edge-core`, `edge-graph`, `edge-ops`, `edge-engine`, `edge-backend-cpu`,
`edge-onnx`, `edge-runtime`, `edge-capi`, `edge-cli`, `edge-bench`, `edge-fuzz`, `edge-cross`,
`edge-alloc-probe`.

## 3. C/C++ examples

The public tree keeps C/C++ consumers in `examples/` and `tests/`:

- `examples/c_abi_consumer.c` — static C consumer (link the staticlib or import library);
- `examples/c_abi_dlopen_consumer.c` — POSIX `dlopen` dynamic consumer (Linux);
- `examples/c_abi_lifecycle_consumer.c` — ABI 5 lifecycle/double-free/stale/busy checks;
- `examples/cpp_abi_consumer.cpp` — Linux C++17 `dlopen` consumer with RAII wrappers;
- `examples/cpp_abi_consumer_win.cpp` — Windows C++ consumer linked against the import library.

Windows (Developer Command Prompt / MSVC):

```bat
cl /nologo /W4 /Iinclude examples\c_abi_consumer.c target\release\edge_runtime_c.dll.lib /Fe:examples\c_abi_consumer.exe
cl /nologo /W4 /EHsc /Iinclude examples\cpp_abi_consumer_win.cpp target\release\edge_runtime_c.dll.lib /Fe:examples\cpp_abi_consumer_win.exe
copy target\release\edge_runtime_c.dll examples\
examples\c_abi_consumer.exe .\models
examples\cpp_abi_consumer_win.exe .\models
```

Linux (glibc/musl):

```sh
cc -std=c11 -Iinclude examples/c_abi_consumer.c target/release/libedge_runtime_c.a -lm -lpthread -ldl -o c-abi-consumer
./c-abi-consumer ./models
cc -std=c11 -Iinclude examples/c_abi_lifecycle_consumer.c target/release/libedge_runtime_c.a -lm -lpthread -ldl -o c-abi-lifecycle
./c-abi-lifecycle ignored ./models
```

For dynamic loading on Linux, build/link `libedge_runtime_c.so.5` per the dist layout or use the
prebuilt packages' `install.sh`; C++ consumer needs `g++` and `-ldl`. See `docs/C_API_QUICKSTART.md`.

## 4. Models

The source tree includes small repository test models under `models/` (tiny MLP and fixtures) for
tests and examples. Binary packages do **not** bundle models; pass `--data-dir`/a model path to the
CLI. See `models/fixtures.json` and test sources for the expected inputs.

## 5. Python tests (optional)

```powershell
python -m pip install -r requirements-lock.txt
python -m unittest discover -s tests\python -p "test_*.py" -v
```

Python tests require the built release C DLL at `target/release/edge_runtime_c.dll` (run
`cargo build --release -p edge-capi` first) and compare against ONNX Runtime reference outputs.
Python is a test/reference tool only; it is not required to build or use the runtime.

## 6. Reproducibility (historical evidence, not re-verified by every RC build)

Earlier 0.9.0 qualification work validated Windows `/Brepro` builds and independent Linux double-builds
(x86-64/ARM64/RISC-V); set `CARGO_INCREMENTAL=0`, `RUSTFLAGS="-C link-arg=/Brepro"` on MSVC and a
fixed `SOURCE_DATE_EPOCH` for packaging. These results are **historical evidence reused**, limited to
the tested environment; this release does not claim cross-host or all-artifact bit reproduction.

## 7. Troubleshooting

- **Linker/CRT errors on Windows**: run from the Visual Studio Developer Command Prompt and ensure
  MSVC Build Tools are installed; `cargo build` uses the MSVC target.
- **Python tests fail to load DLL**: build `-p edge-capi --release` so `target/release/edge_runtime_c.dll`
  exists; run tests from the source root.
- **No model found**: binary packages do not ship models; pass a data directory/model path.
- **C++ `dlopen` examples**: POSIX-only; use the Linux build/package (Windows uses the import-lib C++
  example instead).
