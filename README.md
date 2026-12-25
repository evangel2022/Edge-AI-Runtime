<p align="center">
  <img src="docs/images/banner.svg" alt="Edge AI Runtime v0.9.0 — local AI inference without the heavyweight stack" width="100%">
</p>

**Created by Lei Meng** · **Contact:** [evangel2022@163.com](mailto:evangel2022@163.com)

[![Version](https://img.shields.io/badge/version-v0.9.0-1f6feb)](https://github.com/evangel2022/Edge-AI-Runtime/releases/tag/v0.9.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-6e40c9)](LICENSE)
[![ABI](https://img.shields.io/badge/ABI-5%20%2B%20legacy%204-238636)](docs/ABI_COMPATIBILITY.md)
[![Platforms](https://img.shields.io/badge/platforms-Windows%20%7C%20Linux-1b7c83)](#supported-platforms)
[![ONNX ops](https://img.shields.io/badge/ONNX%20ops-14-9e6a03)](#key-features)

> **Edge AI Runtime is a lightweight, self-contained CPU inference runtime for local and edge applications.**  
> Bring a small, well-defined subset of ONNX into native apps through a **Rust API**, a **lifecycle-safe C ABI**, and a **CLI** — with no heavyweight serving stack and no third-party Rust crates.

[中文 README](README.zh-CN.md) · [Quick start](#quick-start) · [Installation](#installation) · [C API](#c-api-integration) · [Known limitations](#known-limitations)

---

## 1. Project Overview

Edge AI Runtime gives application developers a small, embeddable inference engine for **local CPU
execution**. It parses a strict static-shape ONNX subset, plans the graph once, and runs it through
deterministic CPU kernels behind a tiny C ABI or a layered Rust workspace.

- **Version:** 0.9.0 · **C ABI:** 5 (36 exports) · **Legacy ABI 4:** 35 exports · **License:** Apache-2.0
- **Language:** Rust (`std` only; no third-party Rust crates) with a C ABI and C/C++ examples
- **Footprint:** compact native binaries and libraries; no Python runtime, no model server, no GPU stack
- **Author:** Lei Meng · **Contact:** [evangel2022@163.com](mailto:evangel2022@163.com)

It is intentionally **not** a full ONNX runtime or a production-hardened multi-tenant service. It is
an honest, well-tested building block for apps that need a predictable local inference path.

<p align="center"><img src="docs/images/architecture.svg" alt="Edge AI Runtime architecture" width="100%"></p>

## 2. Why Edge AI Runtime

### Pain 1 — Cross-platform deployment is messy
Moving an inference engine between Windows and Linux, between glibc and musl, or across CPU
architectures usually means different builds, loaders and packaging. Edge AI Runtime gives you a
**single runtime concept and consistent C/Rust interfaces**, with concrete packages for Windows
x86-64, Linux x86-64 (glibc and musl), Linux ARM64 and Linux RISC-V — and tells you exactly which
ones were tested on real hardware vs. QEMU.

### Pain 2 — Adding inference to C/C++ apps is costly
Native apps often pay for FFI glue, error handling, and ownership bugs. The **ABI 5 C interface**
uses opaque registered handles: double-free, stale/forged/wrong-type handles and free-vs-run races
are handled deterministically; free functions are idempotent; `edge_live_handle_count()` helps
expose leaks. One header, one library, clear rules.

### Pain 3 — CPU capability differences break performance tuning
An x86-64 desktop, an ARM64 box and a RISC-V board do not run the same kernels. Edge AI Runtime
provides a **real AVX2+FMA MatMul fast path** on x86-64, **NEON Add/Mul/ReLU** on ARM64 (MatMul
remains scalar), and **scalar fallbacks**; RISC-V is scalar-only (RVV is not implemented). Capability
is reported honestly — detection is not sold as delivered performance.

### Pain 4 — Runtime stability is hard to prove
Lifecycle bugs and memory errors hide in native code. The 0.9.0 program includes Miri, ASan+LSan,
TSan full, Valgrind suites, FFI fuzzing, ABI gates, reproducible-build checks, Debian/Alpine/QEMU
validation and a 60-minute stress run. We also list what is **not** done (24-hour soak, real
ARM64/RISC-V hardware, physical Linux, P4 large-MatMul Valgrind partial).

### Pain 5 — Getting started should take minutes, not days
Install a package, run `edge-cli --version`, inspect and run the bundled tiny MLP example, then
compile a C or C++ consumer. This README includes every command; no hidden scripts or local paths
are required.

## 3. Key Features

| Area | What you get in v0.9.0 |
|---|---|
| ONNX subset | **14 operators**: Add, Concat, Constant, Flatten, Gemm, GlobalAveragePool, MatMul, Mul, ReduceMean, ReLU, Reshape, Sigmoid, Softmax, Transpose; static shapes; IR 4–14; opset 13–28 for supported ops |
| Rust API | 13 workspace crates: core, graph, ops, engine, CPU backend, ONNX importer, runtime, C API, CLI, cross-arch bench, fuzz, allocator probe |
| C ABI 5 | 36 exports; opaque token handles; idempotent frees; deterministic stale/busy errors; borrowed result buffers; `edge_live_handle_count`; `edge_session_new_ex` SIMD/thread selection |
| Legacy ABI 4 | 35 exports; Linux `.so.4`; Windows legacy DLL/import/static lib for pre-0.7 binaries (not safe for double-free; use ABI 5) |
| CPU kernels | x86-64 AVX2+FMA MatMul fast path with scalar fallback; ARM64 NEON Add/Mul/ReLU; RISC-V scalar; optional thread pool for large 2-D F32 MatMul |
| Tooling | `edge-cli` (inspect/validate/run), `edge-cross` (fixtures/benchmark), `edge-fuzz`, `edge-alloc-probe` |
| Packaging | Windows x86-64, Linux x86-64 glibc, Linux x86-64 musl, Linux aarch64, Linux riscv64; source archives; SDK (headers/examples/tiny model); SBOM; checksums |
| Docs & examples | Bilingual README, build/quickstart/ABI/limitations docs, C, C++ and lifecycle examples, CLI screenshots rendered from real runs |

## 4. Architecture

The runtime is layered so applications depend on the smallest surface they need:

- **Interfaces:** C ABI 5 (`edge-capi`), Rust API (`edge-runtime` and workspace crates), CLI/bench/fuzz.
- **Runtime core:** graph validation/planning, session state, deterministic execution, handle
  registry/lifecycle, workspace planning, error objects.
- **Operators/kernels:** operator semantics and CPU kernels with scalar fallbacks and selected
  SIMD fast paths; optional standalone C11 kernels (Add/Mul/ReLU only, not linked into the default
  backend).
- **ONNX front end:** strict static-shape parser/validator for the supported subset.
- **Packaging:** platform packages, SDK, source archives, third-party notices and SBOM.

<p align="center"><img src="docs/images/execution-flow.svg" alt="Edge AI Runtime execution flow" width="100%"></p>

The execution path is deliberately simple: **load ONNX → strict parse/validate → plan deterministic
node order → set inputs → run → read borrowed outputs → free**. ABI 5 handle tokens protect the
lifecycle boundary. See `docs/C_API_QUICKSTART.md` for the full contract.

## 5. Performance and Validation

We prefer reproducible facts over marketing numbers:

- **Final release round (Windows x86-64, from the final public source tree; plus Linux QEMU
  package smoke):** `cargo fmt --check`, strict Clippy, **96 Rust tests**, **11 Python tests**,
  release build, C ABI smoke, C consumer, C lifecycle consumer, C++ consumer, Windows
  install/use/uninstall, tiny inference, asset and SHA256 verification, heuristic secrets scan —
  **all passed**. Linux final packages (Ubuntu 24.04 glibc; Alpine 3.25 musl) passed
  install → `edge-cli 0.9.0` → tiny inference → uninstall in **QEMU VMs** (not physical Linux).
- **Real CLI result** on the 6-node `tiny_mlp` fixture (one run, development host): mean ≈ 28–98 µs,
  6 nodes, output probabilities `[0.2624485, 0.4804634, 0.2570881]` (sum 1.0). Wall-clock timings
  vary by machine/run; this is not a benchmark guarantee and **no claim of beating ONNX Runtime** is made.
- **Earlier 0.9.0 qualification evidence (reused, not re-run in the final round):** Miri 21/21;
  ASan+LSan 10 tests; TSan full 211.10 s (0 races); FFI fuzz 6000 ops + 40 concurrency rounds;
  Valgrind core/graph (15 tests) + C/C++ consumers (4) + small concurrency suite; Debian 12/13,
  Ubuntu 24.04, Alpine QEMU VMs; ARM64/RISC-V QEMU; atomic upgrade/rollback; Debian 13 `.deb`;
  60-minute stress (0 failures, no live-handle leak).

<p align="center"><img src="docs/images/inference-result.png" alt="Actual edge-cli inference result from the final release" width="100%"></p>

## 6. Supported Platforms

| Platform | Architecture | Package / validation |
|---|---|---|
| **Windows 11 x64** | x86-64 | `windows-x86_64.zip` · **native real-host validation**: C/C++/lifecycle, install/use/uninstall, source build; earlier Rust/ABI/reproducibility |
| **Linux x86-64 glibc** | x86-64 | `linux-x86_64-glibc.tar.gz` · **QEMU VM** (Ubuntu 24.04 / Debian 12/13); not physical Linux |
| **Linux x86-64 musl** | x86-64 | `linux-x86_64-musl.tar.gz` · **QEMU VM** (Alpine 3.25); not physical Linux |
| **Linux ARM64** | aarch64, musl | `linux-aarch64.tar.gz` · **QEMU only** (simulated); **NOT real ARM64 hardware** |
| **Linux RISC-V** | riscv64, musl | `linux-riscv64.tar.gz` · **QEMU only** (scalar; RVV not implemented); **NOT real RISC-V hardware** |
| x86 QEMU | x86-64 | not run in latest round; x86 is covered by Linux VM packages |
| Physical Linux host | — | **NOT RUN** |
| macOS / Windows ARM64 / other | — | not supported / not validated |

QEMU is a simulator, not real hardware. Real ARM64/RISC-V hardware and physical Linux are **not**
validated. See `docs/KNOWN_LIMITATIONS.md` and `docs/VALIDATION_STATUS.md`.

## 7. Requirements

- **To use prebuilt packages:** Windows 10/11 x86-64 (VC++ Redistributable/UCRT present); Linux
  x86-64 glibc (Ubuntu 24.04 / Debian 12–13 baseline, glibc 2.39 build) or musl (Alpine 3.25);
  ARM64/RISC-V musl packages are QEMU-validated only. No administrator/root needed if you install
  into a user-owned prefix. Disk: see package sizes in the release asset list.
- **To build from source:** Rust **1.85+** (validated with 1.100.0), Cargo; MSVC Build Tools on
  Windows or a C toolchain (gcc/clang) on Linux; Python 3.14 is optional for Python tests
  (`requirements-lock.txt`). No third-party Rust crates are required.
- Models are your own ONNX files using the supported subset. Binary packages include a tiny
  `examples/tiny_mlp.onnx` test model + input for a quick first run; they do not bundle a model zoo.

## 8. Installation

> Download links use the v0.9.0 tag placeholder. They become live after the owner publishes the
> GitHub Release; verify `SHA256SUMS.txt` before installing.

### Windows x86-64

```powershell
# 1) Download and verify (replace <URL> with the release asset URL)
Invoke-WebRequest "<URL>/edge-ai-runtime-0.9.0-windows-x86_64.zip" -OutFile edge-ai-runtime-0.9.0-windows-x86_64.zip
Invoke-WebRequest "<URL>/SHA256SUMS.txt" -OutFile SHA256SUMS.txt
(Get-FileHash .\edge-ai-runtime-0.9.0-windows-x86_64.zip -Algorithm SHA256).Hash.ToLower()
# compare with the matching line in SHA256SUMS.txt

# 2) Extract and install to a user-owned prefix
Expand-Archive .\edge-ai-runtime-0.9.0-windows-x86_64.zip -DestinationPath .
cd .\edge-ai-runtime-0.9.0-windows-x86_64
pwsh -File .\install.ps1 -Prefix "$env:LOCALAPPDATA\EdgeRuntime"

# 3) Verify and run the bundled tiny example
& "$env:LOCALAPPDATA\EdgeRuntime\bin\edge-cli.exe" --version
& "$env:LOCALAPPDATA\EdgeRuntime\bin\edge-cli.exe" run `
  --model "$env:LOCALAPPDATA\EdgeRuntime\examples\tiny_mlp.onnx" `
  --input "x=@$env:LOCALAPPDATA\EdgeRuntime\examples\tiny_mlp_input.etnf"

# 4) Uninstall
pwsh -File .\uninstall.ps1 -Prefix "$env:LOCALAPPDATA\EdgeRuntime"
```

### Linux x86-64 glibc

```sh
tar -xzf edge-ai-runtime-0.9.0-linux-x86_64-glibc.tar.gz
cd edge-ai-runtime-0.9.0-linux-x86_64-glibc
PREFIX="$HOME/.local" sh ./install.sh
"$HOME/.local/bin/edge-cli" --version
"$HOME/.local/bin/edge-cli" run \
  --model "$HOME/.local/share/edge-runtime/examples/tiny_mlp.onnx" \
  --input "x=@$HOME/.local/share/edge-runtime/examples/tiny_mlp_input.etnf"
sh ./uninstall.sh            # set PREFIX if you used a different prefix
```

### Linux x86-64 musl

```sh
tar -xzf edge-ai-runtime-0.9.0-linux-x86_64-musl.tar.gz
cd edge-ai-runtime-0.9.0-linux-x86_64-musl
PREFIX="$HOME/.local" sh ./install.sh
"$HOME/.local/bin/edge-cli" --version
# same run command as above
```

### Linux ARM64 / RISC-V (QEMU-validated, experimental)

The `linux-aarch64` and `linux-riscv64` packages are musl builds for ARM64/RISC-V Linux. They are
validated **only under QEMU** in 0.9.0; **no real hardware validation** exists. Use the same
`install.sh`/`edge-cli` flow on a matching system at your own risk; report results if you test them.
RISC-V is scalar-only (RVV not implemented); ARM64 NEON covers Add/Mul/ReLU (not MatMul).

### Checksum verification without extraction

```sh
sha256sum -c SHA256SUMS.txt          # Linux
```
Or use `python scripts/verify_release.py <directory-containing-SHA256SUMS.txt>` from the source tree.

## 9. Deployment

1. **Choose a package:** Windows x86-64, Linux x86-64 glibc, Linux x86-64 musl, or (QEMU-only,
   experimental) ARM64/RISC-V. Check the platform matrix and limitations before deploying beyond
   x86-64/Windows.
2. **Verify** the download against `SHA256SUMS.txt` (and `SHA256` from the release page). The
   release asset manifest records build/test scope and known limitations for every asset.
3. **Install** to a controlled prefix (`install.ps1 -Prefix ...` / `PREFIX=... sh install.sh`).
   No admin/root is required for a user-owned prefix.
4. **Ship dependencies:** Windows targets need a compatible **Microsoft Visual C++ Redistributable
   / UCRT** (not bundled). Linux glibc packages need system **glibc**, **libgcc_s**, **libm**;
   musl packages need the musl loader for shared libraries or use the static CLI. Third-party
   notices/licenses ship under `third-party/` (or `licenses/`).
5. **Models:** binary packages include only the tiny example model; deploy your own validated ONNX
   model/data root. Do not load untrusted models in a security-sensitive process.
6. **Uninstall:** `uninstall.ps1 -Prefix <prefix>` / `PREFIX=<prefix> sh ./uninstall.sh`. Verify the
   prefix is removed and remove any custom model/data files you copied yourself.
7. **Verify in your app:** call `edge_runtime_version()`/`edge_abi_version()` and
   `edge_live_handle_count()` after your lifecycle tests.

## 10. Quick Start

<p align="center"><img src="docs/images/cli-demo.png" alt="Real edge-cli output: version, inspect and run" width="100%"></p>

From an extracted source tree or SDK (paths relative to the examples folder in an installed prefix
work the same):

```powershell
edge-cli --version
# edge-cli 0.9.0

edge-cli inspect --model models/tiny_mlp.onnx
# model: tiny_mlp_graph (onnx), plan: backend=cpu device=cpu-sequential nodes=6 ...
# inputs: x: f32 1x4 ; outputs: y: f32 1x3 ; execution order: 6 nodes

edge-cli run --model models/tiny_mlp.onnx --input x=@models/tiny_mlp_input.etnf
# model: tiny_mlp_graph
# backend: cpu (cpu-sequential) threads=1 profile=true
# inference: 1 run(s), 0 warmup; mean=28100 ns min=28100 ns max=28100 ns  (varies)
# last_run: nodes=6 kernel_ns=16200 total_ns=28100 workspace_peak_bytes=128 workspace_in_use_end=0
# outputs: y: f32 1x3 (12) bytes
```

Write outputs and machine-readable JSON:

```powershell
edge-cli run --model models/tiny_mlp.onnx --input x=@models/tiny_mlp_input.etnf --output-dir out --json
# status=ok; output_files: out/y.etnf; nodes_executed=6
# y.etnf decodes to y: f32 [1,3] = [0.2624485, 0.4804634, 0.2570881] (sum 1.0)
```

Inline input also works: `--input x=0.2,-0.4,0.7,0.1 --shape x=1x4`.

## 11. CLI Usage

| Command | Purpose |
|---|---|
| `edge-cli --version` / `version` | Print version (`edge-cli 0.9.0`) |
| `edge-cli inspect --model <file>` | Show model, IR/opset, plan, inputs/outputs, execution order |
| `edge-cli validate --model <file>` | Validate that the model is supported/loadable |
| `edge-cli run --model <file> [--input NAME=@FILE | NAME=v1,v2,...] [--shape NAME=RxC] [--output-dir DIR] [--warmup N] [--runs N] [--threads N] [--no-profile] [--json]` | Run inference; write ETNF outputs optionally; JSON profiling |
| `edge-cli help` | Help |

Notes: `--threads` applies to the runtime session (1 by default; small models usually best at 1);
`--json` reports timings, node timings, workspace stats and output files. Model paths are relative
to your current directory. Binary packages include `examples/tiny_mlp.onnx`; the source tree keeps
the full test fixture set under `models/`.

## 12. C API Integration

<p align="center"><img src="docs/images/c-api-integration.svg" alt="C API integration diagram" width="100%"></p>

Header: `include/edge_runtime.h` · ABI 5: **36 exports** · SONAME `libedge_runtime_c.so.5` ·
legacy ABI 4: 35 exports. Minimal C program:

```c
#include "edge_runtime.h"
#include <stdio.h>

int main(int argc, char **argv) {
    const char *root = argc > 1 ? argv[1] : ".";
    char model_path[512];
    snprintf(model_path, sizeof model_path, "%s/examples/tiny_mlp.onnx", root);
    EdgeError *err = NULL;
    EdgeRuntime *rt = edge_runtime_new(&err);
    if (!rt) { fprintf(stderr, "runtime: %s\n", err ? edge_error_code(err) : "?"); edge_error_free(err); return 1; }
    EdgeModel *model = edge_runtime_load_onnx_file(rt, model_path, &err);
    if (!model) { edge_error_free(err); edge_runtime_free(rt); return 2; }
    EdgeSession *s = edge_session_new_ex(rt, model, 1, 0, 0, &err); /* threads, workspace, simd_mode */
    if (!s) { edge_error_free(err); edge_model_free(model); edge_runtime_free(rt); return 3; }

    const uint64_t shape[2] = {1, 4};
    const float x[4] = {0.2f, -0.4f, 0.7f, 0.1f};
    if (edge_session_set_input(s, "x", EDGE_DTYPE_F32, shape, 2,
                               (const uint8_t *)x, sizeof x, &err) != 0) return 4;
    EdgeResult *r = edge_session_run(s, &err);
    if (!r) { edge_error_free(err); edge_session_free(s); edge_model_free(model); edge_runtime_free(rt); return 5; }

    const char *name = NULL; size_t name_len = 0;
    const float *data = NULL; const uint64_t *out_shape = NULL; size_t rank = 0, len = 0;
    if (edge_result_output_name(r, 0, &name, &name_len, &err) == 0 &&
        edge_result_output_f32(r, name, &data, &out_shape, &rank, &len, &err) == 0) {
        printf("%s: f32", name);
        for (size_t i = 0; i < len; ++i) printf(" %.7f", data[i]);
        printf("\n");
    }
    edge_result_free(r);
    edge_session_free(s); edge_session_free(s); /* idempotent */
    edge_model_free(model);
    edge_runtime_free(rt);
    printf("live_handles=%zu\n", edge_live_handle_count());
    return 0;
}
```

Expected output (verified with the bundled tiny MLP): `y: f32 0.2624485 0.4804634 0.2570881`,
`live_handles=0`.

**Windows build/run (Developer Command Prompt, installed prefix):**

```bat
cl /nologo /W4 /I"%PREFIX%\include" app.c "%PREFIX%\lib\edge_runtime_c.dll.lib" /Fe:app.exe
copy "%PREFIX%\lib\edge_runtime_c.dll" .
app.exe .
```

**Linux build/run:**

```sh
cc -std=c11 -I"$PREFIX/include" app.c -L"$PREFIX/lib" -ledge_runtime_c -Wl,-rpath,"$PREFIX/lib" -lm -lpthread -ldl -o app
./app "$PREFIX"   # adjust model path, or pass your own root containing examples/tiny_mlp.onnx
```

Lifecycle rules (ABI 5): handles are opaque tokens (never dereference/fabricate); free functions are
idempotent; stale/forged/wrong-type use fails deterministically; same-session concurrent calls are
rejected as busy; `edge_session_free` waits for an in-flight call; runtime/model may be freed before
sessions; result/error buffers are borrowed until their owner is freed. Legacy ABI 4 is raw-pointer
and unsafe for double-free/stale use — use ABI 5. See `docs/C_API_QUICKSTART.md` and
`docs/ABI_COMPATIBILITY.md`.

## 13. Examples

The source tree / SDK / packages include ready-to-compile examples (see `examples/`):

- `examples/c_abi_consumer.c` — static C consumer: load, set input, run, read outputs;
- `examples/c_abi_dlopen_consumer.c` — Linux `dlopen` + inference lifecycle;
- `examples/c_abi_lifecycle_consumer.c` — ABI 5 double-free/stale/forged/busy/lifecycle checks;
- `examples/cpp_abi_consumer_win.cpp` — Windows C++17 consumer linked against the import library;
- `examples/cpp_abi_consumer.cpp` — Linux C++17 `dlopen` consumer with RAII wrappers;
- `examples/tiny_mlp.onnx`, `examples/tiny_mlp_input.etnf` — tiny example model/input (also under
  `models/` in the source tree with the full fixture set).

Verified in the final round on Windows x86-64: C ABI smoke, C consumer (`passed=1`), C lifecycle
(`LIFECYCLE_SAFE passed=1`, `live_handles=0`), C++ consumer (`C++_ABI_CONSUMER_OK live_handles=0`).
See `docs/BUILD_FROM_SOURCE.md` for build commands.

## 14. Testing

```powershell
# from the extracted public source tree (Rust 1.85+)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace -- --test-threads=1
cargo build --release -p edge-capi -p edge-cli -p edge-cross
```

Python reference/ABI tests (optional; dev dependencies in `requirements-lock.txt`):

```powershell
python -m pip install -r requirements-lock.txt
# Build the optional C11 kernel DLL first for all 11 Python tests (see docs/BUILD_FROM_SOURCE.md)
python -m unittest discover -s tests\python -p "test_*.py" -v
```

Final-round results: **96 Rust tests passed**, **11 Python tests passed** (after building the
optional C11 kernel DLL), C/C++/lifecycle passed, `cargo fmt`/strict Clippy passed. Earlier
qualification evidence and explicit non-run/partial items are listed in `docs/VALIDATION_STATUS.md`
and `docs/KNOWN_LIMITATIONS.md`.

## 15. Known Limitations

Read [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md) before integrating. Highlights:

- **Not full ONNX:** 14 operators, static shapes, no dynamic shapes, quantization, sparse/external
  data, control flow, subgraphs, custom ops or training info. No GPU/NPU.
- **SIMD scope:** x86-64 AVX2+FMA MatMul; ARM64 NEON Add/Mul/ReLU only (MatMul scalar); RISC-V
  scalar only (**RVV not implemented**). Detection is not a guarantee of every kernel using SIMD.
- **Threading:** thread pool only for large 2-D F32 MatMul; no parallel graph; same-session calls
  are serialized/rejected as busy.
- **Validation gaps:** **24-hour soak NOT RUN** (only earlier 60-minute stress); **real ARM64/RISC-V
  hardware NOT RUN**; **physical Linux NOT RUN**; x86 QEMU not run; **P4 large-MatMul Valgrind
  PARTIAL**; RPM/APK **NOT IMPLEMENTED**; production signing/KMS and remote CI **NOT CONFIGURED**;
  **independent archive governance (three-principal identity separation / independent archive
  audit) NOT COMPLETED**. QEMU is not real hardware.
- **Trust model:** trusted models and trusted in-process callers only; not a sandbox/multi-tenant
  service. Legacy ABI 4 is not memory-safe for double-free/stale use. No `.symver` or mixed ABI
  4+5 load matrix. Binary packages are unsigned; no SLA/warranty.

## 16. Roadmap

Not commitments; priorities informed by real user feedback:

- 24-hour soak, physical Linux and real ARM64/RISC-V hardware validation; NEON MatMul evaluation.
- RPM/APK packaging; remote CI and production signing/attestation; release automation.
- More ONNX operators/opsets based on demand; improved diagnostics and benchmarks.
- Completed independent archive governance (three-principal identity separation/independent audit).
- No GPU/NPU support is currently claimed or promised.

## 17. Contributing

Contributions are welcome under **Apache-2.0** (see [CONTRIBUTING.md](CONTRIBUTING.md)). A formal
DCO/CLA policy has not been adopted; the maintainer may request a sign-off before merging. Keep the
workspace `std`-only, preserve ABI 5/4 contract, add tests, never include third-party code/assets
without provenance/license, and never include secrets or local paths. Security issues: follow
[SECURITY.md](SECURITY.md), not public issues.

## 18. License

**Apache License, Version 2.0** — Copyright 2026 **Lei Meng**.

- Full license text: [LICENSE](LICENSE); required notices: [NOTICE](NOTICE); status:
  [LICENSE_STATUS.txt](LICENSE_STATUS.txt).
- Project-owned source files carry `SPDX-License-Identifier: Apache-2.0`.
- Third-party components remain under their own licenses and copyrights; see
  [third-party/THIRD_PARTY_NOTICES.md](third-party/THIRD_PARTY_NOTICES.md),
  [third-party/licenses/](third-party/licenses/), and [third-party/DEPENDENCY_LICENSE_MATRIX.csv](third-party/DEPENDENCY_LICENSE_MATRIX.csv).
  Redistributors should review glibc/LGPL, GCC exception, libunwind, musl, and Microsoft
  runtime/UCRT obligations for their distribution. This is not legal advice.
- Apache-2.0 includes an express patent grant (Section 3) and trademark limitations (Section 6);
  it does not grant trademark rights to the project name/logo.

## 19. Author and Contact

**Created by Lei Meng**

- **Author:** Lei Meng
- **Email:** [evangel2022@163.com](mailto:evangel2022@163.com)
- **Repository:** https://github.com/evangel2022/Edge-AI-Runtime
- **Release:** https://github.com/evangel2022/Edge-AI-Runtime/releases/tag/v0.9.0

Feedback, integration questions and bug reports are welcome via the issue tracker after publication;
security reports should go privately to the email above. Support is best-effort, with no SLA.

<p align="center"><sub>Edge AI Runtime v0.9.0 · Apache-2.0 · Created by Lei Meng · <a href="mailto:evangel2022@163.com">evangel2022@163.com</a></sub></p>
