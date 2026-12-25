# Edge AI Runtime v0.9.0 — First Official Open Source Release

**License:** Apache License 2.0 · **Author:** Lei Meng · **Contact:** evangel2022@163.com
**Repository:** https://github.com/evangel2022/Edge-AI-Runtime

Edge AI Runtime v0.9.0 is a compact, self-contained CPU inference runtime for a strict, well-defined
ONNX subset. It is designed for developers embedding local AI inference in native applications and
edge devices without a heavyweight model-serving stack: a Rust workspace, a C ABI with lifecycle
safety, CLI/benchmark tooling, and Windows/Linux packages with clear, honest platform coverage.

## Core capabilities

- **14 ONNX operators** with strict static-shape import (IR 4–14, opset 13–28 for supported ops):
  Add, Concat, Constant, Flatten, Gemm, GlobalAveragePool, MatMul, Mul, ReduceMean, ReLU, Reshape,
  Sigmoid, Softmax, Transpose. Unsupported operators/features fail explicitly.
- **ABI 5** with opaque registered handles: deterministic double-free/stale/forged/wrong-type
  handling, coordinated free-vs-run, runtime/model free before session, busy rejection for
  same-session concurrency, `edge_live_handle_count`. **36 exports**.
- **Legacy ABI 4** (35 exports): Linux `.so.4`, Windows legacy DLL/import/static lib for pre-0.7
  binaries (not hardened against double-free/stale use; use ABI 5 for new code).
- **CPU backend:** x86-64 AVX2+FMA MatMul fast path, ARM64 NEON Add/Mul/ReLU (NEON MatMul not
  enabled), RISC-V scalar (RVV not implemented); optional thread pool for large 2-D F32 MatMul.
- **Rust API, C ABI, CLI/benchmark/fuzz/alloc-probe binaries, C/C++ examples, headers, install scripts.**

## Release packaging

- Source `.tar.gz` and `.zip`; SDK/header/examples archive.
- Windows x86-64 (native-tested); Linux x86-64 **glibc** and **musl** packages (separate);
  Linux aarch64 and Linux riscv64 packages (**QEMU-tested only, not real hardware**).
- SBOM (SPDX 2.3), LICENSE, NOTICE, third-party notices/license texts, dependency matrix,
  `SHA256SUMS.txt`; fresh SHA256 for every v0.9.0 asset.
- Fixed ABI metadata: earlier dist `manifests/c_abi_exports.txt` listed 35 names and omitted
  `edge_live_handle_count`; header/actual exports/ABI verification show 36. Final packages carry the
  corrected manifest; binary bytes are unchanged.

## Validation

- Final round (from final public source tree, Windows x86-64): fmt, strict Clippy, 96 Rust tests,
  11 Python tests, release build, C ABI smoke/consumer/lifecycle, C++ consumer, Windows
  install/use/uninstall, tiny inference, ABI actual 36/35 check, full asset/SHA verification,
  heuristic secrets scan. Final Linux packages (Ubuntu 24.04 glibc; Alpine 3.25 musl) also passed
  install → edge-cli 0.9.0 → tiny inference → uninstall in QEMU VMs (not physical Linux).
- Earlier 0.9.0 qualification evidence (reused; not re-run): Miri 21/21, ASan+LSan 10 tests, TSan
  full 211.10 s (0 races), FFI fuzz 6000 ops + 40 concurrency rounds, Valgrind core/graph/C suites,
  Debian 12/13, Ubuntu 24.04, Alpine, ARM64/RISC-V QEMU, atomic upgrade/rollback, Debian 13 `.deb`,
  60-minute stress.

## Known limitations (must read)

- Not full ONNX; no GPU/NPU; trusted models/callers only; no dynamic shapes/quantization/control flow.
- Full P4 large-MatMul Valgrind **PARTIAL** (timeout in QEMU; smaller suite passed).
- **24-hour soak NOT RUN**; **real ARM64/RISC-V hardware NOT RUN**; **physical Linux NOT RUN**;
  x86 QEMU not run; macOS unsupported.
- **RPM/APK NOT IMPLEMENTED**; production signing/KMS and remote CI **NOT CONFIGURED**; release
  assets unsigned; GitHub tag/release publication pending owner authorization.
- Independent archive governance (three-principal identity separation/independent archive audit) is
  not completed; disclosed as a governance limitation. All historical internal evidence is retained
  separately and is not included in the public package.
- ABI/packaging limits: no `.symver`/mixed ABI 4+5 load matrix; legacy ABI 4 unsafe; binary packages
  do not bundle test models; heuristic secret scan is not an absolute guarantee.

## Installation / quick use

```powershell
# Windows (unzip package, then)
pwsh -File install.ps1 -Prefix $env:LOCALAPPDATA\EdgeRuntime
& "$env:LOCALAPPDATA\EdgeRuntime\bin\edge-cli.exe" --version
```

```sh
# Linux (extract package, then)
PREFIX=$HOME/.local sh ./install.sh
$HOME/.local/bin/edge-cli --version
```

See `README.md` / `README.zh-CN.md` for full installation, CLI/C API examples, deployment and
verification commands. Models are not bundled in binary packages; pass your own model/data root.

## License and verification

- Project code: **Apache License 2.0** (`LICENSE`, `NOTICE`, `LICENSE_STATUS.txt`).
  Copyright 2026 Lei Meng. Third-party components remain under their own licenses
  (`third-party/THIRD_PARTY_NOTICES.md`, `third-party/licenses/`).
- Verify downloads with `SHA256SUMS.txt` (and `verify_release.py` from the source tree); see the
  release asset list for per-file scope/validation labels.

## Author and contact

**Created by Lei Meng** · **Email:** [evangel2022@163.com](mailto:evangel2022@163.com) ·
https://github.com/evangel2022/Edge-AI-Runtime
