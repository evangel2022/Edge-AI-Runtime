# Changelog

## 0.9.0 — First Official Open Source Release (2026-12-25)

**License:** Apache License 2.0 · **Author:** Lei Meng · **Contact:** evangel2022@163.com

### Highlights

- **ABI 5 with opaque registered handles:** deterministic handling of double-free, stale, forged and
  wrong-type handles; coordinated free-vs-run; runtime/model free before session; deterministic
  same-session busy rejection; `edge_live_handle_count`. 36 ABI 5 exports; legacy ABI 4 (35 exports)
  retained for pre-0.7 binaries on Linux (`.so.4`) and Windows (`legacy/abi4/windows/`).
- **14 ONNX operators** with a strict static-shape importer (IR 4–14, opset 13–28 for supported ops;
  F32/I32/I64/U8 where applicable): Add, Concat, Constant, Flatten, Gemm, GlobalAveragePool, MatMul,
  Mul, ReduceMean, ReLU, Reshape, Sigmoid, Softmax, Transpose. Unsupported features fail explicitly.
- **Portable CPU execution:** x86-64 AVX2+FMA MatMul fast path with scalar fallback; ARM64 NEON
  Add/Mul/ReLU (NEON MatMul not enabled); RISC-V scalar (RVV not implemented); optional thread pool
  for large 2-D F32 MatMul.
- **Multiple integration surfaces:** Rust workspace crates, C ABI 5, CLI (`edge-cli`), cross-arch
  benchmark (`edge-cross`), fuzzer (`edge-fuzz`), allocator probe (`edge-alloc-probe`).
- **Production-minded validation:** 96 Rust tests + 11 Python tests in the final release round;
  C/C++/lifecycle consumers; Windows install/uninstall; Linux glibc/musl package install/CLI/uninstall
  smoke in QEMU VMs; ABI 36/35 verification. Earlier 0.9.0
  qualification evidence (reused, not re-run in the final round): Miri 21, ASan+LSan 10 tests,
  TSan full 211.10 s, FFI fuzz 6000 ops + 40 concurrency rounds, Valgrind suites, Debian 12/13,
  Ubuntu 24.04, Alpine, ARM64/RISC-V QEMU, atomic upgrade/rollback, Debian 13 .deb, 60 min stress.
  The full P4 large-MatMul Valgrind run remains partial (timeout in QEMU).

### Packaging for v0.9.0

- Windows x86-64, Linux x86-64 glibc, Linux x86-64 musl, Linux aarch64, Linux riscv64 packages;
  source `.tar.gz`/`.zip`; SDK (headers/examples) archive; SBOM; LICENSE/NOTICE; third-party notices;
  SHA256SUMS. Linux x86-64 glibc and musl variants are separate packages in this final release.
- Final assets have freshly generated SHA256 lists (not carried over from earlier pre-release builds).
- Corrected ABI export manifest: earlier dist `manifests/c_abi_exports.txt` listed 35 names (missing
  `edge_live_handle_count`); actual DLL/ELF exports and header are 36. Final packages carry the
  corrected 36-name manifest; binary bytes are unchanged. See `ABI_MANIFEST_CORRECTION.md` in packages.

### License and rights

- Project code is licensed under the Apache License, Version 2.0 (`LICENSE`, `NOTICE`,
  `LICENSE_STATUS.txt`; SPDX headers in project source). Copyright 2026 Lei Meng.
- Third-party components remain under their own licenses; see `third-party/`.

### Known limitations

24-hour soak not run; real ARM64/RISC-V hardware not validated; physical Linux not validated; RPM/APK
not implemented; production signing/KMS and remote CI not configured; independent archive governance
(three-principal identity separation) not completed; full P4 large-MatMul Valgrind partial. Not a full
ONNX runtime; trusted models and in-process callers only. See `docs/KNOWN_LIMITATIONS.md`.

## Earlier 0.x development

0.6.0–0.8.0 development history is retained in the project's internal immutable archive; those
internal reports are not part of the public source distribution.
