# Known Limitations

Edge AI Runtime v0.9.0 is Apache-2.0 licensed (see `LICENSE`/`NOTICE`). This page separates
implemented/validated behavior from untested areas; absence of a feature is not a partial-support
claim. Do not treat any unlisted capability as supported.

## 1. Runtime / ONNX

- **Not full ONNX.** 14 operators only: Add, Concat, Constant, Flatten, Gemm, GlobalAveragePool,
  MatMul, Mul, ReduceMean, ReLU, Reshape, Sigmoid, Softmax, Transpose. No Conv, BatchNormalization,
  LayerNormalization, Tanh, Sub, Div, Cast, Clip, etc.
- Static shapes only; no dynamic shapes, external data, sparse tensors, quantization, Sequence/Map/
  Optional, control flow/subgraphs, local functions, training info, custom operators/domains.
- Default domain, IR 4–14, opset 13–28 for supported ops; other domains/ops rejected.
- Dtype support is per-operator (F32/I32/I64/U8); no int8 quantization path.
- Strict validation/errors are intentional; some ONNX files accepted by other runtimes may be
  rejected. Repository fixtures and negative cases are the validated scope, not all ONNX.
- No model zoo/converter/optimizer/quantizer; no GPU/NPU backend; not a service/scheduler/multi-tenant
  sandbox. Trusted models and trusted in-process callers only.

## 2. SIMD / threading

- x86-64: AVX2+FMA MatMul fast path where supported; scalar fallback otherwise.
- ARM64: NEON Add/Mul/ReLU; NEON MatMul is **not enabled** (scalar MatMul). `simd_active=1` reflects
  selected fast paths, not every operator.
- RISC-V: scalar only; **RVV is NOT_IMPLEMENTED**, `simd_active=0`.
- Thread pool covers large 2-D F32 MatMul only; no parallel graph/other-op execution; `threads=1..256`.
  Same-session concurrent calls are rejected (busy); independent sessions can run concurrently.
- Performance is environment/model-specific; no claim of superiority over ONNX Runtime.

## 3. Platform / hardware validation

- Windows x86-64: tested natively on the final release host.
- Linux x86-64 glibc/musl, Linux aarch64 and Linux riscv64: tested in **QEMU System Mode** virtual
  machines, not on physical Linux or real hardware. ARM64/RISC-V results are **QEMU only**.
- **Real ARM64 hardware: NOT RUN; real RISC-V hardware: NOT RUN; physical Linux: NOT RUN; x86 QEMU:
  NOT RUN in latest round.** No macOS, Windows ARM64 or other OS validation.
- QEMU is not real-hardware qualification. No NEON MatMul hardware performance data.

## 4. Validation gaps

- Full P4 large-MatMul concurrency under Valgrind: **PARTIAL** (timeout under QEMU+Valgrind); a
  smaller Valgrind concurrency/error-path suite passed.
- Miri, ASan+LSan, TSan full, FFI fuzz, Valgrind core/graph/C consumers and long stress are earlier
  0.9.0 qualification evidence (2026-12-24), not re-run in the final round.
- **24-hour soak NOT RUN**; only a 60-minute earlier stress (0 failures, no live-handle leak).
- Reproducible-build evidence is environment-specific; not re-run in the final round.
- Linux **builds** were not re-run this final round; Linux packages reuse validated 0.9.0 binaries
  with final metadata/license updated; Windows binaries likewise reused from validated 0.9.0 build.
  Source build/tests were executed from the final public tree on Windows. Final-round Linux
  **package install/CLI/uninstall** smoke ran in QEMU VMs (Ubuntu 24.04 glibc; Alpine 3.25 musl),
  not physical Linux; ARM64/RISC-V packages were not re-run in the final round.
- **RPM/APK NOT IMPLEMENTED**; only `.deb` (earlier Debian 13 validation) and tar/install scripts.
- No production signing/KMS, remote CI/secrets, attestations, or GitHub Release publication by the
  project: release assets are unsigned; release publication awaits owner authorization.
- **Independent archive governance (three-principal identity separation and independent archive
  audit) is not complete**; historical internal evidence is retained separately and not shipped.
- Heuristic secret scanning is not an absolute security guarantee; no privacy/data-processing
  guarantees; CLI/tests may print model paths/errors to your console.

## 5. ABI / packaging

- ABI 5 token handles are not authentication; do not share handles across trust boundaries.
- Legacy ABI 4 handles are raw pointers and unsafe against double-free/stale use.
- No `.symver`, no combined ABI 4+5 same-process load matrix.
- Earlier dist export manifest was stale (35 vs actual 36); final packages include the corrected
  `manifests/c_abi_exports.txt` (36) and regenerated checksums; binary bytes unchanged.
- Binary packages do not bundle test models; source tree includes test models. Python requirements
  are optional dev/test dependencies and not shipped in runtime packages.
- `f32` output comparisons/tolerances depend on model/CPU; not a bit-exact guarantee across all
  hardware/toolchains.

## 6. License / commercial

- Project code is Apache-2.0 (see `LICENSE`/`NOTICE`). Third-party components remain under their own
  licenses; see `third-party/`. This is not legal advice; users redistributing binaries should
  review the third-party obligations for their distribution (glibc/LGPL, GCC exception, libunwind,
  musl, Microsoft runtime/UCRT) and applicable export/trademark rules.
- No commercial support contract, SLA or warranty is offered. No trademark registration/clearance
  has been asserted.
