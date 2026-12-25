# Third-Party Notices — Edge AI Runtime v0.9.0

Project code: **Apache License 2.0**, Copyright 2026 Lei Meng, author Lei Meng
(evangel2022@163.com). See `../LICENSE`, `../NOTICE`, `../LICENSE_STATUS.txt`.

Third-party components remain under their own licenses and copyrights; this file and
`licenses/` provide attribution and license texts. It is not legal advice; redistributors should
confirm the applicable obligations for their distribution (including glibc LGPL, GCC runtime
exception, libunwind, musl, and Microsoft runtime/UCRT terms).

## Components in or required by the distributed binaries

1. **Rust standard library / compiler_builtins — Rust 1.100.0**
   - License: MIT OR Apache-2.0. Copyright: The Rust Project Developers.
   - Static fragments are linked into executables/shared/static libraries. Texts:
     `licenses/LICENSE-MIT`, `licenses/LICENSE-APACHE`, `licenses/rust-COPYRIGHT-library.html`.
   - Preserve copyright/license notices when redistributing.
2. **libunwind (Rust toolchain bundled static library)**
   - License: MIT OR Apache-2.0 WITH LLVM-exception (upstream LLVM libunwind; exact upstream
     version/wording should be confirmed for legal certainty).
   - Statically linked into musl shared/static artifacts. Text: `licenses/LLVM-exception.txt`.
3. **musl libc — 1.2.x (Alpine 3.25.1 toolchain)**
   - License: MIT (musl authors). Static musl executables/staticlib; host loader for musl `.so`.
   - Text: `licenses/musl-MIT.txt`; retain copyright/license notice.
4. **GNU C Library (glibc) — Ubuntu/Debian system library**
   - License: LGPL-2.1-or-later. Linux glibc variants of `.so.5`/`.so.4` and GNU CLI dynamically
     link `libc.so.6`; glibc itself is not bundled.
   - Texts: `licenses/LGPL-2.1-or-later.txt`, `licenses/ubuntu-libc6-copyright.txt`.
   - LGPL notice/source-availability obligations apply to redistribution of the glibc-linked
     binaries; no modification of glibc is made by this project.
5. **GCC runtime — libgcc_s / libstdc++ (GCC 14.2.0, Ubuntu/Debian system)**
   - License: GPL-3.0-or-later WITH GCC-exception-3.1. `libgcc_s.so.1` is a dynamic dependency of
     glibc variants; `libstdc++` is used only by the C++ validation consumer (not bundled).
   - Texts: `licenses/GCC-exception-3.1.txt`, `licenses/ubuntu-gcc-14-base-copyright.txt`.
6. **Microsoft Visual C++ Runtime (VCRUNTIME140.dll) and UCRT**
   - Proprietary Microsoft terms; **not bundled**. Windows PE binaries import the VC runtime and
     UCRT; a compatible Microsoft Visual C++ Redistributable / UCRT must be present on the target.
   - Notice: `licenses/Microsoft-VC-Runtime-NOTICE.txt`; review Microsoft redistribution terms.
7. **Microsoft Windows system DLLs** (e.g. KERNEL32, ntdll, bcryptprimitives, API-set UCRT)
   - OS components; not redistributed.
8. **Legacy ABI 4 artifacts** (Linux `.so.4`, Windows `legacy/abi4/windows/*`)
   - Same component set as above; no new third-party licenses.
9. **Edge AI Runtime v0.9.0 and 13 workspace crates**
   - Apache-2.0, Copyright 2026 Lei Meng. No third-party Rust crates are used (workspace packages
     only in `Cargo.lock`).

## Not shipped (build/validation/test only)

- MSVC Build Tools / Windows SDK; LLVM/Clang/LLD 22.1.3 (Apache-2.0 WITH LLVM-exception); QEMU
  5.1.92 (GPL-2.0-only); Valgrind 3.22 (GPL-2.0); Rust nightly/Miri (MIT/Apache-2.0); Go/actionlint;
  Alpine/Ubuntu/Debian guest rootfs images; Python test/reference stack (`requirements-lock.txt`:
  flatbuffers, ml_dtypes, numpy, onnx, onnxruntime, packaging, protobuf — dev-only, not shipped;
  upstream license metadata should be verified if a test environment is redistributed).
- These tools are not part of the binary packages; do not redistribute them with the product
  without separate compliance.

## Additional materials

- `DEPENDENCY_LICENSE_MATRIX.csv` — detailed matrix (component, version, source, license,
  obligations, NOTICE/source-offer flags, risk).
- `licenses/` — 10 license/copyright text files.
- `../SBOM/sbom.spdx.json` — SPDX 2.3 SBOM for the public source tree/package components.
