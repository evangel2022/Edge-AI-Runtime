# ABI Compatibility (ABI 5 / legacy ABI 4)

## 1. Current contract (0.9.0)

| Item | ABI 5 (current) | Legacy ABI 4 |
|---|---|---|
| C header | `EDGE_ABI_VERSION 5u`; 36 exported functions (incl. `edge_live_handle_count`) | pre-0.7 header; 35 functions |
| Linux shared library | `libedge_runtime_c.so.5`, SONAME `libedge_runtime_c.so.5` | `libedge_runtime_c.so.4`, SOVERSION 4 |
| Windows | `edge_runtime_c.dll` (36 exports), import lib `.dll.lib`, staticlib `.lib` | `legacy/abi4/windows/edge_runtime_c.dll` (35) |
| Handles | Opaque registered tokens; double-free/stale/wrong-type/forged/use-after-free handled deterministically; free-vs-run coordinated | Raw pointers; legacy behavior; **not safe** for double-free/stale use |
| Threads/SIMD | `edge_session_new_ex(rt, model, threads, simd_mode, flags, &err)` | same signature (35 common functions) |

Function signatures are unchanged between ABI 4 and ABI 5; ABI 5 adds `edge_live_handle_count`.
No functions were removed. There is **no ABI 6** in 0.9.0. Internal Rust crate versions are 0.9.0.

## 2. Policy

- Within ABI generation 5, existing exported symbols keep their signatures/meaning; additive
  functions are allowed (documented in release notes). Removal or signature change requires a new
  ABI generation and SONAME/SOVERSION bump.
- Linux SONAME/SOVERSION and Windows DLL naming follow the generation; do not rename or mix
  `libedge_runtime_c.so.4` and `.so.5` in one process without verifying symbol/version ownership.
- Legacy ABI 4 is kept for pre-0.7 binaries; it is not the recommended API and does not gain ABI 5
  handle-safety properties. New code must use ABI 5 (header + `.so.5`/new DLL).
- Prebuilt 0.9.0 binary packages include both generations; legacy files live under `legacy/abi4/`
  (Windows) and `.so.4` alongside `.so.5` (Linux).

## 3. Evidence (v0.9.0)

- ABI verification: ELF new 36 / legacy 35 across x86-64, aarch64, riscv64; Windows PE new 36 /
  legacy 35; header diff: 35 common + 1 added (`edge_live_handle_count`), 0 removed; SONAME/NEEDED checked.
- Runtime qualification: ABI 5 C/C++/lifecycle consumers and a legacy ABI 4 consumer on Debian
  12/13 and Ubuntu QEMU VMs; QEMU ARM64/RISC-V ABI 5 consumers (not real hardware).
- **ABI metadata correction:** earlier 0.9.0 `dist/*/manifests/c_abi_exports.txt` files listed only
  35 names (missing `edge_live_handle_count`), while the header, actual DLL/ELF exports and ABI
  verification show 36. Final v0.9.0 packages carry the corrected 36-name manifest and regenerated
  SHA256 lists; binary bytes are unchanged. The earlier frozen `dist/` is not modified.
- v0.9.0 final verification (Windows x86-64): C ABI smoke, C consumer, C lifecycle consumer and C++
  consumer compile and run against ABI 5. See the release notes/validation status for details.

## 4. Known limits

- No ELF symbol versioning (`.symver`) is used; only SONAME/SOVERSION.
- No mixed-generation same-process loading test; legacy ABI 4 is not hardened.
- Token handles are not a security capability: never expose handles across trust boundaries;
  handles can be guessed/forged (they fail deterministically, but are not authentication).
- Returned buffers are borrowed; use-after-free is undefined.
