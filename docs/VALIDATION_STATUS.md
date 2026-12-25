# Validation Status — Edge AI Runtime v0.9.0

This page separates **final release round tests** from **earlier 0.9.0 qualification evidence reused**
and **not run** items. Exact commands/logs are in the release review evidence (internal, not shipped
in the public package). Public scope is summarized here and in `docs/KNOWN_LIMITATIONS.md`.

## Final release round (Windows x86-64 host + Linux QEMU package smoke)

- `cargo fmt --all -- --check`, strict Clippy (`-D warnings`), full Rust workspace tests (96), release
  build (`edge-capi`, `edge-cli`, `edge-cross`), Python fixture/ABI tests (11).
- C ABI smoke, C ABI consumer, C lifecycle consumer, C++ consumer compiled and executed; Windows
  install → `edge-cli --version` → tiny inference → uninstall (no residual prefix).
- Final Linux package install/CLI/tiny-inference/uninstall smoke in QEMU VMs: Ubuntu 24.04 glibc
  package and Alpine 3.25 musl package (install exit 0, `edge-cli 0.9.0`, `status=ok`, LICENSE/NOTICE
  installed, uninstall removed the prefix); **QEMU only, not physical Linux**. Two first-round
  package bugs (CRLF in generated `install.sh`; Linux uninstall leaving empty prefix directories)
  were found by this smoke, fixed, and re-run to PASS.
- ABI 5 actual export verification (36 new / 35 legacy), SONAME/SOVERSION checks; source tree /
  package / archive / asset SHA256 verification; heuristic secrets/local-environment scan.

## Earlier 0.9.0 qualification evidence (reused; not re-run in the final round)

- Miri 21/21; ASan+LSan 10 tests; TSan full 211.10 s (0 races); FFI fuzz 6000 ops + 40 concurrency
  rounds; Valgrind core/graph (15) + C/C++ lifecycle/legacy consumers (4) + small concurrency suite.
- Reproducible-build evidence (Windows `/Brepro`, Linux double builds); Debian 12/13, Ubuntu 24.04,
  Alpine QEMU VMs; ARM64/RISC-V QEMU; atomic upgrade/rollback; Debian 13 `.deb`; 60-minute stress.
- Evidence date: 2026-12-24; these are not presented as final-round tests.

## Not run / partial

- **P4 large-MatMul Valgrind: PARTIAL** (timeout in QEMU; smaller concurrency suite passed instead).
- **24-hour soak: NOT RUN** (only earlier 60-minute stress).
- **Real ARM64 and RISC-V hardware: NOT RUN**; **physical Linux: NOT RUN**; x86 QEMU not run.
- **RPM/APK: NOT IMPLEMENTED**; production signing/KMS and remote CI: **NOT CONFIGURED**.
- **Independent archive governance (three-principal identity separation / independent archive audit):
  NOT COMPLETED**; disclosed as a governance limitation, not a runtime feature.
- Linux **builds** were validated in earlier QEMU work, not re-run in the final round; Linux
  **package install/CLI/uninstall** was re-run in final-round QEMU VMs (see above). Physical Linux
  remains NOT RUN.

## ABI metadata note

Earlier `dist` packages shipped a stale `manifests/c_abi_exports.txt` (35 names, missing
`edge_live_handle_count`); the header, actual DLL/ELF exports and ABI verification show 36. Final
v0.9.0 packages carry the corrected 36-name manifest and regenerated SHA256 lists; binary bytes are
unchanged. See `docs/ABI_COMPATIBILITY.md` and `ABI_MANIFEST_CORRECTION.md` in packages.
