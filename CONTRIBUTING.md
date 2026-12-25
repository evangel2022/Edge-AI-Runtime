# Contributing

Author: **Lei Meng** · Contact: **evangel2022@163.com**

Edge AI Runtime is licensed under the **Apache License, Version 2.0**. Contributions are welcome;
by submitting a contribution for inclusion in the project you agree that it is provided under the
Apache License 2.0, Section 5, unless a separate written agreement applies. A formal DCO or CLA
policy has not been adopted; the maintainer may request a sign-off before merging. Do not submit
third-party code, models, data or assets unless their license and provenance are compatible and
clearly documented.

## Before you contribute

1. Keep the Rust workspace free of third-party crates unless explicitly approved (the runtime is
   currently `std`-only).
2. Preserve ABI 5 and legacy ABI 4 compatibility. Do not change signatures or SOVERSION within an
   ABI generation; additive functions are documented in release notes.
3. Add tests for behavior/error paths. Run `cargo fmt --all -- --check`, strict Clippy
   (`cargo clippy --workspace --all-targets -- -D warnings`) and `cargo test --workspace -- --test-threads=1`.
4. Keep public docs accurate about tested platforms, QEMU vs real hardware, and known limitations.
5. Never include secrets, credentials, private paths, local logs, personal data or third-party
   confidential material in issues, PRs, tests or fixtures.
6. Security reports must follow [SECURITY.md](SECURITY.md), not public issues.

New project-owned source files should include `SPDX-License-Identifier: Apache-2.0`.

The maintainer may update this policy as the project grows; contributions are reviewed on a
best-effort basis and no support/SLA is promised. See `SUPPORT.md`.
