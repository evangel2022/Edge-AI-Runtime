# Security Policy

Author: **Lei Meng** · Contact: **evangel2022@163.com**

## Supported versions

| Version | Status |
|---|---|
| 0.9.0 | Current release; security fixes best-effort |
| < 0.9.0 | Not supported |

## Reporting a vulnerability

Report suspected vulnerabilities privately to **evangel2022@163.com** (or use GitHub private
vulnerability reporting / Security Advisory for the repository once enabled). Do not open a public
issue with exploit details. Include: affected version/ABI, platform, minimal reproducer/model,
expected vs actual behavior, impact, and whether the report concerns the Rust API, C ABI, ONNX
importer, kernels, packaging or scripts. Do not send real secrets or third-party confidential data.
No bug bounty, dedicated security team or SLA is offered; no production-hardened guarantee is made.

## Scope and security model

- ONNX importer, graph/kernel code, C ABI and packaging are in scope.
- **Threat model:** trusted models and trusted in-process callers. This runtime is **not** a sandbox
  for untrusted ONNX models, hostile FFI callers, multi-tenant workloads, side channels or untrusted
  native code. Do not load untrusted models in a security-sensitive process.
- ABI 5 handles are opaque registered tokens making double-free/stale/forged/wrong-type use
  deterministic; they are not security capabilities/authentication. Do not share handles across
  trust boundaries. Legacy ABI 4 handles are raw pointers and are **not** safe against double-free/
  stale use; use ABI 5.
- Returned output/error pointers are borrowed from their owning handle; use-after-free is undefined.
  Follow header lifetime/same-session concurrency rules.
- Models/weights may contain adversarial values; parsers enforce static shape/dtype/resource limits,
  but no fuzzing can prove safety for all inputs. Apply your own input/resource isolation.
- Prebuilt binaries are unsigned release artifacts; verify SHA256 against the published checksums.
  Production signing/KMS is not configured. Remote CI/secrets are not configured.
- Independent archive governance (three-principal identity separation / independent archive audit)
  is not complete; internal historical evidence is retained separately and is not part of this
  public package. No 24-hour soak; validation scope is documented in `docs/VALIDATION_STATUS.md`.

## Dependency security

The runtime uses no third-party Rust crates. Build/test tools and optional Python reference packages
are listed in `requirements-lock.txt` and `third-party/`; they are not bundled into the runtime.
