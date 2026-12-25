// SPDX-License-Identifier: Apache-2.0
//! Cross-platform capability report for P2 (0.3).
//!
//! Kept separate from P1's `CpuFeatures` struct so adding platform fields cannot
//! break existing P1 source literals or consumers.

use crate::simd::{detect_cpu_features, simd_available};

/// Detected platform and architecture capabilities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlatformFeatures {
    /// `target_os` at compile time (for example `windows`, `linux`).
    pub os: &'static str,
    /// `target_arch` at compile time (for example `x86_64`, `aarch64`, `riscv64`).
    pub arch: &'static str,
    /// x86 AVX2 runtime detection (false on other architectures).
    pub avx2: bool,
    /// x86 FMA runtime detection (false on other architectures).
    pub fma: bool,
    /// AArch64 NEON runtime detection (false on other architectures).
    pub neon: bool,
    /// RISC-V vector (RVV) runtime support. P2 does not implement RVV and
    /// stable Rust has no stable RVV runtime-detection/intrinsic API.
    pub rvv: bool,
    /// Whether `SimdMode::Auto` selects a non-scalar optimized path here.
    pub simd_available: bool,
    /// Human-readable implementation note.
    pub note: &'static str,
}

/// Collect runtime platform capabilities without executing any architecture
/// instructions that the current CPU might lack.
pub fn detect_platform_features() -> PlatformFeatures {
    let x86 = detect_cpu_features();
    #[cfg(target_arch = "aarch64")]
    let neon_flag = crate::neon::neon_available();
    #[cfg(not(target_arch = "aarch64"))]
    let neon_flag = false;
    let note = if cfg!(target_arch = "x86_64") {
        "AVX2+FMA kernels via runtime detection; generic scalar fallback always available"
    } else if cfg!(target_arch = "aarch64") {
        "NEON fast paths for Add/Mul/ReLU via runtime detection; Sigmoid/Softmax/MatMul use optimized scalar fallback (NEON MatMul prototype evaluated, not enabled)"
    } else if cfg!(target_arch = "riscv64") {
        "RV64 optimized scalar only; RVV is NOT implemented/claimed in P2"
    } else {
        "portable scalar fallback; no architecture-specific SIMD claimed"
    };
    PlatformFeatures {
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        avx2: x86.avx2,
        fma: x86.fma,
        neon: neon_flag,
        rvv: false,
        simd_available: simd_available(),
        note,
    }
}
