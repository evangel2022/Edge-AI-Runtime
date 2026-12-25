// SPDX-License-Identifier: Apache-2.0
//! Sequential CPU backend for the seven P0 operators.
//!
//! Kernels are safe Rust and have no dependency on another inference runtime.
//! The backend reports `threads=1`; no SIMD, GPU or NPU claims are made.

#![forbid(unsafe_op_in_unsafe_fn)]

mod binary;
mod matmul;
mod neon;
mod optimized;
mod p1_kernels;
mod platform;
mod registry;
mod restore;
mod simd;
mod softmax;
mod unary;

pub use platform::{detect_platform_features, PlatformFeatures};
pub use registry::CpuBackend;
pub use simd::{detect_cpu_features, CpuFeatures, SimdMode};

pub(crate) fn ensure_no_attributes(attributes: &edge_ops::Attributes) -> edge_core::Result<()> {
    if let Some((name, _)) = attributes.iter().next() {
        return Err(edge_core::Error::Operator(format!(
            "this CPU kernel does not accept attribute '{name}'"
        )));
    }
    Ok(())
}

pub(crate) fn product(values: &[usize]) -> edge_core::Result<usize> {
    let mut result = 1usize;
    for &value in values {
        result = result.checked_mul(value).ok_or_else(|| {
            edge_core::Error::InvalidShape("tensor element count overflow".into())
        })?;
    }
    Ok(result)
}
