// SPDX-License-Identifier: Apache-2.0
use crate::kernel::KernelRegistry;

/// A named execution provider exposing kernels. P0 ships only a sequential CPU
/// backend; the trait leaves room for future SIMD, GPU, NPU and other targets.
pub trait Backend: Send + Sync {
    /// Backend family, for example `cpu`.
    fn name(&self) -> &'static str;

    /// Logical device description; never claims hardware that is not implemented.
    fn device(&self) -> &'static str;

    /// Kernels provided by this backend.
    fn kernels(&self) -> &KernelRegistry;
}
