// SPDX-License-Identifier: Apache-2.0
use crate::binary::BinaryKernel;
use crate::matmul::MatMulKernel;
use crate::optimized::{OptimizedKernel, OptimizedKind};
use crate::p1_kernels::register_p1_kernels;
use crate::restore::IdentityKernel;
use crate::simd::{detect_cpu_features, simd_available, CpuFeatures, SimdMode};
use crate::softmax::SoftmaxKernel;
use crate::unary::{ReluKernel, SigmoidKernel};
use edge_core::Result;
use edge_engine::{Backend, Kernel, KernelRegistry};
use std::sync::Arc;

/// CPU backend with P0 reference fallbacks and P1 optimized kernels.
///
/// `new()` selects AVX2+FMA at runtime when available and otherwise uses the
/// optimized scalar loops plus generic scalar fallback kernels. `with_simd_mode`
/// lets benchmarks select the scalar-optimized variant explicitly.
pub struct CpuBackend {
    kernels: KernelRegistry,
    name: &'static str,
    device: &'static str,
    simd_mode: SimdMode,
    simd_active: bool,
    features: CpuFeatures,
}

impl CpuBackend {
    /// Build the CPU backend in runtime-detected `Auto` SIMD mode.
    pub fn new() -> Result<Self> {
        Self::with_simd_mode(SimdMode::Auto)
    }

    /// Build the CPU backend with an explicit SIMD selection.
    pub fn with_simd_mode(mode: SimdMode) -> Result<Self> {
        let features = detect_cpu_features();
        let simd_active = mode == SimdMode::Auto && simd_available();
        let mut kernels = KernelRegistry::new();
        let add_scalar: Arc<dyn Kernel> = Arc::new(BinaryKernel::add());
        let mul_scalar: Arc<dyn Kernel> = Arc::new(BinaryKernel::mul());
        let relu_scalar: Arc<dyn Kernel> = Arc::new(ReluKernel);
        let sigmoid_scalar: Arc<dyn Kernel> = Arc::new(SigmoidKernel);
        let softmax_scalar: Arc<dyn Kernel> = Arc::new(SoftmaxKernel);
        let matmul_scalar: Arc<dyn Kernel> = Arc::new(MatMulKernel);
        kernels.register(
            "Add",
            Arc::new(OptimizedKernel::new(
                OptimizedKind::Add,
                simd_active,
                add_scalar,
            )),
        )?;
        kernels.register(
            "Mul",
            Arc::new(OptimizedKernel::new(
                OptimizedKind::Mul,
                simd_active,
                mul_scalar,
            )),
        )?;
        kernels.register(
            "MatMul",
            Arc::new(OptimizedKernel::new(
                OptimizedKind::MatMul,
                simd_active,
                matmul_scalar,
            )),
        )?;
        kernels.register(
            "ReLU",
            Arc::new(OptimizedKernel::new(
                OptimizedKind::ReLU,
                simd_active,
                relu_scalar,
            )),
        )?;
        kernels.register(
            "Sigmoid",
            Arc::new(OptimizedKernel::new(
                OptimizedKind::Sigmoid,
                simd_active,
                sigmoid_scalar,
            )),
        )?;
        kernels.register(
            "Softmax",
            Arc::new(OptimizedKernel::new(
                OptimizedKind::Softmax,
                simd_active,
                softmax_scalar,
            )),
        )?;
        kernels.register("Identity", Arc::new(IdentityKernel))?;
        register_p1_kernels(&mut kernels)?;
        Ok(Self {
            kernels,
            name: "cpu",
            // Kept identical for P0 ABI/docs continuity. The backend now has
            // optimized scalar and parallel execution paths.
            device: "cpu-sequential",
            simd_mode: mode,
            simd_active,
            features,
        })
    }

    /// True when P1 AVX2+FMA kernels are active for this backend instance.
    pub fn simd_active(&self) -> bool {
        self.simd_active
    }

    /// Configured SIMD selection mode.
    pub fn simd_mode(&self) -> SimdMode {
        self.simd_mode
    }

    /// Runtime CPU feature report collected at backend construction.
    pub fn features(&self) -> CpuFeatures {
        self.features
    }

    /// P2-CONTINUE: name of the architecture-specific optimized path selected
    /// for this backend instance. Used as execution evidence in cross-arch
    /// validation; it does not by itself prove every kernel ran that path.
    pub fn kernel_path(&self) -> &'static str {
        if !self.simd_active {
            "scalar-optimized"
        } else if cfg!(target_arch = "x86_64") {
            "x86-avx2-fma"
        } else if cfg!(target_arch = "aarch64") {
            "aarch64-neon-add-mul-relu"
        } else {
            "simd-optimized"
        }
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        self.name
    }

    fn device(&self) -> &'static str {
        self.device
    }

    fn kernels(&self) -> &KernelRegistry {
        &self.kernels
    }
}
