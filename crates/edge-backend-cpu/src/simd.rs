// SPDX-License-Identifier: Apache-2.0
//! Runtime-dispatched x86_64 AVX2+FMA kernels.
//!
//! Every public entry point in this module is guarded by a runtime CPU feature
//! check in `optimized.rs`. `SimdMode::Auto` selects AVX2 only when both AVX2
//! and FMA are reported by `std::is_x86_feature_detected!`; all other targets
//! and CPUs use the scalar implementations. These functions are never called
//! merely because the crate was compiled on an x86_64 host.

/// Backend SIMD selection. `Auto` enables AVX2+FMA only with runtime support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SimdMode {
    /// Detect CPU features at runtime; fall back to scalar when unavailable.
    #[default]
    Auto,
    /// Use the optimized scalar loops and generic scalar fallback kernels.
    Scalar,
}

/// CPU SIMD features relevant to this backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuFeatures {
    /// AVX2 256-bit integer/float operations.
    pub avx2: bool,
    /// Fused multiply-add.
    pub fma: bool,
    /// AVX-512 foundation (reported for diagnostics; not used by P1 kernels).
    pub avx512f: bool,
}

/// Detect CPU features with Rust's standard runtime feature detection.
pub fn detect_cpu_features() -> CpuFeatures {
    #[cfg(target_arch = "x86_64")]
    {
        CpuFeatures {
            avx2: std::is_x86_feature_detected!("avx2"),
            fma: std::is_x86_feature_detected!("fma"),
            avx512f: std::is_x86_feature_detected!("avx512f"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        CpuFeatures::default()
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn avx2_fma_available() -> bool {
    let features = detect_cpu_features();
    cfg!(target_arch = "x86_64") && features.avx2 && features.fma
}

/// True when `SimdMode::Auto` should select architecture-specific fast paths.
/// x86_64 requires AVX2+FMA; aarch64 requires NEON runtime detection; other
/// architectures stay on the optimized scalar loops.
#[cfg(target_arch = "x86_64")]
pub(crate) fn simd_available() -> bool {
    avx2_fma_available()
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn simd_available() -> bool {
    crate::neon::neon_available()
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) fn simd_available() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn add_f32(left: &[f32], right: &[f32], output: &mut [f32]) {
        unsafe {
            let length = output.len();
            let mut index = 0usize;
            while index + 8 <= length {
                let a = _mm256_loadu_ps(left.as_ptr().add(index));
                let b = _mm256_loadu_ps(right.as_ptr().add(index));
                _mm256_storeu_ps(output.as_mut_ptr().add(index), _mm256_add_ps(a, b));
                index += 8;
            }
            while index < length {
                output[index] = left[index] + right[index];
                index += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn mul_f32(left: &[f32], right: &[f32], output: &mut [f32]) {
        unsafe {
            let length = output.len();
            let mut index = 0usize;
            while index + 8 <= length {
                let a = _mm256_loadu_ps(left.as_ptr().add(index));
                let b = _mm256_loadu_ps(right.as_ptr().add(index));
                _mm256_storeu_ps(output.as_mut_ptr().add(index), _mm256_mul_ps(a, b));
                index += 8;
            }
            while index < length {
                output[index] = left[index] * right[index];
                index += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn relu_f32(input: &[f32], output: &mut [f32]) {
        unsafe {
            let length = output.len();
            let zero = _mm256_setzero_ps();
            let mut index = 0usize;
            while index + 8 <= length {
                let x = _mm256_loadu_ps(input.as_ptr().add(index));
                // MAXPS returns the second operand when either lane is NaN, so
                // this preserves the documented scalar rule NaN -> +0.0.
                let y = _mm256_max_ps(x, zero);
                _mm256_storeu_ps(output.as_mut_ptr().add(index), y);
                index += 8;
            }
            while index < length {
                let x = input[index];
                output[index] = if x > 0.0 { x } else { 0.0 };
                index += 1;
            }
        }
    }

    /// exp(x) for x <= 0. Range reduction r = x - n*ln2, n = round(x/log2),
    /// degree-7 Taylor polynomial, and exponent-bit scaling by 2^n.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn exp_nonpositive(x: __m256) -> __m256 {
        let minimum = _mm256_set1_ps(-87.0);
        let underflow = _mm256_cmp_ps::<_CMP_LT_OQ>(x, minimum);
        let x = _mm256_max_ps(x, minimum);
        let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
        let n = _mm256_cvtps_epi32(_mm256_mul_ps(x, log2e));
        let nf = _mm256_cvtepi32_ps(n);
        let ln2_hi = _mm256_set1_ps(0.693_145_75);
        let ln2_lo = _mm256_set1_ps(1.428_606_8e-6);
        let r = _mm256_fnmadd_ps(nf, ln2_lo, _mm256_fnmadd_ps(nf, ln2_hi, x));
        let mut poly = _mm256_set1_ps(1.0 / 5040.0);
        poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.0 / 720.0));
        poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.0 / 120.0));
        poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.0 / 24.0));
        poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.0 / 6.0));
        poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(0.5));
        poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.0));
        poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(1.0));
        let exponent = _mm256_slli_epi32::<23>(_mm256_add_epi32(n, _mm256_set1_epi32(127)));
        let scale = _mm256_castsi256_ps(exponent);
        let result = _mm256_mul_ps(poly, scale);
        _mm256_andnot_ps(underflow, result)
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn horizontal_sum(value: __m256) -> f32 {
        let mut lanes = [0.0f32; 8];
        unsafe {
            _mm256_storeu_ps(lanes.as_mut_ptr(), value);
            lanes.iter().copied().sum()
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn horizontal_max(value: __m256) -> f32 {
        let mut lanes = [f32::NEG_INFINITY; 8];
        unsafe {
            _mm256_storeu_ps(lanes.as_mut_ptr(), value);
            lanes.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn sigmoid_f32(input: &[f32], output: &mut [f32]) {
        unsafe {
            let length = output.len();
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let sign_mask = _mm256_set1_ps(-0.0);
            let mut index = 0usize;
            while index + 8 <= length {
                let x = _mm256_loadu_ps(input.as_ptr().add(index));
                let negative_abs = _mm256_xor_ps(_mm256_andnot_ps(sign_mask, x), sign_mask);
                let exponential = exp_nonpositive(negative_abs);
                let denominator = _mm256_add_ps(one, exponential);
                let positive = _mm256_div_ps(one, denominator);
                let negative = _mm256_div_ps(exponential, denominator);
                let nonnegative = _mm256_cmp_ps::<_CMP_GE_OQ>(x, zero);
                let result = _mm256_blendv_ps(negative, positive, nonnegative);
                _mm256_storeu_ps(output.as_mut_ptr().add(index), result);
                index += 8;
            }
            while index < length {
                output[index] = crate::unary::stable_sigmoid(input[index]);
                index += 1;
            }
            for lane in 0..length {
                if input[lane].is_nan() {
                    output[lane] = f32::NAN;
                }
            }
        }
    }

    /// Softmax on one contiguous row. Returns false when the row contains
    /// non-finite values or is too short; the caller then uses the scalar
    /// reference path to preserve NaN/Inf/-Inf rules exactly.
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn softmax_row(input: &[f32], output: &mut [f32]) -> bool {
        unsafe {
            let length = input.len();
            if length < 16 || output.len() != length {
                return false;
            }
            if !input.iter().all(|value| value.is_finite()) {
                return false;
            }
            let mut maximum = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut index = 0usize;
            while index + 8 <= length {
                let x = _mm256_loadu_ps(input.as_ptr().add(index));
                maximum = _mm256_max_ps(maximum, x);
                index += 8;
            }
            let mut max_value = horizontal_max(maximum);
            while index < length {
                max_value = max_value.max(input[index]);
                index += 1;
            }
            let max_vector = _mm256_set1_ps(max_value);
            let mut sum_vector = _mm256_setzero_ps();
            index = 0;
            while index + 8 <= length {
                let x = _mm256_loadu_ps(input.as_ptr().add(index));
                let exponential = exp_nonpositive(_mm256_sub_ps(x, max_vector));
                _mm256_storeu_ps(output.as_mut_ptr().add(index), exponential);
                sum_vector = _mm256_add_ps(sum_vector, exponential);
                index += 8;
            }
            let mut sum = horizontal_sum(sum_vector);
            while index < length {
                let value = (input[index] - max_value).exp();
                output[index] = value;
                sum += value;
                index += 1;
            }
            if !sum.is_finite() || sum == 0.0 {
                return false;
            }
            let sum_vector = _mm256_set1_ps(sum);
            index = 0;
            while index + 8 <= length {
                let exponential = _mm256_loadu_ps(output.as_ptr().add(index));
                _mm256_storeu_ps(
                    output.as_mut_ptr().add(index),
                    _mm256_div_ps(exponential, sum_vector),
                );
                index += 8;
            }
            while index < length {
                output[index] /= sum;
                index += 1;
            }
            true
        }
    }

    /// Compute rows `row_start..row_end` of C[M,N] = A[M,K] * B[K,N].
    /// `output` has exactly `(row_end-row_start)*n` elements and is overwritten.
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn matmul_rows(
        a: &[f32],
        b: &[f32],
        output: &mut [f32],
        row_start: usize,
        row_end: usize,
        k: usize,
        n: usize,
    ) {
        unsafe {
            let local_rows = row_end - row_start;
            debug_assert_eq!(output.len(), local_rows * n);
            let mut local_row = 0usize;
            // Four-row by eight-column register blocking reuses each B vector
            // four times and exposes independent FMA chains for ILP. This is
            // the P1 MatMul tiling/blocking step on top of P0's i-k-j loops.
            while local_row + 4 <= local_rows {
                let row0 = row_start + local_row;
                let a0 = a.as_ptr().add(row0 * k);
                let a1 = a.as_ptr().add((row0 + 1) * k);
                let a2 = a.as_ptr().add((row0 + 2) * k);
                let a3 = a.as_ptr().add((row0 + 3) * k);
                let c0 = output.as_mut_ptr().add(local_row * n);
                let c1 = output.as_mut_ptr().add((local_row + 1) * n);
                let c2 = output.as_mut_ptr().add((local_row + 2) * n);
                let c3 = output.as_mut_ptr().add((local_row + 3) * n);
                let mut column = 0usize;
                while column + 8 <= n {
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    let mut acc2 = _mm256_setzero_ps();
                    let mut acc3 = _mm256_setzero_ps();
                    for inner in 0..k {
                        let b_value = _mm256_loadu_ps(b.as_ptr().add(inner * n + column));
                        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(*a0.add(inner)), b_value, acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(*a1.add(inner)), b_value, acc1);
                        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(*a2.add(inner)), b_value, acc2);
                        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(*a3.add(inner)), b_value, acc3);
                    }
                    _mm256_storeu_ps(c0.add(column), acc0);
                    _mm256_storeu_ps(c1.add(column), acc1);
                    _mm256_storeu_ps(c2.add(column), acc2);
                    _mm256_storeu_ps(c3.add(column), acc3);
                    column += 8;
                }
                while column < n {
                    let mut sum0 = 0.0f32;
                    let mut sum1 = 0.0f32;
                    let mut sum2 = 0.0f32;
                    let mut sum3 = 0.0f32;
                    for inner in 0..k {
                        let b_value = *b.as_ptr().add(inner * n + column);
                        sum0 += *a0.add(inner) * b_value;
                        sum1 += *a1.add(inner) * b_value;
                        sum2 += *a2.add(inner) * b_value;
                        sum3 += *a3.add(inner) * b_value;
                    }
                    *c0.add(column) = sum0;
                    *c1.add(column) = sum1;
                    *c2.add(column) = sum2;
                    *c3.add(column) = sum3;
                    column += 1;
                }
                local_row += 4;
            }
            while local_row < local_rows {
                let row = row_start + local_row;
                let a_row = a.as_ptr().add(row * k);
                let c_row = output.as_mut_ptr().add(local_row * n);
                let mut column = 0usize;
                while column + 8 <= n {
                    let mut accumulator = _mm256_setzero_ps();
                    for inner in 0..k {
                        let a_value = _mm256_set1_ps(*a_row.add(inner));
                        let b_value = _mm256_loadu_ps(b.as_ptr().add(inner * n + column));
                        accumulator = _mm256_fmadd_ps(a_value, b_value, accumulator);
                    }
                    _mm256_storeu_ps(c_row.add(column), accumulator);
                    column += 8;
                }
                while column < n {
                    let mut sum = 0.0f32;
                    for inner in 0..k {
                        sum += *a_row.add(inner) * *b.as_ptr().add(inner * n + column);
                    }
                    *c_row.add(column) = sum;
                    column += 1;
                }
                local_row += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn add_f32(left: &[f32], right: &[f32], output: &mut [f32]) {
    unsafe { x86::add_f32(left, right, output) }
}

#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn add_f32(left: &[f32], right: &[f32], output: &mut [f32]) {
    unsafe { crate::neon::add_f32(left, right, output) }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) unsafe fn add_f32(left: &[f32], right: &[f32], output: &mut [f32]) {
    for index in 0..output.len() {
        output[index] = left[index] + right[index];
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn mul_f32(left: &[f32], right: &[f32], output: &mut [f32]) {
    unsafe { x86::mul_f32(left, right, output) }
}

#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn mul_f32(left: &[f32], right: &[f32], output: &mut [f32]) {
    unsafe { crate::neon::mul_f32(left, right, output) }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) unsafe fn mul_f32(left: &[f32], right: &[f32], output: &mut [f32]) {
    for index in 0..output.len() {
        output[index] = left[index] * right[index];
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn relu_f32(input: &[f32], output: &mut [f32]) {
    unsafe { x86::relu_f32(input, output) }
}

#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn relu_f32(input: &[f32], output: &mut [f32]) {
    unsafe { crate::neon::relu_f32(input, output) }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) unsafe fn relu_f32(input: &[f32], output: &mut [f32]) {
    for index in 0..output.len() {
        let value = input[index];
        output[index] = if value > 0.0 { value } else { 0.0 };
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn sigmoid_f32(input: &[f32], output: &mut [f32]) {
    unsafe { x86::sigmoid_f32(input, output) }
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) unsafe fn sigmoid_f32(input: &[f32], output: &mut [f32]) {
    for index in 0..output.len() {
        output[index] = crate::unary::stable_sigmoid(input[index]);
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn softmax_row(input: &[f32], output: &mut [f32]) -> bool {
    unsafe { x86::softmax_row(input, output) }
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) unsafe fn softmax_row(_input: &[f32], _output: &mut [f32]) -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn matmul_rows(
    a: &[f32],
    b: &[f32],
    output: &mut [f32],
    row_start: usize,
    row_end: usize,
    k: usize,
    n: usize,
) {
    unsafe { x86::matmul_rows(a, b, output, row_start, row_end, k, n) }
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) unsafe fn matmul_rows(
    a: &[f32],
    b: &[f32],
    output: &mut [f32],
    row_start: usize,
    row_end: usize,
    k: usize,
    n: usize,
) {
    for local_row in 0..(row_end - row_start) {
        let row = row_start + local_row;
        for column in 0..n {
            let mut sum = 0.0f32;
            for inner in 0..k {
                sum += a[row * k + inner] * b[inner * n + column];
            }
            output[local_row * n + column] = sum;
        }
    }
}
