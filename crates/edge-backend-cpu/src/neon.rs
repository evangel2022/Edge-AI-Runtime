// SPDX-License-Identifier: Apache-2.0
//! AArch64 NEON kernels (P2). Compiled only for aarch64.
//!
//! NEON is mandatory in the ARMv8-A AArch64 baseline, but P2 still performs
//! runtime feature detection and uses `SimdMode::Scalar` to force the scalar
//! reference. Add/Mul/ReLU have NEON fast paths; Sigmoid, Softmax and MatMul
//! intentionally remain on the optimized scalar fallback in P2.

#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;

pub(crate) fn neon_available() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn add_f32(left: &[f32], right: &[f32], output: &mut [f32]) {
    unsafe {
        let length = output.len();
        let mut index = 0usize;
        while index + 4 <= length {
            let a = vld1q_f32(left.as_ptr().add(index));
            let b = vld1q_f32(right.as_ptr().add(index));
            vst1q_f32(output.as_mut_ptr().add(index), vaddq_f32(a, b));
            index += 4;
        }
        while index < length {
            output[index] = left[index] + right[index];
            index += 1;
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn mul_f32(left: &[f32], right: &[f32], output: &mut [f32]) {
    unsafe {
        let length = output.len();
        let mut index = 0usize;
        while index + 4 <= length {
            let a = vld1q_f32(left.as_ptr().add(index));
            let b = vld1q_f32(right.as_ptr().add(index));
            vst1q_f32(output.as_mut_ptr().add(index), vmulq_f32(a, b));
            index += 4;
        }
        while index < length {
            output[index] = left[index] * right[index];
            index += 1;
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn relu_f32(input: &[f32], output: &mut [f32]) {
    unsafe {
        let length = output.len();
        let zero = vdupq_n_f32(0.0);
        let mut index = 0usize;
        while index + 4 <= length {
            let value = vld1q_f32(input.as_ptr().add(index));
            // `vcgtq_f32` is false for NaN and negative values, so vbsl
            // reproduces the scalar `if value > 0 { value } else { 0 }`
            // semantics (including NaN -> +0 and -0 -> +0).
            let positive = vcgtq_f32(value, zero);
            let selected = vbslq_f32(positive, value, zero);
            vst1q_f32(output.as_mut_ptr().add(index), selected);
            index += 4;
        }
        while index < length {
            let value = input[index];
            output[index] = if value > 0.0 { value } else { 0.0 };
            index += 1;
        }
    }
}

#[allow(dead_code)]
#[target_feature(enable = "neon")]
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
        // P3: four-row x four-column NEON FMA microkernel. Each B vector is
        // reused by four rows and exposes independent FMA chains.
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
            while column + 4 <= n {
                let mut acc0 = vdupq_n_f32(0.0);
                let mut acc1 = vdupq_n_f32(0.0);
                let mut acc2 = vdupq_n_f32(0.0);
                let mut acc3 = vdupq_n_f32(0.0);
                for inner in 0..k {
                    let b_value = vld1q_f32(b.as_ptr().add(inner * n + column));
                    acc0 = vfmaq_f32(acc0, vdupq_n_f32(*a0.add(inner)), b_value);
                    acc1 = vfmaq_f32(acc1, vdupq_n_f32(*a1.add(inner)), b_value);
                    acc2 = vfmaq_f32(acc2, vdupq_n_f32(*a2.add(inner)), b_value);
                    acc3 = vfmaq_f32(acc3, vdupq_n_f32(*a3.add(inner)), b_value);
                }
                vst1q_f32(c0.add(column), acc0);
                vst1q_f32(c1.add(column), acc1);
                vst1q_f32(c2.add(column), acc2);
                vst1q_f32(c3.add(column), acc3);
                column += 4;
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
            while column + 4 <= n {
                let mut acc = vdupq_n_f32(0.0);
                for inner in 0..k {
                    let b_value = vld1q_f32(b.as_ptr().add(inner * n + column));
                    acc = vfmaq_f32(acc, vdupq_n_f32(*a_row.add(inner)), b_value);
                }
                vst1q_f32(c_row.add(column), acc);
                column += 4;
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
