// SPDX-License-Identifier: Apache-2.0
//! P1 optimized wrappers around the P0 scalar reference kernels.
//!
//! Eligibility checks happen before any output write. Any unsupported dtype,
//! rank, layout, attribute, shape pattern or non-finite Softmax input falls
//! back to the original scalar kernel, preserving P0 error and NaN/Inf rules.

use crate::{product, simd};
use edge_core::{Error, Result, Tensor};
use edge_engine::{parallel_map, parallel_worker_count, Kernel, KernelContext, PARALLEL_MIN_WORK};
use edge_ops::{matmul_shape, normalize_softmax_axis, softmax_axis, AttributeValue};
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
pub(crate) enum OptimizedKind {
    Add,
    Mul,
    ReLU,
    Sigmoid,
    Softmax,
    MatMul,
}

pub(crate) struct OptimizedKernel {
    kind: OptimizedKind,
    use_simd: bool,
    scalar: Arc<dyn Kernel>,
}

impl OptimizedKernel {
    pub(crate) fn new(kind: OptimizedKind, use_simd: bool, scalar: Arc<dyn Kernel>) -> Self {
        Self {
            kind,
            use_simd,
            scalar,
        }
    }

    fn binary(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
        multiply: bool,
    ) -> Result<bool> {
        if !context.attributes.is_empty() || inputs.len() != 2 || outputs.len() != 1 {
            return Ok(false);
        }
        let left = &inputs[0];
        let right = &inputs[1];
        let output = &mut outputs[0];
        if left.dtype() != edge_core::DType::F32
            || right.dtype() != edge_core::DType::F32
            || output.dtype() != edge_core::DType::F32
            || left.shape() != right.shape()
            || output.shape() != left.shape()
            || !left.is_contiguous()
            || !right.is_contiguous()
            || !output.is_contiguous()
        {
            return Ok(false);
        }
        let count = left.num_elements();
        if count == 0 {
            return Ok(true);
        }
        let left_data = left.as_f32()?;
        let right_data = right.as_f32()?;
        let output_data = output.as_f32_mut()?;
        if self.use_simd {
            // SAFETY: AVX2+FMA was checked at backend construction; all slices
            // are contiguous and equal length.
            unsafe {
                if multiply {
                    simd::mul_f32(left_data, right_data, output_data);
                } else {
                    simd::add_f32(left_data, right_data, output_data);
                }
            }
        } else if multiply {
            for index in 0..count {
                output_data[index] = left_data[index] * right_data[index];
            }
        } else {
            for index in 0..count {
                output_data[index] = left_data[index] + right_data[index];
            }
        }
        Ok(true)
    }

    fn unary_f32(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
        sigmoid: bool,
    ) -> Result<bool> {
        if !context.attributes.is_empty() || inputs.len() != 1 || outputs.len() != 1 {
            return Ok(false);
        }
        let input = &inputs[0];
        let output = &mut outputs[0];
        if input.dtype() != edge_core::DType::F32
            || output.dtype() != edge_core::DType::F32
            || input.shape() != output.shape()
            || !input.is_contiguous()
            || !output.is_contiguous()
        {
            return Ok(false);
        }
        let count = input.num_elements();
        if count == 0 {
            return Ok(true);
        }
        let input_data = input.as_f32()?;
        let output_data = output.as_f32_mut()?;
        if self.use_simd {
            // SAFETY: AVX2+FMA runtime support was verified for this backend.
            unsafe {
                if sigmoid {
                    simd::sigmoid_f32(input_data, output_data);
                } else {
                    simd::relu_f32(input_data, output_data);
                }
            }
        } else if sigmoid {
            for index in 0..count {
                output_data[index] = crate::unary::stable_sigmoid(input_data[index]);
            }
        } else {
            for index in 0..count {
                let value = input_data[index];
                output_data[index] = if value > 0.0 { value } else { 0.0 };
            }
        }
        Ok(true)
    }

    fn softmax(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<bool> {
        if inputs.len() != 1 || outputs.len() != 1 {
            return Ok(false);
        }
        for (name, value) in context.attributes {
            if name != "axis" || !matches!(value, AttributeValue::Int(_)) {
                return Ok(false);
            }
        }
        let input = &inputs[0];
        let output = &mut outputs[0];
        if input.dtype() != edge_core::DType::F32
            || output.dtype() != edge_core::DType::F32
            || input.shape() != output.shape()
            || !input.is_contiguous()
            || !output.is_contiguous()
        {
            return Ok(false);
        }
        let axis = normalize_softmax_axis(softmax_axis(context.attributes)?, input.rank())?;
        let dims = input.shape().dims();
        let inner = product(&dims[axis + 1..])?;
        if inner != 1 {
            return Ok(false);
        }
        let outer = product(&dims[..axis])?;
        let row_length = dims[axis];
        let input_data = input.as_f32()?;
        if !input_data.iter().all(|value| value.is_finite()) {
            // Non-finite rows use the P0 scalar reference for exact NaN/Inf rules.
            return Ok(false);
        }
        if row_length == 0 || outer == 0 {
            return Ok(true);
        }
        let output_data = output.as_f32_mut()?;
        for row in 0..outer {
            let start = row * row_length;
            let source = &input_data[start..start + row_length];
            let target = &mut output_data[start..start + row_length];
            let handled = if self.use_simd {
                // SAFETY: AVX2+FMA available and source/target have equal length.
                unsafe { simd::softmax_row(source, target) }
            } else {
                false
            };
            if !handled {
                scalar_softmax_row(source, target);
            }
        }
        Ok(true)
    }

    fn matmul(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<bool> {
        if !context.attributes.is_empty() || inputs.len() != 2 || outputs.len() != 1 {
            return Ok(false);
        }
        let left = &inputs[0];
        let right = &inputs[1];
        if left.shape().rank() != 2
            || right.shape().rank() != 2
            || left.dtype() != edge_core::DType::F32
            || right.dtype() != edge_core::DType::F32
            || outputs[0].dtype() != edge_core::DType::F32
            || !left.is_contiguous()
            || !right.is_contiguous()
            || !outputs[0].is_contiguous()
        {
            return Ok(false);
        }
        let expected = matmul_shape(left.shape(), right.shape())?;
        if outputs[0].shape() != &expected {
            return Ok(false);
        }
        let m = left.shape().dims()[0];
        let k = left.shape().dims()[1];
        let n = right.shape().dims()[1];
        if m == 0 || n == 0 {
            return Ok(true);
        }
        let work = m.saturating_mul(n).saturating_mul(k);
        let workers = parallel_worker_count();
        if workers > 1 && m >= workers && work >= PARALLEL_MIN_WORK {
            let tasks = workers.min(m);
            let base = m / tasks;
            let remainder = m % tasks;
            let mut ranges = Vec::with_capacity(tasks);
            let mut start = 0usize;
            for task in 0..tasks {
                let rows = base + usize::from(task < remainder);
                ranges.push((start, start + rows));
                start += rows;
            }
            let ranges = Arc::new(ranges);
            let left = Arc::clone(&inputs[0]);
            let right = Arc::clone(&inputs[1]);
            let use_simd = self.use_simd;
            let chunks = parallel_map(tasks, work, move |task_index| -> Result<Vec<f32>> {
                let (row_start, row_end) = ranges[task_index];
                let left_data = left.as_f32()?;
                let right_data = right.as_f32()?;
                let mut chunk = vec![0.0f32; (row_end - row_start) * n];
                if use_simd {
                    // SAFETY: AVX2+FMA runtime support was checked when this
                    // kernel was constructed, and all bounds were validated.
                    unsafe {
                        simd::matmul_rows(
                            left_data, right_data, &mut chunk, row_start, row_end, k, n,
                        );
                    }
                } else {
                    scalar_matmul_rows(left_data, right_data, &mut chunk, row_start, row_end, k, n);
                }
                Ok(chunk)
            })?;
            let chunks = chunks.into_iter().collect::<Result<Vec<_>>>()?;
            let output_data = outputs[0].as_f32_mut()?;
            let mut offset = 0usize;
            for chunk in chunks {
                let end = offset + chunk.len();
                output_data[offset..end].copy_from_slice(&chunk);
                offset = end;
            }
            if offset != output_data.len() {
                return Err(Error::Internal(format!(
                    "parallel MatMul wrote {offset} elements, expected {}",
                    output_data.len()
                )));
            }
            return Ok(true);
        }
        let left_data = left.as_f32()?;
        let right_data = right.as_f32()?;
        let output_data = outputs[0].as_f32_mut()?;
        if self.use_simd {
            // SAFETY: AVX2+FMA runtime support verified; dimensions checked.
            unsafe {
                simd::matmul_rows(left_data, right_data, output_data, 0, m, k, n);
            }
        } else {
            scalar_matmul_rows(left_data, right_data, output_data, 0, m, k, n);
        }
        Ok(true)
    }
}

impl Kernel for OptimizedKernel {
    fn name(&self) -> &'static str {
        if self.use_simd {
            "cpu-optimized-avx2"
        } else {
            "cpu-optimized-scalar"
        }
    }

    fn execute(
        &self,
        context: &KernelContext<'_>,
        inputs: &[Arc<Tensor>],
        outputs: &mut [Tensor],
    ) -> Result<()> {
        let handled = match self.kind {
            OptimizedKind::Add => self.binary(context, inputs, outputs, false)?,
            OptimizedKind::Mul => self.binary(context, inputs, outputs, true)?,
            OptimizedKind::ReLU => self.unary_f32(context, inputs, outputs, false)?,
            OptimizedKind::Sigmoid => self.unary_f32(context, inputs, outputs, true)?,
            OptimizedKind::Softmax => self.softmax(context, inputs, outputs)?,
            OptimizedKind::MatMul => self.matmul(context, inputs, outputs)?,
        };
        if handled {
            Ok(())
        } else {
            self.scalar.execute(context, inputs, outputs)
        }
    }
}

fn scalar_softmax_row(input: &[f32], output: &mut [f32]) {
    let maximum = input.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for (value, slot) in input.iter().zip(output.iter_mut()) {
        let exponential = (*value - maximum).exp();
        *slot = exponential;
        sum += exponential;
    }
    for slot in output.iter_mut() {
        *slot /= sum;
    }
}

fn scalar_matmul_rows(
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
        let out_row = &mut output[local_row * n..(local_row + 1) * n];
        out_row.fill(0.0);
        for inner in 0..k {
            let a_value = a[row * k + inner];
            let b_row = &b[inner * n..(inner + 1) * n];
            for column in 0..n {
                out_row[column] += a_value * b_row[column];
            }
        }
    }
}
