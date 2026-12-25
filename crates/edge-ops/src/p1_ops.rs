// SPDX-License-Identifier: Apache-2.0
use crate::attributes::{AttributeValue, Attributes};
use crate::definition::TensorInfo;
use crate::inference::broadcast_shape;
use edge_core::{DType, Error, Result, Shape};

fn op_error(message: impl Into<String>) -> Error {
    Error::Operator(message.into())
}

fn int_attr(attributes: &Attributes, name: &str, default: i64) -> Result<i64> {
    match attributes.get(name) {
        Some(value) => value.as_int(),
        None => Ok(default),
    }
}

fn float_attr(attributes: &Attributes, name: &str, default: f32) -> Result<f32> {
    match attributes.get(name) {
        Some(value) => value.as_float(),
        None => Ok(default),
    }
}

fn optional_ints(attributes: &Attributes, name: &str) -> Result<Option<Vec<i64>>> {
    match attributes.get(name) {
        Some(AttributeValue::Ints(values)) => Ok(Some(values.clone())),
        Some(_) => Err(op_error(format!(
            "attribute '{name}' must be an integer list"
        ))),
        None => Ok(None),
    }
}

fn checked_product(values: &[usize], what: &str) -> Result<usize> {
    let mut product = 1usize;
    for &value in values {
        product = product
            .checked_mul(value)
            .ok_or_else(|| op_error(format!("{what} overflows usize")))?;
    }
    Ok(product)
}

/// Internal static Reshape: one data input and a required `shape` INTS
/// attribute. ONNX target-shape inputs are constant-folded by the importer.
pub fn reshape_shape(inputs: &[TensorInfo], attributes: &Attributes) -> Result<Vec<TensorInfo>> {
    if inputs.len() != 1 {
        return Err(op_error("Reshape expects one data input"));
    }
    let target = optional_ints(attributes, "shape")?
        .ok_or_else(|| op_error("Reshape requires the folded integer-list attribute 'shape'"))?;
    let input_dims = inputs[0].shape.dims();
    let input_count = inputs[0].shape.num_elements();
    let mut output = Vec::with_capacity(target.len());
    let mut known = 1usize;
    let mut inferred_axis: Option<usize> = None;
    for (index, &raw) in target.iter().enumerate() {
        let dim = if raw == -1 {
            if inferred_axis.replace(index).is_some() {
                return Err(op_error("Reshape allows at most one -1 dimension"));
            }
            0usize
        } else if raw == 0 {
            *input_dims.get(index).ok_or_else(|| {
                op_error(format!(
                    "Reshape dimension {index} is 0 (copy input dim) but input rank is {}",
                    input_dims.len()
                ))
            })?
        } else {
            usize::try_from(raw)
                .map_err(|_| op_error(format!("Reshape dimension {raw} is negative")))?
        };
        if raw != -1 {
            known = known
                .checked_mul(dim)
                .ok_or_else(|| op_error("Reshape output element count overflows"))?;
        }
        output.push(dim);
    }
    if let Some(index) = inferred_axis {
        if known == 0 || input_count % known != 0 {
            return Err(op_error(format!(
                "Reshape cannot infer -1 for input element count {input_count} and known product {known}"
            )));
        }
        output[index] = input_count / known;
    }
    if checked_product(&output, "Reshape output element count")? != input_count {
        return Err(op_error(format!(
            "Reshape target {:?} does not preserve input element count {input_count}",
            target
        )));
    }
    let shape = Shape::new(output).map_err(|error| op_error(error.to_string()))?;
    Ok(vec![TensorInfo {
        dtype: inputs[0].dtype,
        shape,
    }])
}

/// Transpose: optional `perm` INTS; default reverses all axes.
pub fn transpose_shape(inputs: &[TensorInfo], attributes: &Attributes) -> Result<Vec<TensorInfo>> {
    if inputs.len() != 1 {
        return Err(op_error("Transpose expects one input"));
    }
    let rank = inputs[0].shape.rank();
    let permutation = match optional_ints(attributes, "perm")? {
        Some(values) => values,
        None => (0..rank as i64).rev().collect(),
    };
    if permutation.len() != rank {
        return Err(op_error(format!(
            "Transpose perm has length {}, expected rank {rank}",
            permutation.len()
        )));
    }
    let mut seen = vec![false; rank];
    let mut dims = Vec::with_capacity(rank);
    for axis in permutation {
        let axis = usize::try_from(axis)
            .map_err(|_| op_error(format!("Transpose axis {axis} is out of range")))?;
        if axis >= rank || seen[axis] {
            return Err(op_error(format!(
                "Transpose perm must be a permutation of 0..{rank}"
            )));
        }
        seen[axis] = true;
        dims.push(inputs[0].shape.dims()[axis]);
    }
    Ok(vec![TensorInfo {
        dtype: inputs[0].dtype,
        shape: Shape::new(dims).map_err(|error| op_error(error.to_string()))?,
    }])
}

/// Flatten: optional `axis` (default 1), output rank always two.
pub fn flatten_shape(inputs: &[TensorInfo], attributes: &Attributes) -> Result<Vec<TensorInfo>> {
    if inputs.len() != 1 {
        return Err(op_error("Flatten expects one input"));
    }
    let rank = inputs[0].shape.rank() as i64;
    let mut axis = int_attr(attributes, "axis", 1)?;
    if axis < 0 {
        axis += rank;
    }
    if axis < 0 || axis > rank {
        return Err(op_error(format!(
            "Flatten axis {} is out of range for rank {rank}",
            int_attr(attributes, "axis", 1)?
        )));
    }
    let axis = axis as usize;
    let dims = inputs[0].shape.dims();
    let before = checked_product(&dims[..axis], "Flatten first dimension")?;
    let after = checked_product(&dims[axis..], "Flatten second dimension")?;
    Ok(vec![TensorInfo {
        dtype: inputs[0].dtype,
        shape: Shape::new([before, after]).map_err(|error| op_error(error.to_string()))?,
    }])
}

/// Concat: variadic inputs, required `axis`, equal dtype/rank/non-axis dims.
pub fn concat_shape(inputs: &[TensorInfo], attributes: &Attributes) -> Result<Vec<TensorInfo>> {
    if inputs.is_empty() {
        return Err(op_error("Concat requires at least one input"));
    }
    let rank = inputs[0].shape.rank();
    if rank == 0 {
        return Err(op_error("Concat requires rank >= 1 inputs, got scalars"));
    }
    let axis = match attributes.get("axis") {
        Some(value) => value.as_int()?,
        None => return Err(op_error("Concat requires attribute 'axis'")),
    };
    let axis = if axis < 0 { axis + rank as i64 } else { axis };
    if axis < 0 || axis >= rank as i64 {
        return Err(op_error(format!(
            "Concat axis is out of range for rank {rank}"
        )));
    }
    let axis = axis as usize;
    let dtype = inputs[0].dtype;
    let reference = inputs[0].shape.dims();
    let mut axis_sum = 0usize;
    for (index, input) in inputs.iter().enumerate() {
        if input.dtype != dtype {
            return Err(Error::UnsupportedDataType(format!(
                "Concat input {index} has dtype {}, expected {dtype}",
                input.dtype
            )));
        }
        if input.shape.rank() != rank {
            return Err(op_error(format!(
                "Concat input {index} has rank {}, expected {rank}",
                input.shape.rank()
            )));
        }
        for (axis_index, (&expected, &actual)) in
            reference.iter().zip(input.shape.dims()).enumerate()
        {
            if axis_index != axis && expected != actual {
                return Err(op_error(format!(
                    "Concat non-axis dimension {axis_index} differs: {expected} vs {actual}"
                )));
            }
        }
        axis_sum = axis_sum
            .checked_add(input.shape.dims()[axis])
            .ok_or_else(|| op_error("Concat axis sum overflows"))?;
    }
    let mut dims = reference.to_vec();
    dims[axis] = axis_sum;
    Ok(vec![TensorInfo {
        dtype,
        shape: Shape::new(dims).map_err(|error| op_error(error.to_string()))?,
    }])
}

/// Gemm: 2 or 3 F32 inputs (`C` optional), rank-2 A/B, ONNX broadcastable C.
pub fn gemm_shape(inputs: &[TensorInfo], attributes: &Attributes) -> Result<Vec<TensorInfo>> {
    if !(2..=3).contains(&inputs.len()) {
        return Err(op_error(format!(
            "Gemm expects 2 or 3 inputs, got {}",
            inputs.len()
        )));
    }
    for (index, input) in inputs.iter().enumerate() {
        if input.dtype != DType::F32 {
            return Err(Error::UnsupportedDataType(format!(
                "Gemm input {index} must be f32 in P1, got {}",
                input.dtype
            )));
        }
    }
    if inputs[0].shape.rank() != 2 || inputs[1].shape.rank() != 2 {
        return Err(op_error("Gemm inputs A and B must be rank 2"));
    }
    let trans_a = int_attr(attributes, "transA", 0)?;
    let trans_b = int_attr(attributes, "transB", 0)?;
    if !(0..=1).contains(&trans_a) || !(0..=1).contains(&trans_b) {
        return Err(op_error("Gemm transA/transB must be 0 or 1"));
    }
    let _ = float_attr(attributes, "alpha", 1.0)?;
    let _ = float_attr(attributes, "beta", 1.0)?;
    let a = inputs[0].shape.dims();
    let b = inputs[1].shape.dims();
    let (m, k_a) = if trans_a == 0 {
        (a[0], a[1])
    } else {
        (a[1], a[0])
    };
    let (k_b, n) = if trans_b == 0 {
        (b[0], b[1])
    } else {
        (b[1], b[0])
    };
    if k_a != k_b {
        return Err(op_error(format!(
            "Gemm inner dimensions differ: K={k_a} vs K={k_b}"
        )));
    }
    let output_shape = Shape::new([m, n]).map_err(|error| op_error(error.to_string()))?;
    if let Some(c) = inputs.get(2) {
        let broadcast = broadcast_shape(&c.shape, &output_shape)?;
        if broadcast != output_shape {
            return Err(op_error(format!(
                "Gemm C shape {} cannot broadcast to [{m},{n}]",
                c.shape
            )));
        }
    }
    Ok(vec![TensorInfo {
        dtype: DType::F32,
        shape: output_shape,
    }])
}

fn normalized_axes(axes: &[i64], rank: usize, what: &str) -> Result<Vec<usize>> {
    let mut output = Vec::with_capacity(axes.len());
    let mut seen = vec![false; rank];
    for &raw in axes {
        let axis = if raw < 0 { raw + rank as i64 } else { raw };
        if axis < 0 || axis >= rank as i64 {
            return Err(op_error(format!(
                "{what} axis {raw} is out of range for rank {rank}"
            )));
        }
        let axis = axis as usize;
        if seen[axis] {
            return Err(op_error(format!("{what} contains duplicate axis {raw}")));
        }
        seen[axis] = true;
        output.push(axis);
    }
    output.sort_unstable();
    Ok(output)
}

/// ReduceMean (internal unary form): optional `axes` INTS (absent/empty means
/// all axes), `keepdims` INT default 1.
pub fn reduce_mean_shape(
    inputs: &[TensorInfo],
    attributes: &Attributes,
) -> Result<Vec<TensorInfo>> {
    if inputs.len() != 1 {
        return Err(op_error("ReduceMean expects one input"));
    }
    if inputs[0].dtype != DType::F32 {
        return Err(Error::UnsupportedDataType(format!(
            "ReduceMean supports only f32 in P1, got {}",
            inputs[0].dtype
        )));
    }
    let rank = inputs[0].shape.rank();
    let axes = match optional_ints(attributes, "axes")? {
        Some(values) if !values.is_empty() => normalized_axes(&values, rank, "ReduceMean")?,
        _ => (0..rank).collect(),
    };
    let keepdims = int_attr(attributes, "keepdims", 1)?;
    if keepdims != 0 && keepdims != 1 {
        return Err(op_error("ReduceMean keepdims must be 0 or 1"));
    }
    let mut dims = Vec::with_capacity(rank);
    for (axis, &dim) in inputs[0].shape.dims().iter().enumerate() {
        if axes.contains(&axis) {
            if keepdims == 1 {
                dims.push(1);
            }
        } else {
            dims.push(dim);
        }
    }
    Ok(vec![TensorInfo {
        dtype: DType::F32,
        shape: Shape::new(dims).map_err(|error| op_error(error.to_string()))?,
    }])
}

/// GlobalAveragePool for F32 rank>=3: N,C kept, every spatial dimension -> 1.
pub fn global_average_pool_shape(
    inputs: &[TensorInfo],
    _attributes: &Attributes,
) -> Result<Vec<TensorInfo>> {
    if inputs.len() != 1 {
        return Err(op_error("GlobalAveragePool expects one input"));
    }
    if inputs[0].dtype != DType::F32 {
        return Err(Error::UnsupportedDataType(format!(
            "GlobalAveragePool supports only f32 in P1, got {}",
            inputs[0].dtype
        )));
    }
    let dims = inputs[0].shape.dims();
    if dims.len() < 3 {
        return Err(op_error(format!(
            "GlobalAveragePool requires rank >= 3, got rank {}",
            dims.len()
        )));
    }
    let mut output = dims.to_vec();
    for dim in &mut output[2..] {
        *dim = 1;
    }
    Ok(vec![TensorInfo {
        dtype: DType::F32,
        shape: Shape::new(output).map_err(|error| op_error(error.to_string()))?,
    }])
}
