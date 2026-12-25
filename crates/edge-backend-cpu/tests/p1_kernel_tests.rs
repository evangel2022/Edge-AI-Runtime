// SPDX-License-Identifier: Apache-2.0
use edge_backend_cpu::{detect_cpu_features, CpuBackend, SimdMode};
use edge_core::{DType, Error, Result, Shape, Tensor};
use edge_engine::{Backend, KernelContext, KernelRegistry};
use edge_ops::{AttributeValue, Attributes};
use std::sync::Arc;

fn shape(dims: &[usize]) -> Shape {
    Shape::new(dims).unwrap()
}

fn attrs(pairs: &[(&str, AttributeValue)]) -> Attributes {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_string(), value.clone()))
        .collect()
}

fn registry(mode: SimdMode) -> KernelRegistry {
    CpuBackend::with_simd_mode(mode).unwrap().kernels().clone()
}

fn run_with(
    registry: &KernelRegistry,
    op: &str,
    inputs: Vec<Tensor>,
    output_shape: Shape,
    output_dtype: DType,
    attributes: Attributes,
) -> Result<Tensor> {
    let kernel = registry.get(op).unwrap().clone();
    let inputs: Vec<Arc<Tensor>> = inputs.into_iter().map(Arc::new).collect();
    let mut outputs = vec![Tensor::zeros(output_shape, output_dtype)?];
    let context = KernelContext {
        node_name: "p1_test",
        op_type: op,
        attributes: &attributes,
    };
    kernel.execute(&context, &inputs, &mut outputs)?;
    Ok(outputs.remove(0))
}

fn run(
    op: &str,
    inputs: Vec<Tensor>,
    output_shape: Shape,
    output_dtype: DType,
    attributes: Attributes,
) -> Result<Tensor> {
    run_with(
        &registry(SimdMode::Auto),
        op,
        inputs,
        output_shape,
        output_dtype,
        attributes,
    )
}

fn rng_values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 33) as f32) / (u32::MAX >> 1) as f32;
            (unit * 2.0 - 1.0) * 2.0
        })
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            ((*a - *e).abs() <= tolerance) || (a.is_nan() && e.is_nan()),
            "index {index}: actual {a}, expected {e}, diff {}",
            (*a - *e).abs()
        );
    }
}

fn run_both(
    op: &str,
    inputs: Vec<Tensor>,
    output_shape: Shape,
    output_dtype: DType,
    attributes: Attributes,
) -> (Tensor, Tensor) {
    let auto_reg = registry(SimdMode::Auto);
    let scalar_reg = registry(SimdMode::Scalar);
    (
        run_with(
            &auto_reg,
            op,
            inputs.clone(),
            output_shape.clone(),
            output_dtype,
            attributes.clone(),
        )
        .unwrap(),
        run_with(
            &scalar_reg,
            op,
            inputs,
            output_shape,
            output_dtype,
            attributes,
        )
        .unwrap(),
    )
}

#[test]
fn feature_detection_and_backend_mode_are_consistent() {
    let features = detect_cpu_features();
    let auto = CpuBackend::new().unwrap();
    let scalar = CpuBackend::with_simd_mode(SimdMode::Scalar).unwrap();
    assert_eq!(auto.device(), "cpu-sequential");
    assert_eq!(scalar.device(), "cpu-sequential");
    assert!(scalar
        .kernels()
        .get("MatMul")
        .unwrap()
        .name()
        .contains("scalar"));
    let expected_avx2 = cfg!(target_arch = "x86_64") && features.avx2 && features.fma;
    assert_eq!(auto.simd_active(), expected_avx2);
    assert!(!scalar.simd_active());
    assert_eq!(auto.simd_mode(), SimdMode::Auto);
    assert_eq!(scalar.simd_mode(), SimdMode::Scalar);
    // A clean scalar fallback is available regardless of host instruction set.
    assert_eq!(scalar.kernels().len(), 14);
    assert_eq!(auto.kernels().len(), 14);
}

#[test]
fn simd_binary_relu_and_sigmoid_match_scalar_for_aligned_and_tail_lengths() {
    for length in [0usize, 1, 7, 8, 15, 16, 17, 1023, 4096, 65537] {
        let left = rng_values(length, 11 + length as u64);
        let right = rng_values(length, 29 + length as u64);
        let left_tensor = Tensor::from_f32(shape(&[length]), &left).unwrap();
        let right_tensor = Tensor::from_f32(shape(&[length]), &right).unwrap();
        for op in ["Add", "Mul"] {
            let (auto, scalar) = run_both(
                op,
                vec![left_tensor.clone(), right_tensor.clone()],
                shape(&[length]),
                DType::F32,
                Attributes::new(),
            );
            assert_close(auto.as_f32().unwrap(), scalar.as_f32().unwrap(), 0.0);
        }
        let input = Tensor::from_f32(shape(&[length]), &left).unwrap();
        for op in ["ReLU", "Sigmoid"] {
            let (auto, scalar) = run_both(
                op,
                vec![input.clone()],
                shape(&[length]),
                DType::F32,
                Attributes::new(),
            );
            assert_close(
                auto.as_f32().unwrap(),
                scalar.as_f32().unwrap(),
                if op == "Sigmoid" { 1e-5 } else { 0.0 },
            );
        }
    }
    let special = Tensor::from_f32(
        shape(&[12]),
        &[
            -1000.0,
            -87.5,
            -20.0,
            -1.0,
            -0.0,
            0.0,
            1.0,
            20.0,
            1000.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ],
    )
    .unwrap();
    let (auto, scalar) = run_both(
        "Sigmoid",
        vec![special.clone()],
        shape(&[12]),
        DType::F32,
        Attributes::new(),
    );
    assert_close(auto.as_f32().unwrap(), scalar.as_f32().unwrap(), 1e-6);
    let (auto, scalar) = run_both(
        "ReLU",
        vec![special],
        shape(&[12]),
        DType::F32,
        Attributes::new(),
    );
    assert_eq!(auto.as_f32().unwrap()[3], scalar.as_f32().unwrap()[3]);
    assert!(auto.as_f32().unwrap()[11] == 0.0);
}

#[test]
fn simd_softmax_matches_scalar_and_falls_back_for_special_values_and_axes() {
    for columns in [7usize, 8, 15, 16, 17, 31, 32, 33, 64, 127, 256, 513] {
        let rows = 3usize;
        let mut values = rng_values(rows * columns, columns as u64 + 71);
        for value in &mut values {
            *value *= 20.0;
        }
        let input = Tensor::from_f32(shape(&[rows, columns]), &values).unwrap();
        let mut attributes = Attributes::new();
        attributes.insert("axis".into(), AttributeValue::Int(-1));
        let (auto, scalar) = run_both(
            "Softmax",
            vec![input],
            shape(&[rows, columns]),
            DType::F32,
            attributes.clone(),
        );
        assert_close(auto.as_f32().unwrap(), scalar.as_f32().unwrap(), 1e-5);
        for row in 0..rows {
            let sum: f32 = auto.as_f32().unwrap()[row * columns..(row + 1) * columns]
                .iter()
                .sum();
            assert!((sum - 1.0).abs() < 1e-4);
        }
    }
    let special = Tensor::from_f32(
        shape(&[2, 20]),
        &[
            1.0,
            f32::NAN,
            3.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            f32::NEG_INFINITY,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
    )
    .unwrap();
    let mut attributes = Attributes::new();
    attributes.insert("axis".into(), AttributeValue::Int(-1));
    let (auto, scalar) = run_both(
        "Softmax",
        vec![special.clone()],
        shape(&[2, 20]),
        DType::F32,
        attributes.clone(),
    );
    assert_close(auto.as_f32().unwrap(), scalar.as_f32().unwrap(), 0.0);
    // Axis 0 uses the generic scalar fallback and remains correct.
    let column_input = Tensor::from_f32(shape(&[3, 4]), &rng_values(12, 5)).unwrap();
    let mut axis0 = Attributes::new();
    axis0.insert("axis".into(), AttributeValue::Int(0));
    let (auto, scalar) = run_both(
        "Softmax",
        vec![column_input],
        shape(&[3, 4]),
        DType::F32,
        axis0,
    );
    assert_close(auto.as_f32().unwrap(), scalar.as_f32().unwrap(), 0.0);
}

#[test]
fn simd_matmul_matches_scalar_and_handles_vector_multiples_and_tails() {
    let dimensions = [
        (1usize, 1usize, 1usize),
        (3, 5, 7),
        (8, 8, 8),
        (17, 13, 9),
        (33, 65, 31),
        (5, 73, 129),
    ];
    for (m, n, k) in dimensions {
        let a = Tensor::from_f32(shape(&[m, k]), &rng_values(m * k, (m * 31 + k) as u64)).unwrap();
        let b = Tensor::from_f32(shape(&[k, n]), &rng_values(k * n, (k * 17 + n) as u64)).unwrap();
        let (auto, scalar) = run_both(
            "MatMul",
            vec![a, b],
            shape(&[m, n]),
            DType::F32,
            Attributes::new(),
        );
        assert_close(auto.as_f32().unwrap(), scalar.as_f32().unwrap(), 1e-4);
    }
    // Zero inner dimension must overwrite reused output storage with zeros.
    let a = Tensor::zeros(shape(&[2, 0]), DType::F32).unwrap();
    let b = Tensor::zeros(shape(&[0, 3]), DType::F32).unwrap();
    let output = run(
        "MatMul",
        vec![a, b],
        shape(&[2, 3]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    assert_eq!(output.as_f32().unwrap(), &[0.0; 6]);
    // Vector and batched MatMul patterns still take the P0 scalar fallback.
    let vector = Tensor::from_f32(shape(&[3]), &[1.0, 2.0, 3.0]).unwrap();
    let matrix = Tensor::from_f32(shape(&[3, 2]), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let output = run(
        "MatMul",
        vec![vector, matrix],
        shape(&[2]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    assert_close(output.as_f32().unwrap(), &[22.0, 28.0], 1e-5);
}

#[test]
fn reshape_transpose_flatten_concat_kernels_match_simple_references() {
    let x = Tensor::from_f32(shape(&[2, 3]), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
    let reshaped = run(
        "Reshape",
        vec![x.clone()],
        shape(&[3, 2]),
        DType::F32,
        attrs(&[("shape", AttributeValue::Ints(vec![3, 2]))]),
    )
    .unwrap();
    assert_eq!(reshaped.as_f32().unwrap(), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let transposed = run(
        "Transpose",
        vec![x.clone()],
        shape(&[3, 2]),
        DType::F32,
        attrs(&[("perm", AttributeValue::Ints(vec![1, 0]))]),
    )
    .unwrap();
    assert_eq!(
        transposed.as_f32().unwrap(),
        &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
    );
    let flattened = run(
        "Flatten",
        vec![x.clone()],
        shape(&[1, 6]),
        DType::F32,
        attrs(&[("axis", AttributeValue::Int(0))]),
    )
    .unwrap();
    assert_eq!(flattened.as_f32().unwrap(), x.as_f32().unwrap());
    let a = Tensor::from_f32(shape(&[2, 2]), &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let b = Tensor::from_f32(shape(&[2, 3]), &[5.0, 6.0, 7.0, 8.0, 9.0, 10.0]).unwrap();
    let joined = run(
        "Concat",
        vec![a.clone(), b.clone()],
        shape(&[2, 5]),
        DType::F32,
        attrs(&[("axis", AttributeValue::Int(1))]),
    )
    .unwrap();
    assert_eq!(
        joined.as_f32().unwrap(),
        &[1.0, 2.0, 5.0, 6.0, 7.0, 3.0, 4.0, 8.0, 9.0, 10.0]
    );
    let joined_axis0 = run(
        "Concat",
        vec![a, b],
        shape(&[4, 3]),
        DType::F32,
        attrs(&[("axis", AttributeValue::Int(0))]),
    );
    assert!(matches!(joined_axis0, Err(Error::Operator(_))));
}

#[test]
fn gemm_reduce_mean_and_global_average_pool_match_references() {
    let a = Tensor::from_f32(shape(&[2, 3]), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = Tensor::from_f32(
        shape(&[3, 4]),
        &[1.0, 0.0, 2.0, -1.0, 0.5, 1.0, 0.0, 2.0, -1.0, 2.0, 1.0, 0.0],
    )
    .unwrap();
    let c = Tensor::from_f32(shape(&[4]), &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let output = run(
        "Gemm",
        vec![a.clone(), b.clone(), c.clone()],
        shape(&[2, 4]),
        DType::F32,
        attrs(&[
            ("alpha", AttributeValue::Float(2.0)),
            ("beta", AttributeValue::Float(0.5)),
        ]),
    )
    .unwrap();
    let alpha = 2.0f32;
    let beta = 0.5f32;
    let mut expected = Vec::new();
    for row in 0..2 {
        for column in 0..4 {
            let mut sum = 0.0f32;
            for inner in 0..3 {
                sum +=
                    a.as_f32().unwrap()[row * 3 + inner] * b.as_f32().unwrap()[inner * 4 + column];
            }
            expected.push(alpha * sum + beta * c.as_f32().unwrap()[column]);
        }
    }
    assert_close(output.as_f32().unwrap(), &expected, 1e-5);
    // transB=1 with W stored as [4,3].
    let w = Tensor::from_f32(
        shape(&[4, 3]),
        &[1.0, 0.5, -1.0, 0.0, 1.0, 2.0, 2.0, 0.0, 1.0, -1.0, 2.0, 0.0],
    )
    .unwrap();
    let transposed = run(
        "Gemm",
        vec![a, w, c],
        shape(&[2, 4]),
        DType::F32,
        attrs(&[
            ("alpha", AttributeValue::Float(2.0)),
            ("beta", AttributeValue::Float(0.5)),
            ("transB", AttributeValue::Int(1)),
        ]),
    )
    .unwrap();
    assert_close(transposed.as_f32().unwrap(), &expected, 1e-5);

    let reduce_input = Tensor::from_f32(
        shape(&[2, 3, 4]),
        &(0..24).map(|v| v as f32).collect::<Vec<_>>(),
    )
    .unwrap();
    let reduced = run(
        "ReduceMean",
        vec![reduce_input.clone()],
        shape(&[2]),
        DType::F32,
        attrs(&[
            ("axes", AttributeValue::Ints(vec![1, 2])),
            ("keepdims", AttributeValue::Int(0)),
        ]),
    )
    .unwrap();
    assert_close(reduced.as_f32().unwrap(), &[5.5, 17.5], 1e-6);
    let reduced_keep = run(
        "ReduceMean",
        vec![reduce_input.clone()],
        shape(&[2, 1, 4]),
        DType::F32,
        attrs(&[
            ("axes", AttributeValue::Ints(vec![1])),
            ("keepdims", AttributeValue::Int(1)),
        ]),
    )
    .unwrap();
    assert_close(
        reduced_keep.as_f32().unwrap(),
        &[4.0, 5.0, 6.0, 7.0, 16.0, 17.0, 18.0, 19.0],
        1e-6,
    );
    let reduce_all = run(
        "ReduceMean",
        vec![reduce_input],
        shape(&[1, 1, 1]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    assert_close(reduce_all.as_f32().unwrap(), &[11.5], 1e-6);

    let image_values: Vec<f32> = (0..2 * 3 * 4 * 5).map(|v| v as f32).collect();
    let image = Tensor::from_f32(shape(&[2, 3, 4, 5]), &image_values).unwrap();
    let pooled = run(
        "GlobalAveragePool",
        vec![image],
        shape(&[2, 3, 1, 1]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    let spatial = 4 * 5;
    let expected_pool: Vec<f32> = (0..6)
        .map(|channel| {
            let start = channel * spatial;
            image_values[start..start + spatial].iter().sum::<f32>() / spatial as f32
        })
        .collect();
    assert_close(pooled.as_f32().unwrap(), &expected_pool, 1e-5);
}
