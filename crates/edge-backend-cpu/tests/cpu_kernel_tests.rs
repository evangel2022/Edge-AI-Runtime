// SPDX-License-Identifier: Apache-2.0
use edge_backend_cpu::CpuBackend;
use edge_core::{DType, Error, Result, Shape, Tensor};
use edge_engine::{Backend, KernelContext, KernelRegistry};
use edge_ops::{AttributeValue, Attributes};
use std::sync::Arc;

fn shape(dims: &[usize]) -> Shape {
    Shape::new(dims).unwrap()
}

fn registry() -> KernelRegistry {
    CpuBackend::new().unwrap().kernels().clone()
}

fn run_kernel(
    op: &str,
    inputs: Vec<Tensor>,
    output_shape: Shape,
    output_dtype: DType,
    attributes: Attributes,
) -> Result<Tensor> {
    let registry = registry();
    let kernel = registry.get(op).unwrap().clone();
    let inputs: Vec<Arc<Tensor>> = inputs.into_iter().map(Arc::new).collect();
    let mut outputs = vec![Tensor::zeros(output_shape, output_dtype)?];
    let context = KernelContext {
        node_name: "kernel_test",
        op_type: op,
        attributes: &attributes,
    };
    kernel.execute(&context, &inputs, &mut outputs)?;
    Ok(outputs.remove(0))
}

fn approx(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let difference = (actual - expected).abs();
        assert!(
            difference <= tolerance || (actual.is_nan() && expected.is_nan()),
            "index {index}: actual {actual}, expected {expected}, difference {difference}"
        );
    }
}

fn reference_softmax(input: &[f32], shape: &Shape, axis: usize) -> Vec<f32> {
    let dims = shape.dims();
    let outer: usize = dims[..axis].iter().product();
    let axis_size = dims[axis];
    let inner: usize = dims[axis + 1..].iter().product();
    let mut output = vec![0.0f32; input.len()];
    for outer_index in 0..outer {
        for inner_index in 0..inner {
            let base = outer_index * axis_size * inner + inner_index;
            let maximum = (0..axis_size)
                .map(|lane| input[base + lane * inner])
                .fold(f32::NEG_INFINITY, f32::max);
            let values: Vec<f64> = (0..axis_size)
                .map(|lane| ((input[base + lane * inner] - maximum) as f64).exp())
                .collect();
            let sum: f64 = values.iter().sum();
            for lane in 0..axis_size {
                output[base + lane * inner] = (values[lane] / sum) as f32;
            }
        }
    }
    output
}

#[test]
fn add_and_mul_follow_broadcast_rules() {
    let left = Tensor::from_f32(shape(&[2, 3]), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let right = Tensor::from_f32(shape(&[3]), &[10.0, 20.0, 30.0]).unwrap();
    let sum = run_kernel(
        "Add",
        vec![left.clone(), right.clone()],
        shape(&[2, 3]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    approx(
        sum.as_f32().unwrap(),
        &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0],
        0.0,
    );
    let product = run_kernel(
        "Mul",
        vec![left.clone(), right.clone()],
        shape(&[2, 3]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    approx(
        product.as_f32().unwrap(),
        &[10.0, 40.0, 90.0, 40.0, 100.0, 180.0],
        0.0,
    );

    let scalar = Tensor::scalar_f32(2.5).unwrap();
    let matrix = Tensor::from_f32(shape(&[2, 2]), &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let scaled = run_kernel(
        "Mul",
        vec![scalar.clone(), matrix.clone()],
        shape(&[2, 2]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    approx(scaled.as_f32().unwrap(), &[2.5, 5.0, 7.5, 10.0], 0.0);
    let shifted = run_kernel(
        "Add",
        vec![
            matrix,
            Tensor::from_f32(shape(&[2, 1]), &[10.0, 20.0]).unwrap(),
        ],
        shape(&[2, 2]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    approx(shifted.as_f32().unwrap(), &[11.0, 12.0, 23.0, 24.0], 0.0);
}

#[test]
fn integer_add_and_mul_wrap_and_u8_is_rejected() {
    let a = Tensor::from_i32(shape(&[2]), &[i32::MAX, -1_000_000]).unwrap();
    let b = Tensor::from_i32(shape(&[2]), &[1, 2]).unwrap();
    let sum = run_kernel(
        "Add",
        vec![a.clone(), b.clone()],
        shape(&[2]),
        DType::I32,
        Attributes::new(),
    )
    .unwrap();
    assert_eq!(sum.as_i32().unwrap(), &[i32::MIN, -999_998]);
    let product = run_kernel(
        "Mul",
        vec![a, Tensor::from_i32(shape(&[2]), &[2, 3]).unwrap()],
        shape(&[2]),
        DType::I32,
        Attributes::new(),
    )
    .unwrap();
    assert_eq!(
        product.as_i32().unwrap(),
        &[i32::MAX.wrapping_mul(2), -3_000_000]
    );

    let a = Tensor::from_i64(shape(&[2]), &[i64::MIN, i64::MAX]).unwrap();
    let b = Tensor::from_i64(shape(&[2]), &[-1, 1]).unwrap();
    let product = run_kernel(
        "Mul",
        vec![a.clone(), b.clone()],
        shape(&[2]),
        DType::I64,
        Attributes::new(),
    )
    .unwrap();
    assert_eq!(product.as_i64().unwrap(), &[i64::MIN, i64::MAX]);
    let sum = run_kernel(
        "Add",
        vec![a, b],
        shape(&[2]),
        DType::I64,
        Attributes::new(),
    )
    .unwrap();
    assert_eq!(sum.as_i64().unwrap(), &[i64::MAX, i64::MIN]);

    let error = run_kernel(
        "Add",
        vec![
            Tensor::from_u8(shape(&[1]), &[1]).unwrap(),
            Tensor::from_u8(shape(&[1]), &[2]).unwrap(),
        ],
        shape(&[1]),
        DType::U8,
        Attributes::new(),
    )
    .unwrap_err();
    assert!(matches!(error, Error::UnsupportedDataType(_)));
    let error = run_kernel(
        "Mul",
        vec![
            Tensor::from_f32(shape(&[1]), &[1.0]).unwrap(),
            Tensor::from_i32(shape(&[1]), &[2]).unwrap(),
        ],
        shape(&[1]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap_err();
    assert!(matches!(error, Error::UnsupportedDataType(_)));
}

#[test]
fn binary_kernels_detect_bad_shapes_arity_dtype_and_attributes() {
    let left = Tensor::from_f32(shape(&[2, 3]), &[0.0; 6]).unwrap();
    let right = Tensor::from_f32(shape(&[2, 2]), &[0.0; 4]).unwrap();
    let error = run_kernel(
        "Add",
        vec![left.clone(), right],
        shape(&[2, 3]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap_err();
    assert!(matches!(error, Error::Operator(_)));

    let error = run_kernel(
        "Add",
        vec![
            left.clone(),
            Tensor::from_f32(shape(&[3]), &[0.0; 3]).unwrap(),
        ],
        shape(&[2, 2]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap_err();
    assert!(matches!(error, Error::InvalidShape(_)));

    let error = run_kernel(
        "Add",
        vec![left.clone()],
        shape(&[2, 3]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap_err();
    assert!(matches!(error, Error::Operator(_)));

    let mut attributes = Attributes::new();
    attributes.insert("alpha".into(), AttributeValue::Float(1.0));
    let error = run_kernel(
        "Mul",
        vec![left.clone(), left.clone()],
        shape(&[2, 3]),
        DType::F32,
        attributes,
    )
    .unwrap_err();
    assert!(matches!(error, Error::Operator(_)));

    let error = run_kernel(
        "Add",
        vec![left.clone(), left],
        shape(&[2, 3]),
        DType::I32,
        Attributes::new(),
    )
    .unwrap_err();
    assert!(matches!(error, Error::UnsupportedDataType(_)));
}

#[test]
fn relu_handles_negative_zero_nan_infinity_and_integers() {
    let input = Tensor::from_f32(
        shape(&[7]),
        &[
            -2.0,
            -0.0,
            0.0,
            3.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ],
    )
    .unwrap();
    let output = run_kernel(
        "ReLU",
        vec![input],
        shape(&[7]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    let output = output.as_f32().unwrap();
    approx(&output[..4], &[0.0, 0.0, 0.0, 3.0], 0.0);
    assert_eq!(output[4].to_bits(), 0);
    assert_eq!(output[5], f32::INFINITY);
    assert_eq!(output[6], 0.0);

    let input = Tensor::from_i32(shape(&[4]), &[i32::MIN, -1, 0, i32::MAX]).unwrap();
    let output = run_kernel(
        "ReLU",
        vec![input],
        shape(&[4]),
        DType::I32,
        Attributes::new(),
    )
    .unwrap();
    assert_eq!(output.as_i32().unwrap(), &[0, 0, 0, i32::MAX]);
    let input = Tensor::from_i64(shape(&[3]), &[i64::MIN, -1, 9]).unwrap();
    let output = run_kernel(
        "ReLU",
        vec![input],
        shape(&[3]),
        DType::I64,
        Attributes::new(),
    )
    .unwrap();
    assert_eq!(output.as_i64().unwrap(), &[0, 0, 9]);
    let error = run_kernel(
        "ReLU",
        vec![Tensor::from_u8(shape(&[1]), &[1]).unwrap()],
        shape(&[1]),
        DType::U8,
        Attributes::new(),
    )
    .unwrap_err();
    assert!(matches!(error, Error::UnsupportedDataType(_)));
}

#[test]
fn sigmoid_is_stable_at_extremes_and_propagates_nan() {
    let input = Tensor::from_f32(
        shape(&[8]),
        &[
            -1000.0,
            -20.0,
            0.0,
            20.0,
            1000.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ],
    )
    .unwrap();
    let output = run_kernel(
        "Sigmoid",
        vec![input],
        shape(&[8]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    let output = output.as_f32().unwrap();
    assert_eq!(output[0], 0.0);
    approx(
        &output[1..4],
        &[2.0611537e-9, 0.5, 0.9999999979388463],
        1e-7,
    );
    assert_eq!(output[4], 1.0);
    assert!(output[5].is_nan());
    assert_eq!(output[6], 1.0);
    assert_eq!(output[7], 0.0);
    assert!(output
        .iter()
        .enumerate()
        .all(|(index, value)| if index == 5 {
            value.is_nan()
        } else {
            !value.is_nan()
        }));

    let error = run_kernel(
        "Sigmoid",
        vec![Tensor::from_i32(shape(&[1]), &[1]).unwrap()],
        shape(&[1]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap_err();
    assert!(matches!(error, Error::UnsupportedDataType(_)));
}

#[test]
fn softmax_normalizes_exactly_the_selected_axis() {
    let input = Tensor::from_f32(shape(&[2, 3]), &[1000.0, 1000.0, 1000.0, 1.0, 2.0, 3.0]).unwrap();
    let mut attributes = Attributes::new();
    attributes.insert("axis".into(), AttributeValue::Int(-1));
    let output = run_kernel(
        "Softmax",
        vec![input.clone()],
        shape(&[2, 3]),
        DType::F32,
        attributes.clone(),
    )
    .unwrap();
    let expected = reference_softmax(input.as_f32().unwrap(), input.shape(), 1);
    approx(output.as_f32().unwrap(), &expected, 1e-7);
    approx(&output.as_f32().unwrap()[..3], &[1.0 / 3.0; 3], 1e-7);
    assert_eq!(
        run_kernel(
            "Softmax",
            vec![input.clone()],
            shape(&[2, 3]),
            DType::F32,
            Attributes::new(),
        )
        .unwrap()
        .as_f32()
        .unwrap(),
        output.as_f32().unwrap()
    );

    let mut axis_zero = Attributes::new();
    axis_zero.insert("axis".into(), AttributeValue::Int(0));
    let column_output = run_kernel(
        "Softmax",
        vec![input.clone()],
        shape(&[2, 3]),
        DType::F32,
        axis_zero,
    )
    .unwrap();
    let expected_columns = reference_softmax(input.as_f32().unwrap(), input.shape(), 0);
    approx(column_output.as_f32().unwrap(), &expected_columns, 1e-7);
    approx(
        &column_output.as_f32().unwrap()[..3],
        &[1.0, 1.0, 1.0],
        1e-7,
    );

    let mut axis_one = Attributes::new();
    axis_one.insert("axis".into(), AttributeValue::Int(1));
    let last = run_kernel("Softmax", vec![input], shape(&[2, 3]), DType::F32, axis_one).unwrap();
    approx(last.as_f32().unwrap(), &expected, 1e-7);
}

#[test]
fn softmax_special_values_empty_tensors_and_errors() {
    let attributes = Attributes::new();
    let negative_infinity = Tensor::from_f32(shape(&[1, 2]), &[f32::NEG_INFINITY; 2]).unwrap();
    let output = run_kernel(
        "Softmax",
        vec![negative_infinity],
        shape(&[1, 2]),
        DType::F32,
        attributes.clone(),
    )
    .unwrap();
    assert!(output.as_f32().unwrap().iter().all(|value| value.is_nan()));

    let with_nan = Tensor::from_f32(shape(&[1, 3]), &[1.0, f32::NAN, 3.0]).unwrap();
    let output = run_kernel(
        "Softmax",
        vec![with_nan],
        shape(&[1, 3]),
        DType::F32,
        attributes.clone(),
    )
    .unwrap();
    assert!(output.as_f32().unwrap().iter().all(|value| value.is_nan()));

    let empty = Tensor::zeros(shape(&[0, 3]), DType::F32).unwrap();
    let output = run_kernel(
        "Softmax",
        vec![empty],
        shape(&[0, 3]),
        DType::F32,
        attributes.clone(),
    )
    .unwrap();
    assert_eq!(output.as_f32().unwrap(), &[]);

    let input = Tensor::from_f32(shape(&[2, 3]), &[0.0; 6]).unwrap();
    for (dims, axis) in [(&[2usize, 3][..], 2i64), (&[2, 3], -3i64)] {
        let mut bad = Attributes::new();
        bad.insert("axis".into(), AttributeValue::Int(axis));
        let error = run_kernel(
            "Softmax",
            vec![Tensor::from_f32(shape(dims), &vec![0.0; dims.iter().product()]).unwrap()],
            shape(dims),
            DType::F32,
            bad,
        )
        .unwrap_err();
        assert!(matches!(error, Error::Operator(_)));
    }
    let error = run_kernel(
        "Softmax",
        vec![Tensor::scalar_f32(1.0).unwrap()],
        shape(&[]),
        DType::F32,
        attributes.clone(),
    )
    .unwrap_err();
    assert!(matches!(error, Error::Operator(_)));
    let mut wrong_type = Attributes::new();
    wrong_type.insert("axis".into(), AttributeValue::Float(1.0));
    assert!(matches!(
        run_kernel(
            "Softmax",
            vec![input.clone()],
            shape(&[2, 3]),
            DType::F32,
            wrong_type
        ),
        Err(Error::Operator(_))
    ));
    assert!(matches!(
        run_kernel(
            "Softmax",
            vec![input.clone()],
            shape(&[2, 3]),
            DType::I32,
            attributes.clone(),
        ),
        Err(Error::UnsupportedDataType(_))
    ));
    let mut unknown = Attributes::new();
    unknown.insert("keepdims".into(), AttributeValue::Int(1));
    assert!(matches!(
        run_kernel("Softmax", vec![input], shape(&[2, 3]), DType::F32, unknown),
        Err(Error::Operator(_))
    ));
}

#[test]
fn matmul_matches_independent_matrix_vector_and_dot_products() {
    let matrix_a = Tensor::from_f32(shape(&[2, 3]), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let matrix_b = Tensor::from_f32(shape(&[3, 2]), &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
    let product = run_kernel(
        "MatMul",
        vec![matrix_a.clone(), matrix_b.clone()],
        shape(&[2, 2]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    approx(product.as_f32().unwrap(), &[58.0, 64.0, 139.0, 154.0], 0.0);

    let vector = Tensor::from_f32(shape(&[3]), &[1.0, 2.0, 3.0]).unwrap();
    let dot = run_kernel(
        "MatMul",
        vec![
            vector.clone(),
            Tensor::from_f32(shape(&[3]), &[4.0, 5.0, 6.0]).unwrap(),
        ],
        shape(&[]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    assert_eq!(dot.shape().rank(), 0);
    approx(dot.as_f32().unwrap(), &[32.0], 0.0);

    let matvec = run_kernel(
        "MatMul",
        vec![matrix_a.clone(), vector.clone()],
        shape(&[2]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    approx(matvec.as_f32().unwrap(), &[14.0, 32.0], 0.0);

    let vecmat_matrix = Tensor::from_f32(shape(&[2, 3]), &[3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
    let vecmat = run_kernel(
        "MatMul",
        vec![
            Tensor::from_f32(shape(&[2]), &[1.0, 2.0]).unwrap(),
            vecmat_matrix,
        ],
        shape(&[3]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    approx(vecmat.as_f32().unwrap(), &[15.0, 18.0, 21.0], 0.0);
    let _ = vector;
}

#[test]
fn matmul_supports_batch_broadcast_zero_dimensions_and_errors() {
    let batch =
        Tensor::from_f32(shape(&[2, 2, 2]), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
    let identity = Tensor::from_f32(shape(&[2, 2]), &[1.0, 0.0, 0.0, 1.0]).unwrap();
    let output = run_kernel(
        "MatMul",
        vec![batch, identity.clone()],
        shape(&[2, 2, 2]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    approx(
        output.as_f32().unwrap(),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        0.0,
    );

    let left_zero_k = Tensor::zeros(shape(&[2, 0]), DType::F32).unwrap();
    let right_zero_k = Tensor::zeros(shape(&[0, 3]), DType::F32).unwrap();
    let zero_product = run_kernel(
        "MatMul",
        vec![left_zero_k, right_zero_k],
        shape(&[2, 3]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    assert_eq!(zero_product.as_f32().unwrap(), &[0.0; 6]);

    let empty_batch = Tensor::zeros(shape(&[0, 2, 3]), DType::F32).unwrap();
    let right = Tensor::zeros(shape(&[3, 4]), DType::F32).unwrap();
    let empty = run_kernel(
        "MatMul",
        vec![empty_batch, right],
        shape(&[0, 2, 4]),
        DType::F32,
        Attributes::new(),
    )
    .unwrap();
    assert_eq!(empty.as_f32().unwrap(), &[]);

    let a = Tensor::from_f32(shape(&[2, 3]), &[0.0; 6]).unwrap();
    let b = Tensor::from_f32(shape(&[4, 2]), &[0.0; 8]).unwrap();
    assert!(matches!(
        run_kernel(
            "MatMul",
            vec![a.clone(), b],
            shape(&[2, 2]),
            DType::F32,
            Attributes::new()
        ),
        Err(Error::Operator(_))
    ));
    assert!(matches!(
        run_kernel(
            "MatMul",
            vec![
                Tensor::from_i32(shape(&[2, 2]), &[0; 4]).unwrap(),
                Tensor::from_i32(shape(&[2, 2]), &[0; 4]).unwrap()
            ],
            shape(&[2, 2]),
            DType::F32,
            Attributes::new()
        ),
        Err(Error::UnsupportedDataType(_))
    ));
    let identity_for_error = Tensor::from_f32(shape(&[3, 2]), &[0.0; 6]).unwrap();
    assert!(matches!(
        run_kernel(
            "MatMul",
            vec![a, identity_for_error],
            shape(&[2, 3]),
            DType::F32,
            Attributes::new()
        ),
        Err(Error::InvalidShape(_))
    ));
    let _ = identity;
}

#[test]
fn identity_copies_every_dtype_and_has_no_attributes() {
    let inputs = [
        Tensor::from_f32(shape(&[2]), &[-1.0, f32::NAN]).unwrap(),
        Tensor::from_i32(shape(&[2]), &[i32::MIN, 7]).unwrap(),
        Tensor::from_i64(shape(&[2]), &[i64::MAX, -7]).unwrap(),
        Tensor::from_u8(shape(&[2]), &[0, 255]).unwrap(),
    ];
    for input in inputs {
        let original = input.clone();
        let mut output = run_kernel(
            "Identity",
            vec![input],
            original.shape().clone(),
            original.dtype(),
            Attributes::new(),
        )
        .unwrap();
        match original.dtype() {
            DType::F32 => {
                let left = original.as_f32().unwrap();
                let right = output.as_f32_mut().unwrap();
                assert_eq!(right[0].to_bits(), left[0].to_bits());
                assert!(right[1].is_nan());
                right[0] = 99.0;
                assert_eq!(original.as_f32().unwrap()[0], -1.0);
            }
            DType::I32 => {
                assert_eq!(output.as_i32().unwrap(), original.as_i32().unwrap());
                output.as_i32_mut().unwrap()[0] = 99;
                assert_eq!(original.as_i32().unwrap()[0], i32::MIN);
            }
            DType::I64 => {
                assert_eq!(output.as_i64().unwrap(), original.as_i64().unwrap());
                output.as_i64_mut().unwrap()[0] = 99;
                assert_eq!(original.as_i64().unwrap()[0], i64::MAX);
            }
            DType::U8 => {
                assert_eq!(output.as_u8().unwrap(), original.as_u8().unwrap());
                output.as_u8_mut().unwrap()[0] = 99;
                assert_eq!(original.as_u8().unwrap()[0], 0);
            }
        }
    }
    let mut attributes = Attributes::new();
    attributes.insert("axis".into(), AttributeValue::Int(0));
    assert!(matches!(
        run_kernel(
            "Identity",
            vec![Tensor::from_f32(shape(&[1]), &[1.0]).unwrap()],
            shape(&[1]),
            DType::F32,
            attributes
        ),
        Err(Error::Operator(_))
    ));
}

#[test]
fn kernel_registry_reports_the_cpu_backend_contract() {
    let backend = CpuBackend::new().unwrap();
    assert_eq!(backend.name(), "cpu");
    assert_eq!(backend.device(), "cpu-sequential");
    assert_eq!(backend.kernels().len(), 14);
    assert_eq!(
        backend.kernels().names().collect::<Vec<_>>(),
        [
            "Add",
            "Concat",
            "Flatten",
            "Gemm",
            "GlobalAveragePool",
            "Identity",
            "MatMul",
            "Mul",
            "ReLU",
            "ReduceMean",
            "Reshape",
            "Sigmoid",
            "Softmax",
            "Transpose",
        ]
    );
    assert!(backend.kernels().get("Add").is_some());
    assert!(backend.kernels().get("Abs").is_none());
    assert!(registry()
        .get("Softmax")
        .unwrap()
        .name()
        .starts_with("cpu-"));
    let mut custom = KernelRegistry::new();
    assert!(custom.is_empty());
    assert!(custom
        .register("", registry().get("Add").unwrap().clone())
        .is_err());
    custom
        .register("Add", registry().get("Add").unwrap().clone())
        .unwrap();
    assert!(custom
        .register("Add", registry().get("Add").unwrap().clone())
        .is_err());
}
