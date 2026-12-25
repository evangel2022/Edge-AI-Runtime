// SPDX-License-Identifier: Apache-2.0
use edge_core::{DType, Error, Shape};
use edge_ops::{
    builtin_definitions, infer_identity, AttributeValue, Attributes, OperatorDefinition,
    OperatorRegistry, TensorInfo,
};

fn info(dtype: DType, dims: &[usize]) -> TensorInfo {
    TensorInfo {
        dtype,
        shape: Shape::new(dims).unwrap(),
    }
}

fn attrs(pairs: &[(&str, AttributeValue)]) -> Attributes {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_string(), value.clone()))
        .collect()
}

fn infer(
    name: &str,
    inputs: &[TensorInfo],
    attributes: &Attributes,
) -> edge_core::Result<Vec<TensorInfo>> {
    OperatorRegistry::with_builtins()
        .get(name)
        .unwrap()
        .infer(inputs, attributes)
}

#[test]
fn registry_contains_the_p1_ops_and_rejects_duplicates() {
    let registry = OperatorRegistry::with_builtins();
    assert_eq!(
        registry.names().collect::<Vec<_>>(),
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
    assert_eq!(registry.len(), 14);
    assert!(!registry.is_empty());
    assert!(registry.get("Abs").is_none());

    let mut duplicate = OperatorRegistry::with_builtins();
    let definition = builtin_definitions().into_iter().next().unwrap();
    assert!(matches!(
        duplicate.register(definition),
        Err(Error::Operator(_))
    ));
    let mut registry = OperatorRegistry::new();
    let empty_name = OperatorDefinition::new("", 1, 1, &[], infer_identity);
    assert!(matches!(
        registry.register(empty_name),
        Err(Error::Operator(_))
    ));
}

#[test]
fn add_and_mul_infer_multidirectional_broadcast_shapes() {
    let no_attrs = Attributes::new();
    let cases = [
        ((&[2usize, 3, 4][..], &[4usize][..]), vec![2, 3, 4]),
        ((&[2, 1, 4][..], &[1, 3, 1][..]), vec![2, 3, 4]),
        ((&[][..], &[2, 2][..]), vec![2, 2]),
        ((&[0, 3][..], &[1, 3][..]), vec![0, 3]),
        ((&[5, 1][..], &[1, 1][..]), vec![5, 1]),
    ];
    for (op, name) in [("Add", "add"), ("Mul", "mul")] {
        let _ = name;
        for ((left, right), expected) in &cases {
            let result = infer(
                op,
                &[info(DType::F32, left), info(DType::F32, right)],
                &no_attrs,
            )
            .unwrap();
            assert_eq!(
                result,
                vec![TensorInfo {
                    dtype: DType::F32,
                    shape: Shape::new(expected.clone()).unwrap()
                }]
            );
        }
        for dtype in [DType::I32, DType::I64] {
            let result =
                infer(op, &[info(dtype, &[2, 1]), info(dtype, &[1, 3])], &no_attrs).unwrap();
            assert_eq!(result[0].dtype, dtype);
            assert_eq!(result[0].shape, Shape::new([2, 3]).unwrap());
        }
    }

    assert!(matches!(
        infer(
            "Add",
            &[info(DType::F32, &[2, 3]), info(DType::F32, &[2, 2])],
            &no_attrs
        ),
        Err(Error::Operator(_))
    ));
    assert!(matches!(
        infer(
            "Mul",
            &[info(DType::F32, &[3]), info(DType::F32, &[2, 2])],
            &no_attrs
        ),
        Err(Error::Operator(_))
    ));
    assert!(matches!(
        infer(
            "Add",
            &[info(DType::F32, &[1]), info(DType::I32, &[1])],
            &no_attrs
        ),
        Err(Error::UnsupportedDataType(_))
    ));
    assert!(matches!(
        infer(
            "Mul",
            &[info(DType::U8, &[1]), info(DType::U8, &[1])],
            &no_attrs
        ),
        Err(Error::UnsupportedDataType(_))
    ));
    assert!(matches!(
        infer(
            "Add",
            &[
                info(DType::F32, &[1]),
                info(DType::F32, &[2]),
                info(DType::F32, &[1])
            ],
            &no_attrs
        ),
        Err(Error::Operator(_))
    ));
}

#[test]
fn matmul_inference_covers_vectors_matrices_batches_and_zero_dimensions() {
    let no_attrs = Attributes::new();
    let cases = [
        ((&[2usize, 3][..], &[3usize, 4][..]), vec![2, 4]),
        ((&[3][..], &[3, 4][..]), vec![4]),
        ((&[2, 3][..], &[3][..]), vec![2]),
        ((&[3][..], &[3][..]), vec![]),
        ((&[2, 1, 2, 3][..], &[1, 4, 3, 5][..]), vec![2, 4, 2, 5]),
        ((&[2, 0, 3][..], &[3, 4][..]), vec![2, 0, 4]),
        ((&[2, 3][..], &[3, 0][..]), vec![2, 0]),
        ((&[2, 0][..], &[0, 4][..]), vec![2, 4]),
        ((&[0][..], &[0, 4][..]), vec![4]),
    ];
    for ((left, right), expected) in cases {
        let result = infer(
            "MatMul",
            &[info(DType::F32, left), info(DType::F32, right)],
            &no_attrs,
        )
        .unwrap();
        assert_eq!(result[0].shape, Shape::new(expected).unwrap());
        assert_eq!(result[0].dtype, DType::F32);
    }
    for (left, right) in [
        (&[2usize, 3][..], &[4usize, 5][..]),
        (&[2][..], &[3, 4][..]),
        (&[][..], &[][..]),
        (&[2, 2][..], &[3][..]),
        (&[2, 2, 2, 3][..], &[1, 3, 2, 2][..]),
    ] {
        let result = infer(
            "MatMul",
            &[info(DType::F32, left), info(DType::F32, right)],
            &no_attrs,
        );
        assert!(result.is_err(), "expected error for {left:?} x {right:?}");
    }
    assert!(matches!(
        infer(
            "MatMul",
            &[info(DType::I32, &[2, 2]), info(DType::I32, &[2, 2])],
            &no_attrs
        ),
        Err(Error::UnsupportedDataType(_))
    ));
}

#[test]
fn unary_ops_enforce_dtype_and_shape_rules() {
    let no_attrs = Attributes::new();
    for dtype in [DType::F32, DType::I32, DType::I64] {
        let result = infer("ReLU", &[info(dtype, &[2, 3])], &no_attrs).unwrap();
        assert_eq!(result[0].dtype, dtype);
        assert_eq!(result[0].shape, Shape::new([2, 3]).unwrap());
    }
    assert!(matches!(
        infer("ReLU", &[info(DType::U8, &[2])], &no_attrs),
        Err(Error::UnsupportedDataType(_))
    ));
    for name in ["Sigmoid", "Softmax"] {
        let result = infer(name, &[info(DType::F32, &[2, 3])], &no_attrs).unwrap();
        assert_eq!(result[0].shape, Shape::new([2, 3]).unwrap());
        assert!(matches!(
            infer(name, &[info(DType::I32, &[2, 3])], &no_attrs),
            Err(Error::UnsupportedDataType(_))
        ));
    }
    for dtype in [DType::F32, DType::I32, DType::I64, DType::U8] {
        let result = infer("Identity", &[info(dtype, &[0, 2])], &no_attrs).unwrap();
        assert_eq!(result[0].dtype, dtype);
        assert_eq!(result[0].shape, Shape::new([0, 2]).unwrap());
    }
    assert!(matches!(
        infer(
            "Identity",
            &[info(DType::F32, &[1]), info(DType::F32, &[1])],
            &no_attrs
        ),
        Err(Error::Operator(_))
    ));
}

#[test]
fn softmax_axis_attributes_are_validated_and_normalized() {
    let yes = |axis: i64| attrs(&[("axis", AttributeValue::Int(axis))]);
    for (shape, axis) in [
        (&[2usize, 3][..], -1),
        (&[2, 3], 0),
        (&[2, 3], 1),
        (&[2, 3], -2),
    ] {
        let result = infer("Softmax", &[info(DType::F32, shape)], &yes(axis)).unwrap();
        assert_eq!(result[0].shape, Shape::new(shape).unwrap());
    }
    for (shape, axis) in [(&[2usize, 3][..], 2), (&[2, 3], -3), (&[][..], 0)] {
        assert!(matches!(
            infer("Softmax", &[info(DType::F32, shape)], &yes(axis)),
            Err(Error::Operator(_))
        ));
    }
    assert!(matches!(
        infer(
            "Softmax",
            &[info(DType::F32, &[2, 3])],
            &attrs(&[("axis", AttributeValue::Float(1.0))])
        ),
        Err(Error::Operator(_))
    ));
    assert!(matches!(
        infer(
            "Softmax",
            &[info(DType::F32, &[2, 3])],
            &attrs(&[("unknown", AttributeValue::Int(1))])
        ),
        Err(Error::Operator(_))
    ));
    assert!(matches!(
        infer(
            "Add",
            &[info(DType::F32, &[1]), info(DType::F32, &[1])],
            &yes(1)
        ),
        Err(Error::Operator(_))
    ));
}
