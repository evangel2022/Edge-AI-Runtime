// SPDX-License-Identifier: Apache-2.0
use edge_core::{DType, Shape};
use edge_ops::{AttributeValue, Attributes, OperatorRegistry, TensorInfo};

fn info(dims: &[usize]) -> TensorInfo {
    TensorInfo {
        dtype: DType::F32,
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
fn reshape_transpose_and_flatten_inference_covers_dynamic_role_static_rules() {
    let shape_attr = attrs(&[("shape", AttributeValue::Ints(vec![-1, 2]))]);
    let result = infer("Reshape", &[info(&[2, 3, 4])], &shape_attr).unwrap();
    assert_eq!(result[0].shape, Shape::new([12, 2]).unwrap());
    let copy_zero = attrs(&[("shape", AttributeValue::Ints(vec![0, -1]))]);
    assert_eq!(
        infer("Reshape", &[info(&[2, 3, 4])], &copy_zero).unwrap()[0].shape,
        Shape::new([2, 12]).unwrap()
    );
    assert!(infer(
        "Reshape",
        &[info(&[2, 3])],
        &attrs(&[("shape", AttributeValue::Ints(vec![-1, -1]))])
    )
    .is_err());
    assert!(infer(
        "Reshape",
        &[info(&[2, 3])],
        &attrs(&[("shape", AttributeValue::Ints(vec![2, 2]))])
    )
    .is_err());
    assert!(infer("Reshape", &[info(&[2, 3])], &Attributes::new()).is_err());

    let transposed = infer(
        "Transpose",
        &[info(&[2, 3, 4])],
        &attrs(&[("perm", AttributeValue::Ints(vec![0, 2, 1]))]),
    )
    .unwrap();
    assert_eq!(transposed[0].shape, Shape::new([2, 4, 3]).unwrap());
    assert_eq!(
        infer("Transpose", &[info(&[2, 3, 4])], &Attributes::new()).unwrap()[0].shape,
        Shape::new([4, 3, 2]).unwrap()
    );
    assert!(infer(
        "Transpose",
        &[info(&[2, 3])],
        &attrs(&[("perm", AttributeValue::Ints(vec![0, 0]))])
    )
    .is_err());

    for (axis, expected) in [
        (-3i64, [1usize, 24]),
        (0, [1, 24]),
        (1, [2, 12]),
        (2, [6, 4]),
        (3, [24, 1]),
    ] {
        let result = infer(
            "Flatten",
            &[info(&[2, 3, 4])],
            &attrs(&[("axis", AttributeValue::Int(axis))]),
        )
        .unwrap();
        assert_eq!(result[0].shape, Shape::new(expected).unwrap());
    }
    assert!(infer(
        "Flatten",
        &[info(&[2, 3])],
        &attrs(&[("axis", AttributeValue::Int(3))])
    )
    .is_err());
}

#[test]
fn concat_and_gemm_handle_variadic_arity_attributes_and_dtypes() {
    let axis = attrs(&[("axis", AttributeValue::Int(-1))]);
    let result = infer(
        "Concat",
        &[info(&[2, 3]), info(&[2, 1]), info(&[2, 4])],
        &axis,
    )
    .unwrap();
    assert_eq!(result[0].shape, Shape::new([2, 8]).unwrap());
    assert!(infer("Concat", &[], &axis).is_err());
    assert!(infer("Concat", &[info(&[2, 3]), info(&[3, 3])], &axis).is_err());
    assert!(infer(
        "Concat",
        &[info(&[2, 3]), info(&[2, 1])],
        &Attributes::new()
    )
    .is_err());
    let mut mixed = info(&[2, 3]);
    mixed.dtype = DType::I32;
    assert!(infer("Concat", &[info(&[2, 3]), mixed], &axis).is_err());

    let a = info(&[2, 3]);
    let b = info(&[3, 4]);
    let c = info(&[4]);
    let gemm = attrs(&[
        ("alpha", AttributeValue::Float(0.5)),
        ("beta", AttributeValue::Float(2.0)),
        ("transA", AttributeValue::Int(0)),
        ("transB", AttributeValue::Int(0)),
    ]);
    assert_eq!(
        infer("Gemm", &[a.clone(), b.clone(), c.clone()], &gemm).unwrap()[0].shape,
        Shape::new([2, 4]).unwrap()
    );
    assert_eq!(
        infer("Gemm", &[a.clone(), b.clone()], &gemm).unwrap()[0].shape,
        Shape::new([2, 4]).unwrap()
    );
    assert!(infer("Gemm", std::slice::from_ref(&a), &gemm).is_err());
    assert!(infer("Gemm", &[a.clone(), b.clone(), c.clone(), c], &gemm).is_err());
    let trans_b = attrs(&[
        ("transB", AttributeValue::Int(1)),
        ("alpha", AttributeValue::Float(2.0)),
    ]);
    assert_eq!(
        infer("Gemm", &[a.clone(), info(&[4, 3])], &trans_b).unwrap()[0].shape,
        Shape::new([2, 4]).unwrap()
    );
    assert!(infer(
        "Gemm",
        &[a.clone(), b.clone()],
        &attrs(&[("transA", AttributeValue::Int(2))])
    )
    .is_err());
    assert!(infer("Gemm", &[a.clone(), b.clone(), info(&[3])], &gemm).is_err());
    let mut int = a;
    int.dtype = DType::I32;
    assert!(infer("Gemm", &[int, b], &gemm).is_err());
}

#[test]
fn reduce_mean_and_global_average_pool_infer_axes_keepdims_and_rank_rules() {
    let reduce_axes = attrs(&[
        ("axes", AttributeValue::Ints(vec![1, -1])),
        ("keepdims", AttributeValue::Int(0)),
    ]);
    assert_eq!(
        infer("ReduceMean", &[info(&[2, 3, 4])], &reduce_axes).unwrap()[0].shape,
        Shape::new([2]).unwrap()
    );
    let keep = attrs(&[
        ("axes", AttributeValue::Ints(vec![1])),
        ("keepdims", AttributeValue::Int(1)),
    ]);
    assert_eq!(
        infer("ReduceMean", &[info(&[2, 3, 4])], &keep).unwrap()[0].shape,
        Shape::new([2, 1, 4]).unwrap()
    );
    assert_eq!(
        infer("ReduceMean", &[info(&[2, 3, 4])], &Attributes::new()).unwrap()[0].shape,
        Shape::new([1, 1, 1]).unwrap()
    );
    assert!(infer(
        "ReduceMean",
        &[info(&[2, 3])],
        &attrs(&[("axes", AttributeValue::Ints(vec![0, 0]))])
    )
    .is_err());
    assert!(infer(
        "ReduceMean",
        &[info(&[2, 3])],
        &attrs(&[("axes", AttributeValue::Ints(vec![2]))])
    )
    .is_err());
    assert!(infer(
        "ReduceMean",
        &[info(&[2, 3])],
        &attrs(&[("keepdims", AttributeValue::Int(2))])
    )
    .is_err());
    let mut int = info(&[2, 3]);
    int.dtype = DType::I32;
    assert!(infer("ReduceMean", &[int], &Attributes::new()).is_err());

    assert_eq!(
        infer(
            "GlobalAveragePool",
            &[info(&[2, 3, 4, 5])],
            &Attributes::new()
        )
        .unwrap()[0]
            .shape,
        Shape::new([2, 3, 1, 1]).unwrap()
    );
    assert_eq!(
        infer("GlobalAveragePool", &[info(&[2, 3, 7])], &Attributes::new()).unwrap()[0].shape,
        Shape::new([2, 3, 1]).unwrap()
    );
    assert!(infer("GlobalAveragePool", &[info(&[2, 3])], &Attributes::new()).is_err());
}
