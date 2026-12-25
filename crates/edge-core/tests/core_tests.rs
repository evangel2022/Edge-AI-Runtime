// SPDX-License-Identifier: Apache-2.0
use edge_core::{
    Allocator, DType, Error, Layout, MemoryPool, RuntimeConfig, Shape, SystemAllocator, Tensor,
};

#[test]
fn shape_and_dtype_contract() {
    let scalar = Shape::scalar();
    assert_eq!(scalar.rank(), 0);
    assert_eq!(scalar.num_elements(), 1);
    assert_eq!(scalar.to_string(), "[]");
    assert_eq!(Shape::parse("[]").unwrap(), scalar);
    assert_eq!(Shape::parse("scalar").unwrap(), scalar);

    let matrix = Shape::parse("2x3x4").unwrap();
    assert_eq!(matrix.dims(), &[2, 3, 4]);
    assert_eq!(matrix.num_elements(), 24);
    assert_eq!(matrix.to_string(), "2x3x4");
    assert_eq!(Shape::parse("2,3,4").unwrap(), matrix);

    let empty = Shape::new([2, 0, 3]).unwrap();
    assert_eq!(empty.num_elements(), 0);
    assert!(empty.has_zero_dim());
    assert!(!matrix.has_zero_dim());
    assert!(matches!(Shape::parse("2xx3"), Err(Error::InvalidShape(_))));
    assert!(matches!(
        Shape::new([usize::MAX, 2]),
        Err(Error::InvalidShape(_))
    ));

    assert_eq!(DType::parse("f32").unwrap(), DType::F32);
    assert_eq!(DType::parse("INT64").unwrap(), DType::I64);
    assert_eq!(DType::parse("uint8").unwrap(), DType::U8);
    assert!(matches!(
        DType::parse("f64"),
        Err(Error::UnsupportedDataType(_))
    ));
    assert_eq!(
        [DType::F32, DType::I32, DType::I64, DType::U8].map(DType::size),
        [4, 4, 8, 1]
    );
    for dtype in [DType::F32, DType::I32, DType::I64, DType::U8] {
        assert_eq!(DType::from_code(dtype.code()).unwrap(), dtype);
    }
    assert!(matches!(DType::from_code(99), Err(Error::Format(_))));
}

#[test]
fn tensor_round_trip_and_deep_clone_all_dtypes() {
    let shape = Shape::new([2, 2]).unwrap();
    let f32_tensor = Tensor::from_f32(shape.clone(), &[1.0, -2.5, 3.25, 4.0]).unwrap();
    assert_eq!(f32_tensor.dtype(), DType::F32);
    assert_eq!(f32_tensor.shape(), &shape);
    assert_eq!(f32_tensor.strides(), &[2, 1]);
    assert_eq!(f32_tensor.offset(), 0);
    assert_eq!(f32_tensor.byte_len(), 16);
    assert!(f32_tensor.is_contiguous());
    assert_eq!(f32_tensor.as_f32().unwrap(), &[1.0, -2.5, 3.25, 4.0]);

    let mut copied = f32_tensor.clone();
    copied.as_f32_mut().unwrap()[0] = 99.0;
    assert_eq!(copied.as_f32().unwrap()[0], 99.0);
    assert_eq!(f32_tensor.as_f32().unwrap()[0], 1.0);

    let i32_tensor = Tensor::from_i32(shape.clone(), &[i32::MIN, -1, 0, i32::MAX]).unwrap();
    assert_eq!(i32_tensor.as_i32().unwrap(), &[i32::MIN, -1, 0, i32::MAX]);
    assert!(matches!(
        i32_tensor.as_f32(),
        Err(Error::UnsupportedDataType(_))
    ));

    let i64_tensor = Tensor::from_i64(shape.clone(), &[i64::MIN, -1, 0, i64::MAX]).unwrap();
    assert_eq!(i64_tensor.as_i64().unwrap(), &[i64::MIN, -1, 0, i64::MAX]);
    let u8_tensor = Tensor::from_u8(shape.clone(), &[0, 1, 127, 255]).unwrap();
    assert_eq!(u8_tensor.as_u8().unwrap(), &[0, 1, 127, 255]);
    assert_eq!(u8_tensor.byte_len(), 4);

    for dtype in [DType::F32, DType::I32, DType::I64, DType::U8] {
        let zero = Tensor::zeros(shape.clone(), dtype).unwrap();
        assert_eq!(zero.dtype(), dtype);
        assert_eq!(zero.num_elements(), 4);
        match dtype {
            DType::F32 => assert_eq!(zero.as_f32().unwrap(), &[0.0; 4]),
            DType::I32 => assert_eq!(zero.as_i32().unwrap(), &[0; 4]),
            DType::I64 => assert_eq!(zero.as_i64().unwrap(), &[0; 4]),
            DType::U8 => assert_eq!(zero.as_u8().unwrap(), &[0; 4]),
        }
    }
}

#[test]
fn tensor_rejects_bad_lengths_dtypes_and_shapes() {
    let shape = Shape::new([2, 2]).unwrap();
    assert!(matches!(
        Tensor::from_f32(shape.clone(), &[1.0, 2.0, 3.0]),
        Err(Error::InvalidShape(_))
    ));
    let tensor = Tensor::from_f32(shape.clone(), &[1.0, 2.0, 3.0, 4.0]).unwrap();
    assert!(matches!(
        tensor.as_i32(),
        Err(Error::UnsupportedDataType(_))
    ));
    let mut wrong_shape = Tensor::zeros(Shape::new([4]).unwrap(), DType::F32).unwrap();
    assert!(matches!(
        wrong_shape.copy_from(&tensor),
        Err(Error::InvalidShape(_))
    ));
    let wrong_dtype = Tensor::zeros(shape.clone(), DType::I32).unwrap();
    assert!(matches!(
        wrong_shape.copy_from(&wrong_dtype),
        Err(Error::UnsupportedDataType(_))
    ));
}

#[test]
fn strided_layout_gather_transpose_and_copy() {
    let base =
        Tensor::from_f32(Shape::new([2, 3]).unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let transposed = base.clone().transpose(&[1, 0]).unwrap();
    assert_eq!(transposed.shape(), &Shape::new([3, 2]).unwrap());
    assert_eq!(transposed.strides(), &[1, 3]);
    assert_eq!(transposed.offset(), 0);
    assert!(!transposed.is_contiguous());
    assert!(matches!(
        transposed.as_f32(),
        Err(Error::InvalidArgument(_))
    ));

    let dense = transposed.to_contiguous().unwrap();
    assert!(dense.is_contiguous());
    assert_eq!(dense.shape(), transposed.shape());
    assert_eq!(dense.as_f32().unwrap(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

    let mut destination = Tensor::zeros(dense.shape().clone(), DType::F32).unwrap();
    destination.copy_from(&transposed).unwrap();
    assert_eq!(destination.as_f32().unwrap(), dense.as_f32().unwrap());
    assert!(
        transposed.clone().as_f32().is_ok(),
        "cloning a strided value returns a contiguous copy"
    );
    let cloned = transposed.clone();
    assert!(cloned.is_contiguous());
    assert_eq!(cloned.as_f32().unwrap(), dense.as_f32().unwrap());

    let source = Tensor::from_f32(Shape::new([3, 2]).unwrap(), &[0.0; 6]).unwrap();
    let destination_base = Tensor::from_f32(Shape::new([2, 3]).unwrap(), &[0.0; 6]).unwrap();
    let mut bad_destination = destination_base.transpose(&[1, 0]).unwrap();
    assert_eq!(bad_destination.shape(), source.shape());
    assert!(!bad_destination.is_contiguous());
    assert!(matches!(
        bad_destination.copy_from(&source),
        Err(Error::InvalidArgument(_))
    ));

    let reshaped = base.clone().reshape(Shape::new([3, 2]).unwrap()).unwrap();
    assert_eq!(reshaped.as_f32().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert!(matches!(
        base.clone().reshape(Shape::new([4, 2]).unwrap()),
        Err(Error::InvalidShape(_))
    ));
    let strided_for_reshape = base.clone().transpose(&[1, 0]).unwrap();
    assert!(matches!(
        strided_for_reshape.reshape(Shape::new([2, 3]).unwrap()),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        base.clone().transpose(&[0, 0]),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        base.clone().transpose(&[0]),
        Err(Error::InvalidShape(_))
    ));
    assert!(Layout::from_strides(&base.shape().clone(), vec![1], 0).is_err());
}

#[test]
fn empty_tensors_and_scalars_are_well_defined() {
    for dims in [vec![0usize], vec![2, 0, 3], vec![0, 0]] {
        let shape = Shape::new(dims).unwrap();
        let tensor = Tensor::zeros(shape.clone(), DType::F32).unwrap();
        assert_eq!(tensor.num_elements(), 0);
        assert_eq!(tensor.byte_len(), 0);
        assert_eq!(tensor.as_f32().unwrap(), &[]);
        let copy = tensor.clone();
        assert_eq!(copy.shape(), &shape);
        let mut destination = Tensor::zeros(shape.clone(), DType::U8).unwrap();
        assert_eq!(destination.as_u8().unwrap(), &[]);
        let mut source = Tensor::zeros(shape.clone(), DType::U8).unwrap();
        destination.copy_from(&source).unwrap();
        source
            .as_u8_mut()
            .unwrap()
            .iter_mut()
            .for_each(|value| *value = 1);
    }

    let scalar = Tensor::from_u8(Shape::scalar(), &[7]).unwrap();
    assert_eq!(scalar.shape().rank(), 0);
    assert_eq!(scalar.as_u8().unwrap(), &[7]);
    let scalar_copy = scalar.clone();
    assert_eq!(scalar_copy.as_u8().unwrap(), &[7]);
    let mut scalar_destination = Tensor::zeros(Shape::scalar(), DType::U8).unwrap();
    scalar_destination.copy_from(&scalar).unwrap();
    assert_eq!(scalar_destination.as_u8().unwrap(), &[7]);
}

#[test]
fn memory_pool_reuses_best_fit_and_returns_blocks() {
    let pool = MemoryPool::new(1024).unwrap();
    let before = pool.stats();
    assert_eq!(before.allocations, 0);
    let first = pool.allocate(100).unwrap();
    assert_eq!(first.as_ptr() as usize % 8, 0);
    let after_first = pool.stats();
    assert_eq!(after_first.allocations - before.allocations, 1);
    assert_eq!(after_first.reservations - before.reservations, 1);
    assert!(after_first.in_use_bytes >= 100);
    assert_eq!(after_first.limit_bytes, 1024);
    drop(first);
    let after_drop = pool.stats();
    assert_eq!(after_drop.in_use_bytes, 0);
    assert_eq!(after_drop.free_blocks, 1);
    assert!(after_drop.peak_in_use_bytes >= 100);

    // The 60-byte request (rounded to 64) may reuse the previously reserved
    // 128-byte block; either way it must not reserve another block.
    let second = pool.allocate(60).unwrap();
    let after_second = pool.stats();
    assert_eq!(after_second.reservations, after_drop.reservations);
    assert_eq!(after_second.reuses - after_drop.reuses, 1);
    drop(second);

    let third = pool.allocate(200).unwrap();
    let after_third = pool.stats();
    assert_eq!(after_third.reservations - after_drop.reservations, 1);
    assert!(after_third.reserved_bytes >= after_third.in_use_bytes);
    drop(third);
    assert_eq!(pool.stats().in_use_bytes, 0);
}

#[test]
fn memory_pool_enforces_hard_limit_and_recovers_after_release() {
    let pool = MemoryPool::new(300).unwrap();
    let large = pool.allocate(200).unwrap(); // 256-byte block
    let failure = pool.allocate(100).unwrap_err(); // another 128-byte block would exceed 300
    match failure {
        Error::OutOfMemory { requested, limit } => {
            assert!(requested >= 100);
            assert_eq!(limit, 300);
        }
        other => panic!("expected OutOfMemory, got {other:?}"),
    }
    let during_failure = pool.stats();
    assert!(during_failure.reserved_bytes <= 300);
    drop(large);
    let reused = pool.allocate(100).unwrap();
    let after = pool.stats();
    assert_eq!(after.reservations, during_failure.reservations);
    assert_eq!(after.reuses - during_failure.reuses, 1);
    drop(reused);
    assert_eq!(pool.stats().in_use_bytes, 0);
    assert!(matches!(MemoryPool::new(0), Err(Error::InvalidArgument(_))));
}

#[test]
fn system_allocator_and_config_errors_are_reported() {
    let allocation = SystemAllocator.allocate(0).unwrap();
    assert_eq!(allocation.byte_len(), 0);
    assert_eq!(allocation.capacity_bytes(), 0);
    let allocation = SystemAllocator.allocate(13).unwrap();
    assert_eq!(allocation.byte_len(), 13);
    assert!(allocation.capacity_bytes() >= 13);
    assert_eq!(allocation.capacity_bytes() % 8, 0);
    assert_eq!(allocation.as_ptr() as usize % 8, 0);

    let mut config = RuntimeConfig::default();
    assert!(config.validate().is_ok());
    config.max_nodes = 0;
    assert!(matches!(config.validate(), Err(Error::InvalidArgument(_))));

    let error = Error::io("missing.onnx", "file not found");
    assert_eq!(error.code(), "IO_ERROR");
    assert!(error.to_string().contains("missing.onnx"));
    assert!(Error::Graph("cycle".into()).to_string().contains("cycle"));
}

#[test]
fn reused_pool_blocks_are_zero_filled_for_p0_zero_contract() {
    let pool = MemoryPool::new(4096).unwrap();
    {
        let mut tensor = Tensor::zeros_in(&pool, Shape::new([8]).unwrap(), DType::F32).unwrap();
        tensor.as_f32_mut().unwrap().fill(42.0);
        assert_eq!(tensor.as_f32().unwrap()[0], 42.0);
    }
    let second = Tensor::zeros_in(&pool, Shape::new([8]).unwrap(), DType::F32).unwrap();
    assert_eq!(second.as_f32().unwrap(), &[0.0; 8]);
    drop(second);
    assert_eq!(pool.stats().in_use_bytes, 0);
}
