// SPDX-License-Identifier: Apache-2.0
use edge_core::{Allocator, DType, Layout, MemoryPool, Shape, Tensor};

/// Small, bounded test intended to be runnable under `cargo +nightly miri test`.
/// The current execution environment has no Miri component; this test still
/// runs in normal regression and exercises the unsafe storage/slice boundaries.
#[test]
fn miri_smoke_storage_pool_layout_and_copy_paths() {
    let pool = MemoryPool::new(2048).unwrap();
    let shape = Shape::new([2, 3]).unwrap();
    let mut tensor = Tensor::zeros_in(&pool, shape.clone(), DType::F32).unwrap();
    tensor
        .as_f32_mut()
        .unwrap()
        .copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let transposed = tensor.clone().transpose(&[1, 0]).unwrap();
    assert!(!transposed.is_contiguous());
    let dense = transposed.to_contiguous().unwrap();
    assert_eq!(dense.as_f32().unwrap(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    let mut destination = Tensor::zeros_in(&pool, transposed.shape().clone(), DType::F32).unwrap();
    destination.copy_from(&transposed).unwrap();
    assert_eq!(
        destination.as_f32().unwrap(),
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
    let layout = Layout::from_strides(&Shape::new([2, 3]).unwrap(), vec![1, 2], 0).unwrap();
    assert_eq!(layout.strides(), &[1, 2]);
    assert!(Layout::from_strides(&Shape::new([2, 3]).unwrap(), vec![1], 0).is_err());
    drop(transposed);
    drop(destination);
    drop(dense);
    drop(tensor);
    let empty = Tensor::zeros(Shape::new([0, 4]).unwrap(), DType::U8).unwrap();
    assert_eq!(empty.as_u8().unwrap(), &[]);
    let reused = Tensor::zeros_in(&pool, Shape::new([2, 3]).unwrap(), DType::F32).unwrap();
    assert_eq!(reused.as_f32().unwrap(), &[0.0; 6]);
    drop(reused);
    let raw = pool.allocate(33).unwrap();
    assert_eq!(raw.as_ptr() as usize % 8, 0);
    drop(raw);
    assert_eq!(pool.stats().in_use_bytes, 0);
}
