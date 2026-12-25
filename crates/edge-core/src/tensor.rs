// SPDX-License-Identifier: Apache-2.0
use crate::allocator::{Allocation, Allocator, SystemAllocator};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::shape::Shape;
use std::fmt;

/// A typed, strided tensor that owns its backing allocation.
///
/// Cloning a `Tensor` copies its logical contents into new contiguous storage.
/// Execution graphs share read-only tensors through `Arc<Tensor>` instead.
pub struct Tensor {
    allocation: Allocation,
    dtype: DType,
    shape: Shape,
    layout: Layout,
}

impl Tensor {
    /// Allocate a zero-filled contiguous tensor on the system heap.
    pub fn zeros(shape: Shape, dtype: DType) -> Result<Self> {
        Self::zeros_in(&SystemAllocator, shape, dtype)
    }

    /// Allocate a zero-filled contiguous tensor using `allocator`.
    pub fn zeros_in(allocator: &dyn Allocator, shape: Shape, dtype: DType) -> Result<Self> {
        let layout = Layout::contiguous(&shape);
        Self::allocate_with_layout(allocator, dtype, shape, layout)
    }

    /// Create a contiguous rank-zero f32 tensor.
    pub fn scalar_f32(value: f32) -> Result<Self> {
        Self::from_f32(Shape::scalar(), &[value])
    }

    fn allocate_with_layout(
        allocator: &dyn Allocator,
        dtype: DType,
        shape: Shape,
        layout: Layout,
    ) -> Result<Self> {
        let required_elements = layout.required_elements(&shape, dtype.size())?;
        let byte_len = required_elements.checked_mul(dtype.size()).ok_or_else(|| {
            Error::InvalidShape(format!("tensor byte size overflows for {shape}"))
        })?;
        let allocation = allocator.allocate(byte_len)?;
        Ok(Self {
            allocation,
            dtype,
            shape,
            layout,
        })
    }

    fn from_typed<T: Copy>(shape: Shape, dtype: DType, data: &[T]) -> Result<Self> {
        let expected = shape.num_elements();
        if data.len() != expected {
            return Err(Error::InvalidShape(format!(
                "expected {expected} elements for shape {shape}, got {}",
                data.len()
            )));
        }
        if std::mem::size_of::<T>() != dtype.size() {
            return Err(Error::Internal(format!(
                "constructor element size {} does not match dtype {dtype}",
                std::mem::size_of::<T>()
            )));
        }
        let mut tensor = Self::zeros(shape, dtype)?;
        if !data.is_empty() {
            // SAFETY: both slices are valid for `expected` elements, have the
            // same copyable element type, and allocation is 8-byte aligned.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().cast::<u8>(),
                    tensor.allocation.as_mut_ptr(),
                    expected * dtype.size(),
                );
            }
        }
        Ok(tensor)
    }

    /// Create a contiguous f32 tensor.
    pub fn from_f32(shape: Shape, data: &[f32]) -> Result<Self> {
        Self::from_typed(shape, DType::F32, data)
    }

    /// Create a contiguous i32 tensor.
    pub fn from_i32(shape: Shape, data: &[i32]) -> Result<Self> {
        Self::from_typed(shape, DType::I32, data)
    }

    /// Create a contiguous i64 tensor.
    pub fn from_i64(shape: Shape, data: &[i64]) -> Result<Self> {
        Self::from_typed(shape, DType::I64, data)
    }

    /// Create a contiguous u8 tensor.
    pub fn from_u8(shape: Shape, data: &[u8]) -> Result<Self> {
        Self::from_typed(shape, DType::U8, data)
    }

    /// Element data type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Logical shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Stride and offset metadata.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Strides in element units.
    pub fn strides(&self) -> &[usize] {
        self.layout.strides()
    }

    /// Element offset into the allocation.
    pub fn offset(&self) -> usize {
        self.layout.offset()
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Number of logical elements.
    pub fn num_elements(&self) -> usize {
        self.shape.num_elements()
    }

    /// Logical byte length of the tensor values (not its strided span).
    pub fn byte_len(&self) -> usize {
        self.num_elements() * self.dtype.size()
    }

    /// True when values can be read as a dense row-major slice.
    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous(&self.shape)
    }

    /// Copy logical contents into a new contiguous tensor.
    pub fn to_contiguous(&self) -> Result<Self> {
        if self.is_contiguous() {
            return Ok(self.clone());
        }
        let mut output = Self::zeros(self.shape.clone(), self.dtype)?;
        let element_size = self.dtype.size();
        for linear in 0..self.num_elements() {
            let source = self.storage_offset(linear)? * element_size;
            let target = linear * element_size;
            // SAFETY: both offsets were bounds checked against their allocations
            // and the byte ranges cannot overlap because `output` is newly allocated.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.allocation.as_ptr().add(source),
                    output.allocation.as_mut_ptr().add(target),
                    element_size,
                );
            }
        }
        Ok(output)
    }

    /// Reinterpret an owned tensor's shape without copying.
    ///
    /// Only contiguous tensors can be reshaped. The element count must match.
    pub fn reshape(self, new_shape: Shape) -> Result<Self> {
        if self.num_elements() != new_shape.num_elements() {
            return Err(Error::InvalidShape(format!(
                "cannot reshape {} ({} elements) to {} ({} elements)",
                self.shape,
                self.num_elements(),
                new_shape,
                new_shape.num_elements()
            )));
        }
        if !self.is_contiguous() {
            return Err(Error::InvalidArgument(
                "reshape requires a contiguous tensor; call to_contiguous first".into(),
            ));
        }
        let layout = Layout::from_strides(
            &new_shape,
            Layout::contiguous(&new_shape).strides().to_vec(),
            self.offset(),
        )?;
        Ok(Self {
            layout,
            shape: new_shape,
            ..self
        })
    }

    /// Permute dimensions without copying. The result usually needs contiguous conversion.
    pub fn transpose(self, permutation: &[usize]) -> Result<Self> {
        let rank = self.rank();
        if permutation.len() != rank {
            return Err(Error::InvalidShape(format!(
                "transpose permutation has length {}, expected {rank}",
                permutation.len()
            )));
        }
        let mut seen = vec![false; rank];
        for &axis in permutation {
            if axis >= rank || seen[axis] {
                return Err(Error::InvalidShape(format!(
                    "transpose permutation {permutation:?} is not a permutation of 0..{rank}"
                )));
            }
            seen[axis] = true;
        }
        let dims: Vec<usize> = permutation
            .iter()
            .map(|&axis| self.shape.dims()[axis])
            .collect();
        let strides: Vec<usize> = permutation
            .iter()
            .map(|&axis| self.layout.strides()[axis])
            .collect();
        let shape = Shape::new(dims)?;
        let layout = Layout::from_strides(&shape, strides, self.offset())?;
        Ok(Self {
            allocation: self.allocation,
            dtype: self.dtype,
            shape,
            layout,
        })
    }

    /// Borrow logical elements when contiguous and of the requested type.
    pub fn as_f32(&self) -> Result<&[f32]> {
        let count = self.typed_count(DType::F32)?;
        Ok(self.typed_slice::<f32>(count))
    }

    /// Mutably borrow logical elements when contiguous and of the requested type.
    pub fn as_f32_mut(&mut self) -> Result<&mut [f32]> {
        let count = self.typed_count(DType::F32)?;
        Ok(self.typed_slice_mut::<f32>(count))
    }

    /// Borrow logical elements when contiguous and of the requested type.
    pub fn as_i32(&self) -> Result<&[i32]> {
        let count = self.typed_count(DType::I32)?;
        Ok(self.typed_slice::<i32>(count))
    }

    /// Mutably borrow logical elements when contiguous and of the requested type.
    pub fn as_i32_mut(&mut self) -> Result<&mut [i32]> {
        let count = self.typed_count(DType::I32)?;
        Ok(self.typed_slice_mut::<i32>(count))
    }

    /// Borrow logical elements when contiguous and of the requested type.
    pub fn as_i64(&self) -> Result<&[i64]> {
        let count = self.typed_count(DType::I64)?;
        Ok(self.typed_slice::<i64>(count))
    }

    /// Mutably borrow logical elements when contiguous and of the requested type.
    pub fn as_i64_mut(&mut self) -> Result<&mut [i64]> {
        let count = self.typed_count(DType::I64)?;
        Ok(self.typed_slice_mut::<i64>(count))
    }

    /// Borrow logical elements when contiguous and of the requested type.
    pub fn as_u8(&self) -> Result<&[u8]> {
        let count = self.typed_count(DType::U8)?;
        Ok(self.typed_slice::<u8>(count))
    }

    /// Mutably borrow logical elements when contiguous and of the requested type.
    pub fn as_u8_mut(&mut self) -> Result<&mut [u8]> {
        let count = self.typed_count(DType::U8)?;
        Ok(self.typed_slice_mut::<u8>(count))
    }

    /// Copy all logical values from a tensor with matching shape and dtype.
    ///
    /// The destination must be contiguous. A non-contiguous source is gathered
    /// first, so layouts may differ.
    pub fn copy_from(&mut self, source: &Tensor) -> Result<()> {
        if self.dtype != source.dtype {
            return Err(Error::UnsupportedDataType(format!(
                "cannot copy {} data into {} tensor",
                source.dtype, self.dtype
            )));
        }
        if self.shape != source.shape {
            return Err(Error::InvalidShape(format!(
                "cannot copy shape {} into {}",
                source.shape, self.shape
            )));
        }
        if !self.is_contiguous() {
            return Err(Error::InvalidArgument(
                "copy destination must be contiguous".into(),
            ));
        }
        let byte_count = self.byte_len();
        if byte_count == 0 {
            return Ok(());
        }
        if source.is_contiguous() {
            let source_start = source.offset() * source.dtype.size();
            // SAFETY: both tensors have equal shapes/dtypes and contiguous spans
            // within valid, disjoint allocations.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source.allocation.as_ptr().add(source_start),
                    self.allocation.as_mut_ptr(),
                    byte_count,
                );
            }
        } else {
            let contiguous = source.to_contiguous()?;
            self.copy_from(&contiguous)?;
        }
        Ok(())
    }

    fn typed_count(&self, expected: DType) -> Result<usize> {
        if self.dtype != expected {
            return Err(Error::UnsupportedDataType(format!(
                "tensor is {}, not {expected}",
                self.dtype
            )));
        }
        if !self.is_contiguous() {
            return Err(Error::InvalidArgument(format!(
                "tensor with shape {} is not contiguous; call to_contiguous first",
                self.shape
            )));
        }
        Ok(self.num_elements())
    }

    fn typed_slice<T: Copy>(&self, count: usize) -> &[T] {
        if count == 0 {
            return &[];
        }
        debug_assert_eq!(std::mem::size_of::<T>(), self.dtype.size());
        let start = self.offset() * self.dtype.size();
        // SAFETY: the allocation is 8-byte aligned (enough for every P0 dtype),
        // has a checked span covering offset plus all elements, and T matches dtype.
        unsafe {
            std::slice::from_raw_parts(self.allocation.as_ptr().add(start).cast::<T>(), count)
        }
    }

    fn typed_slice_mut<T: Copy>(&mut self, count: usize) -> &mut [T] {
        if count == 0 {
            return &mut [];
        }
        debug_assert_eq!(std::mem::size_of::<T>(), self.dtype.size());
        let start = self.offset() * self.dtype.size();
        // SAFETY: `&mut self` guarantees exclusive access to this tensor's owned
        // allocation; span and alignment were validated at construction.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.allocation.as_mut_ptr().add(start).cast::<T>(),
                count,
            )
        }
    }

    fn storage_offset(&self, linear: usize) -> Result<usize> {
        if linear >= self.num_elements() {
            return Err(Error::InvalidArgument(format!(
                "linear index {linear} is outside tensor with {} elements",
                self.num_elements()
            )));
        }
        let mut remaining = linear;
        let mut storage = self.offset();
        for index in (0..self.rank()).rev() {
            let dim = self.shape.dims()[index];
            let coordinate = remaining % dim;
            remaining /= dim;
            storage = storage
                .checked_add(coordinate.saturating_mul(self.strides()[index]))
                .ok_or_else(|| Error::InvalidShape("storage offset overflow".into()))?;
        }
        Ok(storage)
    }
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        // Cloning is a value copy, never an aliasing handle. Callers that need
        // shared read-only data use `Arc<Tensor>`.
        let mut output =
            Self::zeros(self.shape.clone(), self.dtype).expect("validated shape must allocate");
        output
            .copy_from(self)
            .expect("same shape and dtype must copy after contiguous clone allocation");
        output
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .field("strides", &self.strides())
            .field("offset", &self.offset())
            .field("contiguous", &self.is_contiguous())
            .field("byte_len", &self.byte_len())
            .finish()
    }
}
