// SPDX-License-Identifier: Apache-2.0
use crate::error::{Error, Result};
use crate::shape::{element_count, Shape};

/// Stride and offset metadata for a tensor's storage.
///
/// Strides are measured in elements. Negative strides are not supported in P0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    strides: Vec<usize>,
    offset: usize,
}

impl Layout {
    /// Dense row-major layout with offset zero.
    pub fn contiguous(shape: &Shape) -> Self {
        let dims = shape.dims();
        let mut strides = vec![1usize; dims.len()];
        let mut stride = 1usize;
        for index in (0..dims.len()).rev() {
            strides[index] = stride;
            // The shape was validated, but zero dimensions can make the product
            // zero. Saturating arithmetic here only describes metadata for an
            // empty shape and is never used to address an element.
            stride = stride.saturating_mul(dims[index]);
        }
        Self { strides, offset: 0 }
    }

    /// Build and validate a strided layout for `shape`.
    pub fn from_strides(shape: &Shape, strides: Vec<usize>, offset: usize) -> Result<Self> {
        if strides.len() != shape.rank() {
            return Err(Error::InvalidShape(format!(
                "layout has {} strides but shape {} has rank {}",
                strides.len(),
                shape,
                shape.rank()
            )));
        }
        let layout = Self { strides, offset };
        layout.max_linear_offset(shape)?;
        Ok(layout)
    }

    /// Strides in element units.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Element offset of logical index zero.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// True when logical row-major traversal addresses contiguous elements.
    pub fn is_contiguous(&self, shape: &Shape) -> bool {
        let mut expected = 1usize;
        for index in (0..shape.rank()).rev() {
            let dim = shape.dims()[index];
            if dim != 1 && self.strides[index] != expected {
                return false;
            }
            expected = expected.saturating_mul(dim);
        }
        true
    }

    /// Highest storage offset (not count) addressed by any element.
    pub fn max_linear_offset(&self, shape: &Shape) -> Result<usize> {
        let mut max_offset = self.offset;
        if shape.num_elements() == 0 {
            return Ok(max_offset);
        }
        for (index, (&dim, &stride)) in shape.dims().iter().zip(self.strides.iter()).enumerate() {
            let span = (dim - 1).checked_mul(stride).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "stride overflow at dimension {index} for shape {shape}"
                ))
            })?;
            max_offset = max_offset.checked_add(span).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "offset overflow at dimension {index} for shape {shape}"
                ))
            })?;
        }
        Ok(max_offset)
    }

    /// Number of elements a backing buffer must contain.
    pub fn required_elements(&self, shape: &Shape, dtype_size: usize) -> Result<usize> {
        let elements = if shape.num_elements() == 0 {
            self.offset
        } else {
            self.max_linear_offset(shape)?
                .checked_add(1)
                .ok_or_else(|| Error::InvalidShape("tensor span overflows usize".into()))?
        };
        if dtype_size == 0 {
            return Err(Error::Internal("zero-sized tensor dtype".into()));
        }
        // Reuse overflow checks with the same error style as shapes.
        let _ = element_count(&[elements, 1]);
        Ok(elements)
    }
}
