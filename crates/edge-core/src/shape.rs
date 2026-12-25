// SPDX-License-Identifier: Apache-2.0
use crate::error::{Error, Result};
use std::fmt;

/// A statically known, non-negative tensor shape.
///
/// A scalar has rank zero and one element. A shape containing a zero dimension
/// is valid and has zero elements.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    /// Validate dimensions and their checked element count.
    pub fn new(dims: impl AsRef<[usize]>) -> Result<Self> {
        let dims = dims.as_ref();
        let _ = element_count(dims)?;
        Ok(Self {
            dims: dims.to_vec(),
        })
    }

    /// The rank-zero, single-element scalar shape.
    pub fn scalar() -> Self {
        Self { dims: Vec::new() }
    }

    /// Raw dimensions in row-major order.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Number of logical elements, with overflow checked when the shape was built.
    pub fn num_elements(&self) -> usize {
        self.dims.iter().copied().product()
    }

    /// True for the rank-zero scalar shape.
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    /// True when at least one dimension is zero.
    pub fn has_zero_dim(&self) -> bool {
        self.dims.contains(&0)
    }

    /// Parse `[]`, `scalar`, or a dimension list such as `1x4x8`.
    pub fn parse(value: &str) -> Result<Self> {
        let trimmed = value.trim();
        if trimmed.is_empty() || trimmed == "[]" || trimmed.eq_ignore_ascii_case("scalar") {
            return Ok(Self::scalar());
        }
        let mut dims = Vec::new();
        for part in trimmed.split(['x', 'X', ',']) {
            if part.is_empty() {
                return Err(Error::InvalidShape(format!(
                    "shape '{value}' contains an empty dimension"
                )));
            }
            let dim = part.parse::<usize>().map_err(|_| {
                Error::InvalidShape(format!(
                    "'{part}' in shape '{value}' is not an unsigned integer"
                ))
            })?;
            dims.push(dim);
        }
        Self::new(dims)
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.dims.is_empty() {
            return f.write_str("[]");
        }
        for (index, dim) in self.dims.iter().enumerate() {
            if index != 0 {
                f.write_str("x")?;
            }
            write!(f, "{dim}")?;
        }
        Ok(())
    }
}

pub(crate) fn element_count(dims: &[usize]) -> Result<usize> {
    let mut count = 1usize;
    for &dim in dims {
        count = count.checked_mul(dim).ok_or_else(|| {
            Error::InvalidShape(format!(
                "element count overflows usize for shape [{dims:?}]"
            ))
        })?;
    }
    Ok(count)
}
