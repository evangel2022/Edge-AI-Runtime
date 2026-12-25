// SPDX-License-Identifier: Apache-2.0
//! Core value types, errors, tensor storage and memory allocation for Edge AI Runtime.
//!
//! This crate deliberately has no third-party dependencies. The runtime's compute
//! path never calls another inference engine.

#![forbid(unsafe_op_in_unsafe_fn)]

mod allocator;
mod config;
mod dtype;
mod error;
mod layout;
mod memory_budget;
mod memory_pool;
mod shape;
mod tensor;

pub use allocator::{Allocation, Allocator, SystemAllocator};
pub use config::RuntimeConfig;
pub use dtype::DType;
pub use error::{Error, Result};
pub use layout::Layout;
pub use memory_budget::MemoryBudget;
pub use memory_pool::{MemoryPool, PoolStats};
pub use shape::Shape;
pub use tensor::Tensor;

/// Version of the runtime core.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
