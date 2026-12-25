// SPDX-License-Identifier: Apache-2.0
//! Graph IR, validation, shape resolution, edges and deterministic topological order.

#![forbid(unsafe_op_in_unsafe_fn)]

mod graph;
mod ids;
mod node;
mod value;

pub use graph::Graph;
pub use ids::{NodeId, ValueId};
pub use node::{Edge, Node};
pub use value::{Value, ValueKind};
