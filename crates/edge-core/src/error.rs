// SPDX-License-Identifier: Apache-2.0
use std::fmt;

/// Result alias used throughout the workspace.
pub type Result<T> = std::result::Result<T, Error>;

/// Stable error categories exposed by the runtime and the C API.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// An argument, attribute or attribute combination is invalid.
    InvalidArgument(String),
    /// A shape is invalid or incompatible.
    InvalidShape(String),
    /// A data type is unknown or unsupported for this operation.
    UnsupportedDataType(String),
    /// An allocation would exceed the configured memory limit.
    OutOfMemory { requested: usize, limit: usize },
    /// The graph IR is malformed, cyclic or not fully typed.
    Graph(String),
    /// An operator failed, including shape, attribute or data type validation.
    Operator(String),
    /// A node failed during execution.
    Execution { node: String, message: String },
    /// A file could not be read or written.
    Io { path: String, message: String },
    /// A serialized artifact is malformed or outside the supported subset.
    Format(String),
    /// An invariant expected by the runtime was violated.
    Internal(String),
}

impl Error {
    /// Stable, uppercase error category for logs, JSON and the C API.
    pub fn code(&self) -> &'static str {
        match self {
            Error::InvalidArgument(_) => "INVALID_ARGUMENT",
            Error::InvalidShape(_) => "INVALID_SHAPE",
            Error::UnsupportedDataType(_) => "UNSUPPORTED_DTYPE",
            Error::OutOfMemory { .. } => "OUT_OF_MEMORY",
            Error::Graph(_) => "INVALID_GRAPH",
            Error::Operator(_) => "OPERATOR_ERROR",
            Error::Execution { .. } => "EXECUTION_FAILED",
            Error::Io { .. } => "IO_ERROR",
            Error::Format(_) => "FORMAT_ERROR",
            Error::Internal(_) => "INTERNAL_ERROR",
        }
    }

    /// Wrap an I/O error with the path that caused it.
    pub fn io(path: impl Into<String>, error: impl fmt::Display) -> Self {
        Error::Io {
            path: path.into(),
            message: error.to_string(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidArgument(message) => write!(f, "invalid argument: {message}"),
            Error::InvalidShape(message) => write!(f, "invalid shape: {message}"),
            Error::UnsupportedDataType(message) => write!(f, "unsupported data type: {message}"),
            Error::OutOfMemory { requested, limit } => write!(
                f,
                "out of memory: allocation of {requested} bytes exceeds limit {limit} bytes"
            ),
            Error::Graph(message) => write!(f, "invalid graph: {message}"),
            Error::Operator(message) => write!(f, "operator error: {message}"),
            Error::Execution { node, message } => {
                write!(f, "execution failed at node '{node}': {message}")
            }
            Error::Io { path, message } => write!(f, "I/O error for '{path}': {message}"),
            Error::Format(message) => write!(f, "format error: {message}"),
            Error::Internal(message) => write!(f, "internal runtime error: {message}"),
        }
    }
}

impl std::error::Error for Error {}
