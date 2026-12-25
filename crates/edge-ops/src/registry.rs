// SPDX-License-Identifier: Apache-2.0
use crate::builtins::builtin_definitions;
use crate::definition::OperatorDefinition;
use edge_core::{Error, Result};
use std::collections::BTreeMap;

/// Registry of operator definitions, independent of any execution backend.
#[derive(Debug, Clone)]
pub struct OperatorRegistry {
    definitions: BTreeMap<String, OperatorDefinition>,
}

impl OperatorRegistry {
    /// Empty registry.
    pub fn new() -> Self {
        Self {
            definitions: BTreeMap::new(),
        }
    }

    /// Registry containing the seven P0 operators.
    pub fn with_builtins() -> Self {
        let mut registry = Self::new();
        for definition in builtin_definitions() {
            // Built-in names are unique by construction and cannot collide in a
            // fresh registry.
            registry
                .register(definition)
                .expect("built-in operator names are unique");
        }
        registry
    }

    /// Add an operator definition; duplicate names are rejected.
    pub fn register(&mut self, definition: OperatorDefinition) -> Result<()> {
        if definition.name.is_empty() {
            return Err(Error::Operator(
                "operator definition name must not be empty".into(),
            ));
        }
        if self.definitions.contains_key(definition.name) {
            return Err(Error::Operator(format!(
                "operator '{}' is already registered",
                definition.name
            )));
        }
        self.definitions
            .insert(definition.name.to_string(), definition);
        Ok(())
    }

    /// Look up an operator by its canonical name.
    pub fn get(&self, name: &str) -> Option<&OperatorDefinition> {
        self.definitions.get(name)
    }

    /// Registered operator names in deterministic order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.definitions.keys().map(String::as_str)
    }

    /// Number of registered operators.
    pub fn len(&self) -> usize {
        self.definitions.len()
    }

    /// True when no operator is registered.
    pub fn is_empty(&self) -> bool {
        self.definitions.is_empty()
    }
}

impl Default for OperatorRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}
