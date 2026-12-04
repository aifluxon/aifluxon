use super::executor::{invocation_from_prepared, ToolExecutionError, ToolExecutor, ToolInvocation};
use super::validation::{
    prepare_tool_call_value_with_validator, prepare_tool_call_with_validator, CompiledToolValidator,
};
use aifluxon_core::{ToolDescriptor, ToolInvocationId, ToolValidationError};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, RwLock};

struct RegisteredToolInner {
    descriptor: ToolDescriptor,
    executor: Arc<dyn ToolExecutor>,
    validator: CompiledToolValidator,
}

#[derive(Clone)]
pub struct RegisteredTool {
    inner: Arc<RegisteredToolInner>,
}

impl RegisteredTool {
    pub fn descriptor(&self) -> &ToolDescriptor {
        &self.inner.descriptor
    }

    pub fn executor(&self) -> Arc<dyn ToolExecutor> {
        Arc::clone(&self.inner.executor)
    }

    pub fn prepare_invocation(
        &self,
        invocation_id: ToolInvocationId,
        raw_arguments: &str,
    ) -> Result<ToolInvocation, ToolExecutionError> {
        let prepared = prepare_tool_call_with_validator(
            &self.inner.descriptor,
            &self.inner.validator,
            raw_arguments,
        )
        .map_err(ToolExecutionError::Validation)?;
        Ok(invocation_from_prepared(invocation_id, prepared))
    }

    pub fn prepare_invocation_value(
        &self,
        invocation_id: ToolInvocationId,
        arguments: Value,
    ) -> Result<ToolInvocation, ToolExecutionError> {
        let prepared = prepare_tool_call_value_with_validator(
            &self.inner.descriptor,
            &self.inner.validator,
            arguments,
        )
        .map_err(ToolExecutionError::Validation)?;
        Ok(invocation_from_prepared(invocation_id, prepared))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ToolRegistryError {
    DuplicateToolName { name: String },
}

impl fmt::Display for ToolRegistryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateToolName { name } => {
                write!(formatter, "Tool `{name}` is already registered.")
            }
        }
    }
}

impl std::error::Error for ToolRegistryError {}

struct ToolRegistryInner {
    tools: HashMap<String, RegisteredTool>,
    sorted_descriptors: Arc<[ToolDescriptor]>,
}

impl Default for ToolRegistryInner {
    fn default() -> Self {
        Self {
            tools: HashMap::new(),
            sorted_descriptors: Arc::from([]),
        }
    }
}

#[derive(Default)]
pub struct ToolRegistry {
    inner: RwLock<ToolRegistryInner>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(
        &self,
        descriptor: ToolDescriptor,
        executor: Arc<dyn ToolExecutor>,
    ) -> Result<(), ToolRegistryError> {
        let name = descriptor.name.clone();
        let validator = CompiledToolValidator::compile(&descriptor.input_schema);
        let registered = RegisteredTool {
            inner: Arc::new(RegisteredToolInner {
                descriptor,
                executor,
                validator,
            }),
        };
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if inner.tools.contains_key(&name) {
            return Err(ToolRegistryError::DuplicateToolName { name });
        }
        let descriptor_for_cache = registered.descriptor().clone();
        inner.tools.insert(name, registered);
        let mut descriptors = Vec::with_capacity(inner.sorted_descriptors.len() + 1);
        descriptors.extend(inner.sorted_descriptors.iter().cloned());
        let insert_at = descriptors
            .binary_search_by(|existing| existing.name.cmp(&descriptor_for_cache.name))
            .unwrap_or_else(|index| index);
        descriptors.insert(insert_at, descriptor_for_cache);
        inner.sorted_descriptors = Arc::from(descriptors);
        Ok(())
    }

    pub fn resolve(&self, name: &str) -> Option<RegisteredTool> {
        self.inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .tools
            .get(name)
            .cloned()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .tools
            .contains_key(name)
    }

    pub fn descriptors(&self) -> Vec<ToolDescriptor> {
        self.inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .sorted_descriptors
            .to_vec()
    }

    pub fn descriptors_shared(&self) -> Arc<[ToolDescriptor]> {
        Arc::clone(
            &self
                .inner
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .sorted_descriptors,
        )
    }

    /// Builds a filtered view sharing precompiled validators and executors.
    pub fn subset(&self, allowed: &[String]) -> Result<Self, String> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut seen = HashSet::with_capacity(allowed.len());
        let mut tools = HashMap::with_capacity(allowed.len());
        let mut descriptors = Vec::with_capacity(allowed.len());
        for name in allowed {
            if !seen.insert(name.as_str()) {
                continue;
            }
            let registered = inner
                .tools
                .get(name)
                .ok_or_else(|| format!("Unknown tool `{name}`."))?;
            descriptors.push(registered.descriptor().clone());
            tools.insert(name.clone(), registered.clone());
        }
        descriptors.sort_by(|left, right| left.name.cmp(&right.name));
        Ok(Self {
            inner: RwLock::new(ToolRegistryInner {
                tools,
                sorted_descriptors: Arc::from(descriptors),
            }),
        })
    }

    pub fn prepare_invocation(
        &self,
        invocation_id: ToolInvocationId,
        name: &str,
        raw_arguments: &str,
    ) -> Result<(ToolInvocation, Arc<dyn ToolExecutor>), ToolExecutionError> {
        let registered = self.resolve(name).ok_or(ToolExecutionError::Validation(
            ToolValidationError::UnknownTool,
        ))?;
        let invocation = registered.prepare_invocation(invocation_id, raw_arguments)?;
        Ok((invocation, registered.executor()))
    }

    pub fn prepare_invocation_value(
        &self,
        invocation_id: ToolInvocationId,
        name: &str,
        arguments: Value,
    ) -> Result<(ToolInvocation, Arc<dyn ToolExecutor>), ToolExecutionError> {
        let registered = self.resolve(name).ok_or(ToolExecutionError::Validation(
            ToolValidationError::UnknownTool,
        ))?;
        let invocation = registered.prepare_invocation_value(invocation_id, arguments)?;
        Ok((invocation, registered.executor()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::executor::{ToolExecutionContext, ToolResult};
    use aifluxon_core::ToolEffect;
    use async_trait::async_trait;
    use serde_json::json;

    struct NoopExecutor;

    #[async_trait]
    impl ToolExecutor for NoopExecutor {
        async fn execute(
            &self,
            _invocation: ToolInvocation,
            _ctx: ToolExecutionContext,
        ) -> Result<ToolResult, ToolExecutionError> {
            Ok(ToolResult {
                value: json!({ "ok": true }),
                content: None,
            })
        }
    }

    fn descriptor(name: &str, effect: ToolEffect) -> ToolDescriptor {
        ToolDescriptor {
            name: name.to_string(),
            description: format!("Execute {name}"),
            input_schema: json!({
                "type": "object",
                "properties": { "query": { "type": "string" } },
                "required": ["query"]
            }),
            effect,
            required_capabilities: Vec::new(),
            parallel_safe: true,
        }
    }

    #[test]
    fn arbitrary_custom_tool_resolves_with_its_descriptor_and_executor() {
        let registry = ToolRegistry::new();
        registry
            .register(
                descriptor("query_inventory", ToolEffect::Network),
                Arc::new(NoopExecutor),
            )
            .unwrap();

        let registered = registry.resolve("query_inventory").unwrap();
        assert_eq!(registered.descriptor().name, "query_inventory");
        assert_eq!(registered.descriptor().effect, ToolEffect::Network);
        assert!(registry.resolve("missing_tool").is_none());
    }

    #[test]
    fn duplicate_registration_is_rejected_explicitly() {
        let registry = ToolRegistry::new();
        registry
            .register(
                descriptor("query_inventory", ToolEffect::Network),
                Arc::new(NoopExecutor),
            )
            .unwrap();
        assert_eq!(
            registry
                .register(
                    descriptor("query_inventory", ToolEffect::PureRead),
                    Arc::new(NoopExecutor),
                )
                .unwrap_err(),
            ToolRegistryError::DuplicateToolName {
                name: "query_inventory".to_string()
            }
        );
    }

    #[test]
    fn unknown_tool_fails_before_argument_preparation() {
        let registry = ToolRegistry::new();
        let result = registry.prepare_invocation(
            ToolInvocationId::new(),
            "missing_tool",
            r#"{"query":"value"}"#,
        );
        assert!(matches!(
            result,
            Err(ToolExecutionError::Validation(
                ToolValidationError::UnknownTool
            ))
        ));
    }
}
