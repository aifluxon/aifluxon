use super::executor::{invocation_from_prepared, ToolExecutionError, ToolExecutor, ToolInvocation};
use super::validation::{
    prepare_tool_call_value_with_validator, prepare_tool_call_with_validator, CompiledToolValidator,
};
use aifluxon_core::{ToolDescriptor, ToolInvocationId, ToolValidationError};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, RwLock};

/// On-demand fallback resolver invoked by [`ToolRegistry::resolve`] when a tool
/// name is not present in the static map (e.g. dynamic MCP tool catalogs, tool
/// aliases, or lazily loaded extensions).
pub trait DynamicToolResolver: Send + Sync {
    fn resolve(&self, name: &str) -> Option<RegisteredTool>;
}

/// Optional per-turn advertisement filter decoupling the executable registry
/// from the tool descriptors exposed to the model.
pub type ToolAdvertisementFilter = Arc<dyn Fn(&ToolDescriptor) -> bool + Send + Sync>;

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
    pub fn new(descriptor: ToolDescriptor, executor: Arc<dyn ToolExecutor>) -> Self {
        let validator = CompiledToolValidator::compile(&descriptor.input_schema);
        Self {
            inner: Arc::new(RegisteredToolInner {
                descriptor,
                executor,
                validator,
            }),
        }
    }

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

#[derive(Default)]
struct ToolRegistryInner {
    tools: HashMap<String, RegisteredTool>,
    hidden: HashSet<String>,
    sorted_descriptors: Arc<[ToolDescriptor]>,
    dynamic_resolver: Option<Arc<dyn DynamicToolResolver>>,
    advertisement_filter: Option<ToolAdvertisementFilter>,
}

impl ToolRegistryInner {
    fn rebuild_sorted_descriptors(&mut self) {
        let mut descriptors: Vec<ToolDescriptor> = self
            .tools
            .iter()
            .filter(|(name, _)| !self.hidden.contains(*name))
            .map(|(_, registered)| registered.descriptor().clone())
            .collect();
        descriptors.sort_by(|left, right| left.name.cmp(&right.name));
        self.sorted_descriptors = Arc::from(descriptors);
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
        self.register_inner(descriptor, executor, false, false)
    }

    /// Registers an executable tool that can be resolved and invoked by name
    /// without being advertised in [`Self::descriptors`] (useful for large MCP
    /// catalogs past the model prompt budget or compatibility aliases).
    pub fn register_hidden(
        &self,
        descriptor: ToolDescriptor,
        executor: Arc<dyn ToolExecutor>,
    ) -> Result<(), ToolRegistryError> {
        self.register_inner(descriptor, executor, true, false)
    }

    /// Inserts or replaces an advertised executable tool in place.
    pub fn upsert(&self, descriptor: ToolDescriptor, executor: Arc<dyn ToolExecutor>) {
        let _ = self.register_inner(descriptor, executor, false, true);
    }

    /// Inserts or replaces a hidden executable tool in place.
    pub fn upsert_hidden(&self, descriptor: ToolDescriptor, executor: Arc<dyn ToolExecutor>) {
        let _ = self.register_inner(descriptor, executor, true, true);
    }

    /// Removes a previously registered tool by name, returning whether it existed.
    pub fn unregister(&self, name: &str) -> bool {
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let removed = inner.tools.remove(name).is_some();
        let was_hidden = inner.hidden.remove(name);
        if removed && !was_hidden {
            inner.rebuild_sorted_descriptors();
        }
        removed
    }

    /// Attaches a dynamic fallback resolver queried when [`Self::resolve`] misses
    /// the static tool map. Not inherited by [`Self::subset`] allowlists.
    pub fn set_dynamic_resolver(&self, resolver: Option<Arc<dyn DynamicToolResolver>>) {
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.dynamic_resolver = resolver;
    }

    /// Attaches an optional filter applied to [`Self::descriptors`] and
    /// [`Self::descriptors_with_budget`] without affecting [`Self::resolve`].
    pub fn set_advertisement_filter(&self, filter: Option<ToolAdvertisementFilter>) {
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.advertisement_filter = filter;
    }

    fn register_inner(
        &self,
        descriptor: ToolDescriptor,
        executor: Arc<dyn ToolExecutor>,
        hidden: bool,
        allow_overwrite: bool,
    ) -> Result<(), ToolRegistryError> {
        let name = descriptor.name.clone();
        let registered = RegisteredTool::new(descriptor, executor);
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !allow_overwrite && inner.tools.contains_key(&name) {
            return Err(ToolRegistryError::DuplicateToolName { name });
        }
        let existed = inner.tools.contains_key(&name);
        let descriptor_for_cache = registered.descriptor().clone();
        inner.tools.insert(name.clone(), registered);
        if hidden {
            let became_hidden = inner.hidden.insert(name);
            if existed && became_hidden {
                inner.rebuild_sorted_descriptors();
            }
        } else {
            let was_hidden = inner.hidden.remove(&name);
            if existed && !was_hidden {
                inner.rebuild_sorted_descriptors();
            } else {
                let mut descriptors = Vec::with_capacity(inner.sorted_descriptors.len() + 1);
                descriptors.extend(inner.sorted_descriptors.iter().cloned());
                let insert_at = descriptors
                    .binary_search_by(|existing| existing.name.cmp(&descriptor_for_cache.name))
                    .unwrap_or_else(|index| index);
                descriptors.insert(insert_at, descriptor_for_cache);
                inner.sorted_descriptors = Arc::from(descriptors);
            }
        }
        Ok(())
    }

    pub fn resolve(&self, name: &str) -> Option<RegisteredTool> {
        let resolver = {
            let inner = self
                .inner
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(found) = inner.tools.get(name) {
                return Some(found.clone());
            }
            inner.dynamic_resolver.clone()
        };
        resolver.and_then(|resolver| resolver.resolve(name))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .tools
            .contains_key(name)
    }

    pub fn descriptors(&self) -> Vec<ToolDescriptor> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match &inner.advertisement_filter {
            Some(filter) => inner
                .sorted_descriptors
                .iter()
                .filter(|descriptor| filter(descriptor))
                .cloned()
                .collect(),
            None => inner.sorted_descriptors.to_vec(),
        }
    }

    /// Returns advertised tool descriptors capped to `max_descriptors` in deterministic name order.
    pub fn descriptors_with_budget(&self, max_descriptors: usize) -> Vec<ToolDescriptor> {
        let mut descriptors = self.descriptors();
        descriptors.truncate(max_descriptors);
        descriptors
    }

    pub fn descriptors_shared(&self) -> Arc<[ToolDescriptor]> {
        let inner = self
            .inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match &inner.advertisement_filter {
            Some(filter) => Arc::from(
                inner
                    .sorted_descriptors
                    .iter()
                    .filter(|descriptor| filter(descriptor))
                    .cloned()
                    .collect::<Vec<_>>(),
            ),
            None => Arc::clone(&inner.sorted_descriptors),
        }
    }

    /// Returns sorted names of all advertised (non-hidden) statically registered tools.
    pub fn advertised_tool_names(&self) -> Vec<String> {
        self.descriptors()
            .into_iter()
            .map(|descriptor| descriptor.name)
            .collect()
    }

    /// Builds a filtered view sharing precompiled validators and executors.
    /// Explicit allowlists never inherit a dynamic fallback resolver.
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
                hidden: HashSet::new(),
                sorted_descriptors: Arc::from(descriptors),
                dynamic_resolver: None,
                advertisement_filter: None,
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

    #[test]
    fn hidden_upsert_unregister_and_advertisement_budget_work_consistently() {
        let registry = ToolRegistry::new();
        registry
            .register(
                descriptor("zeta", ToolEffect::PureRead),
                Arc::new(NoopExecutor),
            )
            .unwrap();
        registry
            .register(
                descriptor("alpha", ToolEffect::PureRead),
                Arc::new(NoopExecutor),
            )
            .unwrap();
        registry
            .register_hidden(
                descriptor("hidden_mcp_tool", ToolEffect::Network),
                Arc::new(NoopExecutor),
            )
            .unwrap();

        assert_eq!(registry.advertised_tool_names(), vec!["alpha", "zeta"]);
        assert_eq!(registry.descriptors_with_budget(1).len(), 1);
        assert_eq!(registry.descriptors_with_budget(1)[0].name, "alpha");
        // Hidden tool is still resolvable directly.
        assert!(registry.resolve("hidden_mcp_tool").is_some());

        // Upsert promotes hidden tool to advertised and updates description.
        let mut updated = descriptor("hidden_mcp_tool", ToolEffect::Network);
        updated.description = "Promoted".to_string();
        registry.upsert(updated, Arc::new(NoopExecutor));
        assert_eq!(
            registry.advertised_tool_names(),
            vec!["alpha", "hidden_mcp_tool", "zeta"]
        );
        assert_eq!(
            registry
                .resolve("hidden_mcp_tool")
                .unwrap()
                .descriptor()
                .description,
            "Promoted"
        );

        // Upsert hidden removes it from advertised list without losing execution.
        registry.upsert_hidden(
            descriptor("zeta", ToolEffect::PureRead),
            Arc::new(NoopExecutor),
        );
        assert_eq!(
            registry.advertised_tool_names(),
            vec!["alpha", "hidden_mcp_tool"]
        );
        assert!(registry.resolve("zeta").is_some());

        // Advertisement filter constrains descriptors() without breaking resolve().
        registry.set_advertisement_filter(Some(Arc::new(|d| d.name.starts_with('a'))));
        assert_eq!(registry.advertised_tool_names(), vec!["alpha"]);
        assert_eq!(registry.descriptors_shared().len(), 1);
        assert!(registry.resolve("hidden_mcp_tool").is_some());

        // Unregister removes the tool completely.
        assert!(registry.unregister("alpha"));
        assert!(!registry.unregister("alpha"));
        assert!(registry.resolve("alpha").is_none());
    }

    #[test]
    fn dynamic_resolver_resolves_late_tools_but_subset_remains_fail_closed() {
        struct LateResolver;
        impl DynamicToolResolver for LateResolver {
            fn resolve(&self, name: &str) -> Option<RegisteredTool> {
                if name == "mcp__late__check" {
                    Some(RegisteredTool::new(
                        descriptor(name, ToolEffect::Network),
                        Arc::new(NoopExecutor),
                    ))
                } else {
                    None
                }
            }
        }

        let registry = ToolRegistry::new();
        registry
            .register(
                descriptor("read_file", ToolEffect::PureRead),
                Arc::new(NoopExecutor),
            )
            .unwrap();
        registry.set_dynamic_resolver(Some(Arc::new(LateResolver)));

        assert!(registry.resolve("mcp__late__check").is_some());
        assert!(registry.resolve("mcp__other__missing").is_none());
        // Not statically advertised unless registered.
        assert_eq!(registry.advertised_tool_names(), vec!["read_file"]);

        // Explicit subset allowlist must NOT inherit the dynamic resolver.
        let subset = registry.subset(&["read_file".to_string()]).unwrap();
        assert!(subset.resolve("read_file").is_some());
        assert!(subset.resolve("mcp__late__check").is_none());
    }
}
