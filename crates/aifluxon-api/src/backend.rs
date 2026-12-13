use crate::{
    AifluxonBuilder, OperationDecision, OperationId, ProviderRegistry, RunEventSink, RunHandle,
    RunId, RunRequest, RunSnapshot, SessionSummary, ToolPolicy, ToolRegistry, Workspace,
};
use aifluxon_core::{
    AgentFilesystemScope, ExecutionAuthority, ModelEventSink, ModelTurnRequest, PermissionMode,
    ProviderSessionKey, RunEvent, RunState, SessionId,
};
use aifluxon_runtime::{
    now_millis, ProviderStateRecord, ProviderStateStore, RunCheckpoint, RunCheckpointStore,
    SessionRecord, SessionStore,
};
use aifluxon_runtime::{AgentCoordinator, RunTable, RunTableError};
use std::collections::HashSet;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AifluxonErrorKind {
    InvalidConfiguration,
    InvalidRequest,
    Provider,
    RateLimited,
    Transient,
    Tool,
    PolicyDenied,
    OperationPending,
    OperationRejected,
    Cancelled,
    BudgetExceeded,
    StateConflict,
    RuntimeUnavailable,
    Failed,
    Internal,
}

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("{message}")]
pub struct AifluxonError {
    kind: AifluxonErrorKind,
    message: String,
    provider_error: Option<aifluxon_core::ProviderError>,
}

impl AifluxonError {
    pub fn new(kind: AifluxonErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            provider_error: None,
        }
    }

    pub fn provider_error(&self) -> Option<&aifluxon_core::ProviderError> {
        self.provider_error.as_ref()
    }

    pub fn kind(&self) -> AifluxonErrorKind {
        self.kind
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl From<aifluxon_core::ProviderError> for AifluxonError {
    fn from(error: aifluxon_core::ProviderError) -> Self {
        use aifluxon_core::ProviderErrorCode;
        let kind = match error.code {
            ProviderErrorCode::Cancelled => AifluxonErrorKind::Cancelled,
            ProviderErrorCode::RateLimited => AifluxonErrorKind::RateLimited,
            ProviderErrorCode::BudgetExceeded => AifluxonErrorKind::BudgetExceeded,
            code if code.is_retryable() => AifluxonErrorKind::Transient,
            _ => AifluxonErrorKind::Provider,
        };
        Self {
            kind,
            message: error.message.clone(),
            provider_error: Some(error),
        }
    }
}

pub(crate) struct BackendConfiguration {
    pub provider_registry: Arc<ProviderRegistry>,
    pub tool_registry: Arc<ToolRegistry>,
    pub tool_policy: Arc<dyn ToolPolicy>,
    pub event_sink: Arc<dyn RunEventSink>,
    pub workspace: Arc<dyn Workspace>,
    pub run_table: RunTable,
    pub session_store: Arc<dyn SessionStore>,
    pub provider_state_store: Arc<dyn ProviderStateStore>,
    pub checkpoint_store: Arc<dyn RunCheckpointStore>,
    pub recovery_policy: aifluxon_runtime::RuntimeRecoveryPolicy,
}

#[derive(Clone)]
pub struct Aifluxon {
    configuration: Arc<BackendConfiguration>,
}

impl Aifluxon {
    pub fn builder() -> AifluxonBuilder {
        AifluxonBuilder::new()
    }

    pub(crate) fn from_configuration(configuration: BackendConfiguration) -> Self {
        Self {
            configuration: Arc::new(configuration),
        }
    }

    pub async fn start(&self, request: RunRequest) -> Result<RunHandle, AifluxonError> {
        self.launch(None, request).await
    }

    /// Attaches a canonical run that the Host already registered on a shared `RunTable`.
    pub async fn start_on(
        &self,
        run_id: RunId,
        request: RunRequest,
    ) -> Result<RunHandle, AifluxonError> {
        self.launch(Some(run_id), request).await
    }

    async fn launch(
        &self,
        existing_run: Option<RunId>,
        request: RunRequest,
    ) -> Result<RunHandle, AifluxonError> {
        self.validate_request(&request)?;
        let provider = self
            .configuration
            .provider_registry
            .resolve_required(&request.model.provider)
            .map_err(|error| AifluxonError::new(AifluxonErrorKind::Provider, error.to_string()))?;
        // Use the same allowlist for advertisement and execution, sharing precompiled
        // validators via `ToolRegistry::subset` and deduplicating tool names.
        let (registry, tools) =
            match request.allowed_tools.as_ref() {
                Some(allowed) => {
                    let selected =
                        Arc::new(self.configuration.tool_registry.subset(allowed).map_err(
                            |message| AifluxonError::new(AifluxonErrorKind::Tool, message),
                        )?);
                    let tools = selected.descriptors();
                    (selected, tools)
                }
                None => {
                    let registry = self.configuration.tool_registry.clone();
                    let tools = registry.descriptors();
                    (registry, tools)
                }
            };
        let session_id = request.session_id;
        let mut session_record = match session_id {
            Some(session_id) => self
                .configuration
                .session_store
                .load(&session_id)
                .await
                .map_err(map_store_error)?
                .unwrap_or_else(|| SessionRecord::new(session_id)),
            None => SessionRecord::new(SessionId::new()),
        };
        let opaque_state = match session_id {
            Some(session_id) => self
                .configuration
                .provider_state_store
                .load(&session_id, &request.model.provider)
                .await
                .map_err(map_store_error)?
                .map(|record| record.state),
            None => None,
        };
        let mut capabilities = HashSet::new();
        for descriptor in &tools {
            for capability in &descriptor.required_capabilities {
                if self.configuration.workspace.supports(capability) {
                    capabilities.insert(capability.clone());
                }
            }
        }
        let mut authority = request.authority.unwrap_or(ExecutionAuthority {
            permission_mode: PermissionMode::Default,
            filesystem_scope: AgentFilesystemScope::Isolated,
            capabilities: HashSet::new(),
        });
        authority.capabilities.extend(capabilities);
        let session_key = request.session_key.unwrap_or_else(|| {
            ProviderSessionKey::from_session_id(&session_id.unwrap_or(session_record.id))
        });
        let canonical_messages = crate::prompt::merge_session_and_request_messages(
            if session_id.is_some() {
                session_record.messages.clone()
            } else {
                Vec::new()
            },
            request.messages,
        );
        let context = match existing_run {
            Some(run_id) => {
                let state = self
                    .configuration
                    .run_table
                    .state(&run_id)
                    .map_err(map_runtime_error)?;
                if matches!(
                    state,
                    RunState::Completed | RunState::Failed | RunState::Cancelled
                ) {
                    return Err(AifluxonError::new(
                        AifluxonErrorKind::StateConflict,
                        "Cannot attach to a run that is already terminal.",
                    ));
                }
                self.configuration
                    .run_table
                    .context(&run_id)
                    .map_err(map_runtime_error)?
            }
            None => self
                .configuration
                .run_table
                .start(session_id, None, request.limits)
                .map_err(map_runtime_error)?,
        };
        let checkpoint_store = self.configuration.checkpoint_store.clone();
        if let Err(error) = checkpoint_store
            .save(RunCheckpoint {
                run_id: context.run_id,
                session_id,
                state: RunState::Running,
                messages: canonical_messages.clone(),
                provider_state: opaque_state.clone(),
                updated_at: now_millis(),
            })
            .await
        {
            if existing_run.is_none() {
                let _ = self
                    .configuration
                    .run_table
                    .finish_failed(&context.run_id, error.to_string());
                let _ = self.configuration.run_table.release_run(&context.run_id);
            }
            return Err(map_store_error(error));
        }

        let (event_sender, event_receiver) = tokio::sync::mpsc::channel(512);
        spawn_event_forwarder(
            self.configuration.run_table.clone(),
            context.run_id,
            event_sender,
            self.configuration.event_sink.clone(),
        );

        let failure_messages = canonical_messages.clone();
        let failure_provider_state = opaque_state.clone();
        let model_request = ModelTurnRequest {
            model: request.model.model,
            messages: canonical_messages,
            tools,
            session_key,
            run_id: context.run_id,
            opaque_state,
            features: request.features,
        };
        let table = self.configuration.run_table.clone();
        let policy = self.configuration.tool_policy.clone();
        let session_store = self.configuration.session_store.clone();
        let provider_state_store = self.configuration.provider_state_store.clone();
        let provider_id = request.model.provider;
        let recovery_policy = if request.allowed_tools.is_some() {
            // Explicit tool allowlists always fail closed on disallowed tool calls.
            aifluxon_runtime::RuntimeRecoveryPolicy {
                unregistered_tool_policy: aifluxon_runtime::UnregisteredToolPolicy::Fail,
                ..self.configuration.recovery_policy
            }
        } else {
            self.configuration.recovery_policy
        };
        tokio::spawn(async move {
            let coordinator = AgentCoordinator::for_run(table.clone(), context.run_id)
                .with_recovery_policy(recovery_policy);
            let sink: Arc<dyn ModelEventSink> = Arc::new(RuntimeModelSink {
                table: table.clone(),
                run_id: context.run_id,
            });
            match coordinator
                .run_registered_model_tool_loop(
                    provider,
                    registry,
                    policy,
                    authority,
                    model_request,
                    sink,
                )
                .await
            {
                Ok(result) => {
                    let persistence = async {
                        if let Some(session_id) = session_id {
                            session_record.messages = result.messages.clone();
                            session_store.save(session_record).await?;
                            if !result.turn.opaque.is_null() {
                                provider_state_store
                                    .save(ProviderStateRecord {
                                        session_id,
                                        provider_id,
                                        state: result.turn.opaque.clone(),
                                    })
                                    .await?;
                            }
                        }
                        checkpoint_store
                            .save(RunCheckpoint {
                                run_id: context.run_id,
                                session_id,
                                state: RunState::Completed,
                                messages: result.messages.clone(),
                                provider_state: (!result.turn.opaque.is_null())
                                    .then_some(result.turn.opaque),
                                updated_at: now_millis(),
                            })
                            .await?;
                        Ok::<(), aifluxon_runtime::StoreError>(())
                    }
                    .await;
                    match persistence {
                        Ok(()) => {
                            let _ = table.finish_completed(&context.run_id, result.messages);
                        }
                        Err(error) => {
                            let _ = table.finish_failed(&context.run_id, error.to_string());
                        }
                    }
                }
                Err(error) => {
                    if error.code == aifluxon_core::ProviderErrorCode::Cancelled {
                        let _ = table.cancel(&context.run_id);
                    }
                    let state = table.state(&context.run_id).unwrap_or(RunState::Failed);
                    let checkpoint_state = if state == RunState::Cancelled {
                        RunState::Cancelled
                    } else {
                        RunState::Failed
                    };
                    let checkpoint_result = checkpoint_store
                        .save(RunCheckpoint {
                            run_id: context.run_id,
                            session_id,
                            state: checkpoint_state,
                            messages: failure_messages,
                            provider_state: failure_provider_state,
                            updated_at: now_millis(),
                        })
                        .await;
                    if state != RunState::Cancelled {
                        let mut error = error;
                        error.message = match checkpoint_result {
                            Ok(()) => error.to_string(),
                            Err(store_error) => format!(
                                "{error}; additionally failed to persist the run checkpoint: {store_error}"
                            ),
                        };
                        if matches!(
                            table.finish_provider_error(&context.run_id, error.clone()),
                            Err(RunTableError::PendingOperations)
                        ) {
                            let _ = table.operations().cancel_run(&context.run_id);
                            let _ = table.finish_provider_error(&context.run_id, error);
                        }
                    }
                }
            }
        });
        Ok(RunHandle::new(
            context,
            crate::RunEventStream::from_receiver(event_receiver),
        ))
    }

    /// Reclaims heavy runtime history after event consumers drain. Recent snapshots remain
    /// available until the RunTable terminal capacity evicts them.
    pub fn release_run(&self, run_id: RunId) -> Result<(), AifluxonError> {
        self.configuration
            .run_table
            .release_run(&run_id)
            .map_err(map_runtime_error)
    }

    pub async fn cancel(&self, run_id: RunId) -> Result<(), AifluxonError> {
        self.configuration
            .run_table
            .cancel(&run_id)
            .map(|_| ())
            .map_err(map_runtime_error)
    }

    pub async fn snapshot(&self, run_id: RunId) -> Result<RunSnapshot, AifluxonError> {
        let snapshot = self
            .configuration
            .run_table
            .snapshot(&run_id)
            .map_err(map_runtime_error)?;
        Ok(RunSnapshot {
            context: snapshot.context,
            state: snapshot.state,
            last_event_sequence: snapshot.last_event_sequence,
            pending_operations: snapshot.pending_operations,
        })
    }

    pub async fn resolve_operation(
        &self,
        run_id: RunId,
        operation_id: OperationId,
        decision: OperationDecision,
    ) -> Result<(), AifluxonError> {
        self.configuration
            .run_table
            .operations()
            .resolve(&run_id, &operation_id, decision)
            .map_err(|error| AifluxonError::new(AifluxonErrorKind::StateConflict, error.message()))
    }

    pub async fn commit_prepared_operation(
        &self,
        run_id: RunId,
        operation_id: OperationId,
    ) -> Result<(), AifluxonError> {
        self.configuration
            .run_table
            .operations()
            .begin_commit(&run_id, &operation_id)
            .map_err(|error| AifluxonError::new(AifluxonErrorKind::StateConflict, error.message()))
    }

    pub async fn create_session(&self) -> Result<SessionId, AifluxonError> {
        let saved = self
            .configuration
            .session_store
            .save(SessionRecord::new(SessionId::new()))
            .await
            .map_err(map_store_error)?;
        Ok(saved.id)
    }

    pub async fn open_session(
        &self,
        session_id: SessionId,
    ) -> Result<aifluxon_runtime::SessionRecord, AifluxonError> {
        self.configuration
            .session_store
            .load(&session_id)
            .await
            .map_err(map_store_error)?
            .ok_or_else(|| {
                AifluxonError::new(
                    AifluxonErrorKind::InvalidRequest,
                    format!("Session `{}` does not exist.", session_id.hyphenated()),
                )
            })
    }

    pub async fn open_or_create_session(
        &self,
        session_id: SessionId,
    ) -> Result<aifluxon_runtime::SessionRecord, AifluxonError> {
        match self
            .configuration
            .session_store
            .load(&session_id)
            .await
            .map_err(map_store_error)?
        {
            Some(record) => Ok(record),
            None => match self
                .configuration
                .session_store
                .save(SessionRecord::new(session_id))
                .await
            {
                Ok(record) => Ok(record),
                Err(aifluxon_runtime::StoreError::Conflict) => self
                    .configuration
                    .session_store
                    .load(&session_id)
                    .await
                    .map_err(map_store_error)?
                    .ok_or_else(|| map_store_error(aifluxon_runtime::StoreError::Conflict)),
                Err(error) => Err(map_store_error(error)),
            },
        }
    }

    pub async fn list_sessions(&self) -> Result<Vec<SessionSummary>, AifluxonError> {
        self.configuration
            .session_store
            .list()
            .await
            .map_err(map_store_error)
    }

    pub async fn delete_session(&self, session_id: SessionId) -> Result<(), AifluxonError> {
        self.configuration
            .session_store
            .delete(&session_id)
            .await
            .map_err(map_store_error)
    }

    fn validate_request(&self, request: &RunRequest) -> Result<(), AifluxonError> {
        if request.model.provider.as_str().trim().is_empty()
            || request.model.model.trim().is_empty()
        {
            return Err(AifluxonError::new(
                AifluxonErrorKind::InvalidRequest,
                "Run requests require a provider identifier and model name.",
            ));
        }
        if !self
            .configuration
            .provider_registry
            .contains(&request.model.provider)
        {
            return Err(AifluxonError::new(
                AifluxonErrorKind::Provider,
                format!(
                    "Provider `{}` is not registered.",
                    request.model.provider.as_str()
                ),
            ));
        }
        if let Some(allowed_tools) = &request.allowed_tools {
            if let Some(unknown) = allowed_tools
                .iter()
                .find(|name| !self.configuration.tool_registry.contains(name))
            {
                return Err(AifluxonError::new(
                    AifluxonErrorKind::Tool,
                    format!("Tool `{unknown}` is not registered."),
                ));
            }
        }
        Ok(())
    }
}

struct RuntimeModelSink {
    table: RunTable,
    run_id: RunId,
}

impl ModelEventSink for RuntimeModelSink {
    fn on_text_delta(&self, delta: &str) {
        let _ = self.table.emit(
            &self.run_id,
            RunEvent::ModelDelta {
                delta: delta.to_string(),
            },
        );
    }

    fn on_reasoning_delta(&self, delta: &str) {
        let _ = self.table.emit(
            &self.run_id,
            RunEvent::ReasoningDelta {
                delta: delta.to_string(),
            },
        );
    }

    fn on_tool_call_delta(&self, delta: aifluxon_core::ToolCallDelta<'_>) {
        let _ = self.table.emit(
            &self.run_id,
            RunEvent::ToolCallDelta {
                slot: delta.slot,
                call_id: delta.call_id.map(str::to_string),
                name_delta: delta.name_delta.map(str::to_string),
                arguments_delta: delta.arguments_delta.map(str::to_string),
            },
        );
    }

    fn on_boundary(&self, boundary: aifluxon_core::StreamContentBoundary) {
        let _ = self
            .table
            .emit(&self.run_id, RunEvent::ContentBoundary { boundary });
    }

    fn on_usage(&self, usage: &serde_json::Value) {
        let _ = self.table.emit(
            &self.run_id,
            RunEvent::UsageUpdated {
                usage: usage.clone(),
            },
        );
    }
}

fn spawn_event_forwarder(
    table: RunTable,
    run_id: RunId,
    sender: tokio::sync::mpsc::Sender<aifluxon_core::RunEventEnvelope>,
    sink: Arc<dyn RunEventSink>,
) {
    // Register synchronously so even an immediately completed run is pinned before cleanup.
    let Ok(listener) = table.event_listener(&run_id) else {
        return;
    };
    let emit_to_sink = !sink.is_noop();
    tokio::spawn(async move {
        let mut sequence = 0;
        let mut batch = Vec::new();
        loop {
            // Create the waiter before reading history so notify_waiters cannot be missed.
            let notified = listener.notified();
            if table
                .events_since_into(&run_id, sequence, &mut batch)
                .is_err()
            {
                return;
            }
            if batch.is_empty() {
                tokio::select! {
                    _ = notified => {}
                    _ = sender.closed() => return,
                }
                continue;
            }
            for event in batch.drain(..) {
                sequence = event.sequence;
                if emit_to_sink {
                    sink.emit(event.clone());
                }
                let terminal = event.event.terminal_state().is_some();
                if sender.send(event).await.is_err() || terminal {
                    return;
                }
            }
        }
    });
}

fn map_runtime_error(error: RunTableError) -> AifluxonError {
    let kind = match error {
        RunTableError::UnknownRun => AifluxonErrorKind::InvalidRequest,
        RunTableError::RunTerminal => AifluxonErrorKind::StateConflict,
        _ => AifluxonErrorKind::Internal,
    };
    AifluxonError::new(kind, error.message())
}

fn map_store_error(error: aifluxon_runtime::StoreError) -> AifluxonError {
    let kind = match error {
        aifluxon_runtime::StoreError::Conflict => AifluxonErrorKind::StateConflict,
        aifluxon_runtime::StoreError::InvalidId => AifluxonErrorKind::InvalidRequest,
        _ => AifluxonErrorKind::Internal,
    };
    AifluxonError::new(kind, error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NoopRunEventSink;
    use aifluxon_core::{
        ContentPart, Message, MessageRole, ModelProvider, ModelRef, ModelTurn, ModelTurnRequest,
        ProviderCapabilities, ProviderError, ProviderId, ProviderTerminal, RunLimits,
    };
    use aifluxon_providers::OpenAiCompatibleProvider;
    use aifluxon_runtime::{InMemoryProviderStateStore, JsonFileSessionStore};
    use std::sync::Mutex;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TestPolicy;
    impl ToolPolicy for TestPolicy {
        fn evaluate(
            &self,
            _input: &aifluxon_runtime::ToolPolicyInput<'_>,
        ) -> aifluxon_runtime::ToolDecision {
            aifluxon_runtime::ToolDecision::Allow
        }
    }

    fn request(allowed_tools: Option<Vec<String>>) -> RunRequest {
        RunRequest {
            session_id: None,
            messages: vec![Message {
                role: MessageRole::User,
                content: vec![ContentPart::Text("hello".to_string())],
                tool_calls: Vec::new(),
                tool_call_id: None,
                provider_state: None,
            }],
            model: ModelRef {
                provider: ProviderId::new("controlled_provider"),
                model: "controlled-model".to_string(),
            },
            session_key: None,
            allowed_tools,
            limits: RunLimits {
                max_model_rounds: 4,
                max_tool_invocations: 4,
            },
            features: Default::default(),
            authority: None,
        }
    }

    fn facade(registry: ProviderRegistry) -> Aifluxon {
        Aifluxon::builder()
            .provider_registry(registry)
            .tool_registry(ToolRegistry::new())
            .tool_policy(Arc::new(TestPolicy))
            .event_sink(Arc::new(NoopRunEventSink))
            .build()
            .unwrap()
    }

    #[derive(Clone)]
    struct RecordingProvider {
        id: ProviderId,
        requests: Arc<Mutex<Vec<ModelTurnRequest>>>,
    }

    #[async_trait::async_trait]
    impl ModelProvider for RecordingProvider {
        fn id(&self) -> &ProviderId {
            &self.id
        }

        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::openai_compatible()
        }

        async fn next_turn(
            &self,
            request: ModelTurnRequest,
            _sink: Arc<dyn ModelEventSink>,
        ) -> Result<ModelTurn, ProviderError> {
            let next_cursor = request
                .opaque_state
                .as_ref()
                .and_then(|state| state.get("cursor"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0)
                + 1;
            self.requests
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(request);
            Ok(ModelTurn {
                text: format!("response-{next_cursor}"),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                usage: None,
                terminal: ProviderTerminal::Stop,
                opaque: serde_json::json!({ "cursor": next_cursor }),
            })
        }
    }

    fn temp_root(label: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "aifluxon-api-{label}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    async fn wait_for_terminal(handle: &mut RunHandle) {
        while let Some(event) = handle.events().next().await {
            if matches!(
                event.event,
                RunEvent::Completed { .. } | RunEvent::Failed { .. } | RunEvent::Cancelled
            ) {
                return;
            }
        }
        panic!("run event stream closed before a terminal event");
    }

    #[tokio::test]
    async fn start_rejects_unregistered_provider_before_runtime_handoff() {
        let error = facade(ProviderRegistry::new())
            .start(request(None))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), AifluxonErrorKind::Provider);
    }

    #[tokio::test]
    async fn start_attaches_the_single_runtime_owner_and_streams_terminal_failure() {
        let registry = ProviderRegistry::new();
        registry
            .register(
                ProviderId::new("controlled_provider"),
                OpenAiCompatibleProvider::new("controlled_provider"),
            )
            .unwrap();
        let mut handle = facade(registry).start(request(None)).await.unwrap();
        let started = handle.events().next().await.unwrap();
        assert!(matches!(started.event, RunEvent::RunStarted { .. }));
        let terminal = handle.events().next().await.unwrap();
        assert!(matches!(terminal.event, RunEvent::Failed { .. }));
    }

    #[tokio::test]
    async fn session_messages_restore_across_facades_and_provider_state_follows_session() {
        let root = temp_root("persistent-session");
        let session_id = SessionId::new();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let provider_state_store = Arc::new(InMemoryProviderStateStore::default());

        for turn in 0..2 {
            let registry = ProviderRegistry::new();
            registry
                .register(
                    ProviderId::new("controlled_provider"),
                    RecordingProvider {
                        id: ProviderId::new("controlled_provider"),
                        requests: requests.clone(),
                    },
                )
                .unwrap();
            let session_store = Arc::new(JsonFileSessionStore::new(&root).unwrap());
            let backend = Aifluxon::builder()
                .provider_registry(registry)
                .tool_registry(ToolRegistry::new())
                .tool_policy(Arc::new(TestPolicy))
                .event_sink(Arc::new(NoopRunEventSink))
                .session_store(session_store)
                .provider_state_store(provider_state_store.clone())
                .build()
                .unwrap();
            let mut run_request = request(None);
            run_request.session_id = Some(session_id);
            run_request.messages[0].content = vec![ContentPart::Text(format!("turn-{turn}"))];
            let mut handle = backend.start(run_request).await.unwrap();
            wait_for_terminal(&mut handle).await;
        }

        let recorded = requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].messages.len(), 1);
        assert_eq!(recorded[1].messages.len(), 3);
        assert_eq!(
            recorded[1].opaque_state,
            Some(serde_json::json!({ "cursor": 1 }))
        );
        assert_ne!(recorded[0].run_id, recorded[1].run_id);
        assert_eq!(
            recorded[0].session_key.as_str(),
            recorded[1].session_key.as_str()
        );

        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn result_returns_canonical_completed_output_without_summing_deltas() {
        let registry = ProviderRegistry::new();
        registry
            .register(
                ProviderId::new("controlled"),
                crate::ControlledProvider::from_text_responses("controlled", ["canonical-answer"]),
            )
            .unwrap();
        let backend = facade(registry);
        let mut handle = backend
            .start(crate::user_prompt_request(
                ProviderId::new("controlled"),
                "controlled-model",
                "hello",
                None,
                RunLimits::default(),
            ))
            .await
            .unwrap();
        let result = handle.result().await.unwrap();
        assert_eq!(result.state, RunState::Completed);
        assert_eq!(result.text, "canonical-answer");
        assert_eq!(result.run_id, handle.id());
    }

    #[tokio::test]
    async fn session_crud_creates_distinct_runs_under_one_session() {
        let registry = ProviderRegistry::new();
        registry
            .register(
                ProviderId::new("controlled"),
                crate::ControlledProvider::from_text_responses("controlled", ["one", "two"]),
            )
            .unwrap();
        let backend = facade(registry);
        let session_id = backend.create_session().await.unwrap();
        let opened = backend.open_session(session_id).await.unwrap();
        assert_eq!(opened.id, session_id);
        let listed = backend.list_sessions().await.unwrap();
        assert_eq!(listed.len(), 1);

        let mut first = backend
            .start(crate::user_prompt_request(
                ProviderId::new("controlled"),
                "controlled-model",
                "first",
                Some(session_id),
                RunLimits::default(),
            ))
            .await
            .unwrap();
        first.result().await.unwrap();
        let mut second = backend
            .start(crate::user_prompt_request(
                ProviderId::new("controlled"),
                "controlled-model",
                "second",
                Some(session_id),
                RunLimits::default(),
            ))
            .await
            .unwrap();
        second.result().await.unwrap();
        assert_ne!(first.id(), second.id());
        assert_eq!(first.context().session_id, Some(session_id));
        assert_eq!(second.context().session_id, Some(session_id));
        backend.delete_session(session_id).await.unwrap();
        assert!(backend.list_sessions().await.unwrap().is_empty());
    }
}
