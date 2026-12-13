#![allow(dead_code)]

use crate::budget::AgentBudgetExceeded;
use crate::continuation::{apply_continuation, ContinuationCounts};
use crate::{
    can_run_tool_calls_in_parallel, ParallelToolCall, RegisteredTool, RunTable, RunTableError,
    ToolDecision, ToolExecutionContext, ToolExecutionError, ToolPolicy, ToolPolicyInput,
    ToolRegistry, ToolResult,
};
use aifluxon_core::{
    ContentPart, ExecutionAuthority, Message, MessageRole, ModelEventSink, ModelProvider,
    ModelTurn, ModelTurnRequest, NoopModelEventSink, OperationDecision, OperationId, OperationMode,
    ProviderError, ProviderErrorCode, ProviderTerminal, RunEvent, RunState, StreamContentBoundary,
    ToolCall, ToolCallDelta, ToolInvocationId,
};
use futures_util::future::try_join_all;
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const DEFAULT_INVALID_TOOL_CALL_RECOVERY_NOTICE: &str = "Your previous tool call was rejected before execution because its JSON arguments were malformed or incomplete, so no tool ran. Retry with strictly valid JSON object arguments; if writing a large block of text, split it into smaller chunks and ensure quotes, backslashes, and newlines are properly JSON-escaped.";

/// Controls how [`AgentCoordinator`] handles a tool call whose name cannot be
/// resolved in [`ToolRegistry`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum UnregisteredToolPolicy {
    /// Fail the run immediately with a provider error (strict default).
    #[default]
    Fail,
    /// Return a structured `{ "ok": false, "error": ... }` tool result back to the
    /// model so it can self-correct, failing only after `max_consecutive_rounds`
    /// consecutive rounds where every requested tool was unregistered.
    FeedbackToModel { max_consecutive_rounds: u32 },
}

/// Bounded recovery knobs applied by [`AgentCoordinator`] during registered tool loops.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RuntimeRecoveryPolicy {
    pub unregistered_tool_policy: UnregisteredToolPolicy,
    /// Maximum model-assisted retries per round when the provider returns
    /// `ProviderErrorCode::InvalidToolCall` before any visible output is emitted.
    pub max_invalid_tool_call_retries: u32,
}

impl RuntimeRecoveryPolicy {
    /// Strict compatibility default: fail immediately on unregistered tools and
    /// do not inject coordinator-level invalid-tool-call recovery prompts.
    pub const fn strict() -> Self {
        Self {
            unregistered_tool_policy: UnregisteredToolPolicy::Fail,
            max_invalid_tool_call_retries: 0,
        }
    }

    /// Recommended resilient agent preset for dynamic tool / MCP hosts:
    /// converts unregistered tools into actionable tool-result feedback (up to 3
    /// consecutive rounds) and performs 1 bounded retry on malformed tool-call JSON.
    pub const fn resilient() -> Self {
        Self {
            unregistered_tool_policy: UnregisteredToolPolicy::FeedbackToModel {
                max_consecutive_rounds: 3,
            },
            max_invalid_tool_call_retries: 1,
        }
    }
}

#[derive(Clone)]
pub struct AgentCoordinator {
    run_table: RunTable,
    run_id: aifluxon_core::RunId,
    recovery_policy: RuntimeRecoveryPolicy,
}

#[derive(Clone, Debug)]
pub struct RunExecutionResult {
    pub turn: ModelTurn,
    pub messages: Vec<Message>,
}

impl Default for AgentCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl AgentCoordinator {
    pub fn new() -> Self {
        let run_table = RunTable::new();
        let context = run_table
            .start(
                None,
                None,
                aifluxon_core::RunLimits {
                    max_model_rounds: 64,
                    max_tool_invocations: 64,
                },
            )
            .expect("fresh local run must register");
        Self::for_run(run_table, context.run_id)
    }

    pub fn for_run(run_table: RunTable, run_id: aifluxon_core::RunId) -> Self {
        Self {
            run_table,
            run_id,
            recovery_policy: RuntimeRecoveryPolicy::default(),
        }
    }

    pub fn with_recovery_policy(mut self, policy: RuntimeRecoveryPolicy) -> Self {
        self.recovery_policy = policy;
        self
    }

    pub fn consume_model_round(&self) -> Result<(), AgentBudgetExceeded> {
        self.run_table.consume_model_round(&self.run_id)
    }

    fn handle_model_terminal(&self, turn: &ModelTurn) -> Result<(), ProviderError> {
        if turn.terminal == ProviderTerminal::Cancelled {
            match self.run_table.cancel(&self.run_id) {
                Ok(_) => {}
                Err(RunTableError::RunTerminal)
                    if self.run_table.state(&self.run_id).ok() == Some(RunState::Cancelled) => {}
                Err(error) => return Err(ProviderError::message(error.message())),
            }
        }
        let result = validate_terminal(turn);
        if tracing::enabled!(tracing::Level::INFO) {
            let run_id = self.run_id.hyphenated();
            tracing::info!(
                category = "agent",
                component = "agent.runtime",
                event_code = "MODEL_TURN_DECISION",
                run_id = run_id.as_str(),
                model_round = self.model_rounds(),
                tool_call_count = turn.tool_calls.len(),
                outcome = if result.is_ok() {
                    "validated"
                } else {
                    "rejected"
                },
                next_action = if result.is_err() {
                    "fail_or_cancel"
                } else {
                    match turn.terminal {
                        ProviderTerminal::Stop => "complete_response",
                        ProviderTerminal::ToolCalls => "execute_tools",
                        ProviderTerminal::Continue(_) => "continue_model",
                        _ => "fail_or_cancel",
                    }
                },
                "Runtime settled the provider terminal state"
            );
        }
        result
    }

    pub fn consume_tool_invocation(&self) -> Result<(), AgentBudgetExceeded> {
        self.run_table.consume_tool_invocation(&self.run_id)
    }

    pub fn execution_count(&self) -> usize {
        self.run_table
            .tool_execution_count(&self.run_id)
            .unwrap_or(0)
    }

    pub fn model_rounds(&self) -> u32 {
        self.run_table.model_rounds(&self.run_id).unwrap_or(0)
    }

    pub fn cached_tool_result(&self, invocation_id: &str) -> Option<Value> {
        self.run_table
            .cached_tool_result(
                &self.run_id,
                &ToolInvocationId::from_stable_key(invocation_id),
            )
            .ok()
            .flatten()
    }

    pub fn record_tool_result(&self, invocation_id: &str, value: Value) {
        let _ = self.run_table.record_tool_result(
            &self.run_id,
            ToolInvocationId::from_stable_key(invocation_id),
            value,
        );
    }

    pub fn execute_once_recorded(
        &self,
        invocation_id: &str,
        execute: impl FnOnce() -> Value,
    ) -> Value {
        self.run_table
            .execute_tool_once(
                &self.run_id,
                ToolInvocationId::from_stable_key(invocation_id),
                execute,
            )
            .unwrap_or_else(|error| {
                serde_json::json!({
                    "ok": false,
                    "error": error.message(),
                })
            })
    }

    pub async fn run_model_tool_loop<P: ModelProvider>(
        &self,
        provider: &P,
        mut request: ModelTurnRequest,
        execute: impl Fn(&ToolCall) -> Value + Send + Sync,
    ) -> Result<ModelTurn, ProviderError> {
        let sink: Arc<dyn ModelEventSink> = Arc::new(NoopModelEventSink);
        let cancellation = self
            .run_table
            .cancellation_token(&self.run_id)
            .map_err(|error| ProviderError::message(error.message()))?;
        let mut continuations = ContinuationCounts::for_limits(
            self.run_table
                .limits(&self.run_id)
                .map_err(|error| ProviderError::message(error.message()))?,
        );
        loop {
            if cancellation.is_cancelled() {
                return Err(ProviderError::cancelled());
            }
            self.consume_model_round().map_err(|error| {
                ProviderError::new(
                    aifluxon_core::ProviderErrorCode::BudgetExceeded,
                    format!("Agent loop budget exceeded: {:?}", error.kind),
                )
            })?;
            let turn = tokio::select! {
                _ = cancellation.cancelled() => return Err(ProviderError::cancelled()),
                result = provider.next_turn(request.clone(), sink.clone()) => result?,
            };
            self.handle_model_terminal(&turn)?;
            request.opaque_state = Some(turn.opaque.clone());
            if let Some(reason) = turn.terminal.continuation_reason() {
                if continuations.try_begin(reason) {
                    apply_continuation(&mut request, &turn, reason);
                    continue;
                }
                return Err(ProviderError::message(
                    "Model continuation limit reached before the task completed.",
                ));
            }
            if turn.terminal == ProviderTerminal::Stop {
                return Ok(turn);
            }
            continuations.reset_incomplete();
            request.messages.push(assistant_message(&turn));
            for call in &turn.tool_calls {
                if cancellation.is_cancelled() {
                    return Err(ProviderError::cancelled());
                }
                self.consume_tool_invocation().map_err(|error| {
                    ProviderError::new(
                        aifluxon_core::ProviderErrorCode::BudgetExceeded,
                        format!("Agent loop budget exceeded: {:?}", error.kind),
                    )
                })?;
                let invocation_id = call.id.hyphenated();
                let result = self.execute_once_recorded(&invocation_id, || execute(call));
                request
                    .messages
                    .push(tool_message(call, ToolResult::from_value(result)));
            }
        }
    }

    pub async fn run_registered_model_tool_loop(
        &self,
        provider: Arc<dyn ModelProvider>,
        tools: Arc<ToolRegistry>,
        policy: Arc<dyn ToolPolicy>,
        authority: ExecutionAuthority,
        mut request: ModelTurnRequest,
        sink: Arc<dyn ModelEventSink>,
    ) -> Result<RunExecutionResult, ProviderError> {
        let cancellation = self
            .run_table
            .cancellation_token(&self.run_id)
            .map_err(|error| ProviderError::message(error.message()))?;
        let mut continuations = ContinuationCounts::for_limits(
            self.run_table
                .limits(&self.run_id)
                .map_err(|error| ProviderError::message(error.message()))?,
        );
        let mut consecutive_unregistered_rounds: u32 = 0;
        loop {
            if cancellation.is_cancelled() {
                return Err(ProviderError::cancelled());
            }
            self.consume_model_round().map_err(|error| {
                ProviderError::new(
                    aifluxon_core::ProviderErrorCode::BudgetExceeded,
                    format!("Agent loop budget exceeded: {:?}", error.kind),
                )
            })?;
            let turn = self
                .next_model_turn_with_recovery(
                    provider.as_ref(),
                    &request,
                    !tools.advertised_tool_names().is_empty(),
                    sink.clone(),
                    &cancellation,
                )
                .await?;
            self.handle_model_terminal(&turn)?;
            request.opaque_state = Some(turn.opaque.clone());
            if let Some(reason) = turn.terminal.continuation_reason() {
                if continuations.try_begin(reason) {
                    apply_continuation(&mut request, &turn, reason);
                    continue;
                }
                return Err(ProviderError::message(
                    "Model continuation limit reached before the task completed.",
                ));
            }
            if turn.terminal == ProviderTerminal::Stop {
                return Ok(complete_without_tools(request.messages, turn));
            }

            continuations.reset_incomplete();
            request.messages.push(assistant_message(&turn));
            enum PlannedToolCall {
                Resolved(ToolCall, RegisteredTool),
                Unregistered(ToolCall),
            }
            let mut planned = Vec::with_capacity(turn.tool_calls.len());
            let mut resolved_count = 0usize;
            let mut first_unregistered_name: Option<String> = None;
            for call in turn.tool_calls {
                match tools.resolve(&call.name) {
                    Some(registered) => {
                        resolved_count += 1;
                        planned.push(PlannedToolCall::Resolved(call, registered));
                    }
                    None => match self.recovery_policy.unregistered_tool_policy {
                        UnregisteredToolPolicy::Fail => {
                            return Err(ProviderError::message(format!(
                                "Provider requested unregistered tool `{}`.",
                                call.name
                            )));
                        }
                        UnregisteredToolPolicy::FeedbackToModel { .. } => {
                            first_unregistered_name.get_or_insert_with(|| call.name.clone());
                            planned.push(PlannedToolCall::Unregistered(call));
                        }
                    },
                }
            }
            if resolved_count == 0 {
                if let UnregisteredToolPolicy::FeedbackToModel {
                    max_consecutive_rounds,
                } = self.recovery_policy.unregistered_tool_policy
                {
                    consecutive_unregistered_rounds =
                        consecutive_unregistered_rounds.saturating_add(1);
                    if consecutive_unregistered_rounds > max_consecutive_rounds {
                        let name = first_unregistered_name.as_deref().unwrap_or("unknown");
                        return Err(ProviderError::message(format!(
                            "Provider requested unregistered tool `{name}` repeatedly ({consecutive_unregistered_rounds} consecutive rounds)."
                        )));
                    }
                }
            } else {
                consecutive_unregistered_rounds = 0;
            }

            let all_resolved = resolved_count == planned.len();
            let parallel = all_resolved
                && planned.len() > 1
                && can_run_tool_calls_in_parallel(
                    &planned
                        .iter()
                        .filter_map(|item| match item {
                            PlannedToolCall::Resolved(_, registered) => Some(ParallelToolCall {
                                descriptor: registered.descriptor(),
                            }),
                            PlannedToolCall::Unregistered(_) => None,
                        })
                        .collect::<Vec<_>>(),
                );

            let results = if parallel {
                try_join_all(planned.into_iter().map(|item| {
                    let coordinator = self.clone();
                    let policy = policy.clone();
                    let authority = authority.clone();
                    let cancellation = cancellation.clone();
                    async move {
                        match item {
                            PlannedToolCall::Resolved(call, registered) => {
                                coordinator
                                    .execute_registered_tool_resolved(
                                        call,
                                        registered,
                                        policy,
                                        authority,
                                        cancellation,
                                    )
                                    .await
                            }
                            PlannedToolCall::Unregistered(_) => {
                                unreachable!("parallel dispatch requires all calls resolved")
                            }
                        }
                    }
                }))
                .await?
            } else {
                let mut results = Vec::with_capacity(planned.len());
                for item in planned {
                    match item {
                        PlannedToolCall::Resolved(call, registered) => {
                            results.push(
                                self.execute_registered_tool_resolved(
                                    call,
                                    registered,
                                    policy.clone(),
                                    authority.clone(),
                                    cancellation.clone(),
                                )
                                .await?,
                            );
                        }
                        PlannedToolCall::Unregistered(call) => {
                            results.push(self.finish_unregistered_tool(&call, &tools)?);
                        }
                    }
                }
                results
            };
            request.messages.extend(results);
        }
    }

    async fn next_model_turn_with_recovery(
        &self,
        provider: &dyn ModelProvider,
        base_request: &ModelTurnRequest,
        has_registered_tools: bool,
        sink: Arc<dyn ModelEventSink>,
        cancellation: &crate::RunCancellationToken,
    ) -> Result<ModelTurn, ProviderError> {
        let mut attempt_request = base_request.clone();
        let mut invalid_retries: u32 = 0;
        loop {
            let tracker = Arc::new(TurnVisibleTracker::new(sink.clone()));
            let result = tokio::select! {
                _ = cancellation.cancelled() => return Err(ProviderError::cancelled()),
                result = provider.next_turn(attempt_request, tracker.clone()) => result,
            };
            match result {
                Ok(turn) => return Ok(turn),
                Err(error) => {
                    let can_recover = error.code == ProviderErrorCode::InvalidToolCall
                        && invalid_retries < self.recovery_policy.max_invalid_tool_call_retries
                        && !tracker.saw_visible_output()
                        && !cancellation.is_cancelled()
                        && (!base_request.tools.is_empty() || has_registered_tools)
                        && !base_request.features.image_generation;
                    if !can_recover {
                        return Err(error);
                    }
                    invalid_retries = invalid_retries.saturating_add(1);
                    if tracing::enabled!(tracing::Level::WARN) {
                        let run_id = self.run_id.hyphenated();
                        tracing::warn!(
                            category = "agent",
                            component = "agent.runtime",
                            event_code = "RUNTIME_INVALID_TOOL_CALL_RECOVERY",
                            run_id = run_id.as_str(),
                            recovery_attempt = invalid_retries,
                            "Retrying model round with invalid tool-call recovery prompt"
                        );
                    }
                    attempt_request = base_request.clone();
                    attempt_request.messages.push(Message {
                        role: MessageRole::User,
                        content: vec![ContentPart::Text(
                            DEFAULT_INVALID_TOOL_CALL_RECOVERY_NOTICE.to_string(),
                        )],
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                        provider_state: None,
                    });
                }
            }
        }
    }

    async fn execute_registered_tool(
        &self,
        call: ToolCall,
        tools: Arc<ToolRegistry>,
        policy: Arc<dyn ToolPolicy>,
        authority: ExecutionAuthority,
        cancellation: crate::RunCancellationToken,
    ) -> Result<Message, ProviderError> {
        let registered = tools.resolve(&call.name).ok_or_else(|| {
            ProviderError::message(format!(
                "Provider requested unregistered tool `{}`.",
                call.name
            ))
        })?;
        self.execute_registered_tool_resolved(call, registered, policy, authority, cancellation)
            .await
    }

    async fn execute_registered_tool_resolved(
        &self,
        call: ToolCall,
        registered: RegisteredTool,
        policy: Arc<dyn ToolPolicy>,
        authority: ExecutionAuthority,
        cancellation: crate::RunCancellationToken,
    ) -> Result<Message, ProviderError> {
        self.consume_tool_invocation().map_err(|error| {
            ProviderError::new(
                aifluxon_core::ProviderErrorCode::BudgetExceeded,
                format!("Agent loop budget exceeded: {:?}", error.kind),
            )
        })?;
        let ledger = self
            .run_table
            .tool_ledger(&self.run_id)
            .map_err(|error| ProviderError::message(error.message()))?;
        let mut claim = match ledger
            .claim(call.id)
            .map_err(|error| ProviderError::message(error.message()))?
        {
            crate::ToolClaimOutcome::Cached(result) => return Ok(tool_message(&call, result)),
            crate::ToolClaimOutcome::Reserved(claim) => claim,
        };
        let invocation = match registered.prepare_invocation_value(call.id, call.arguments.clone())
        {
            Ok(prepared) => prepared,
            Err(ToolExecutionError::Validation(error)) if error.is_argument_validation() => {
                return self.finish_argument_validation(&call, error);
            }
            Err(error) => return Err(ProviderError::message(error.message())),
        };
        let executor = registered.executor();
        let facts = policy
            .resolve_facts(registered.descriptor(), &invocation, &authority)
            .map_err(ProviderError::message)?;
        let mut approved_operation: Option<(OperationId, OperationMode)> = None;
        match policy.evaluate(&ToolPolicyInput {
            descriptor: registered.descriptor(),
            invocation: &invocation,
            facts: &facts,
            authority: &authority,
        }) {
            ToolDecision::Allow => {}
            ToolDecision::Deny { reason } => {
                return Ok(tool_message(
                    &call,
                    ToolResult::from_value(serde_json::json!({ "ok": false, "error": reason })),
                ))
            }
            ToolDecision::RequireApproval { operation } => {
                let mode = operation.mode;
                let operation = operation.bind(OperationId::new(), self.run_id);
                self.run_table
                    .operations()
                    .register(operation.clone())
                    .map_err(|error| ProviderError::message(error.message()))?;
                let mut guard = PendingOperationGuard {
                    table: &self.run_table,
                    run_id: self.run_id,
                    operation_id: operation.id,
                    active: true,
                };
                self.run_table
                    .set_state(&self.run_id, RunState::AwaitingOperation)
                    .map_err(|error| ProviderError::message(error.message()))?;
                self.run_table
                    .emit(
                        &self.run_id,
                        RunEvent::OperationRequested {
                            operation: operation.clone(),
                        },
                    )
                    .map_err(|error| ProviderError::message(error.message()))?;
                let host_decision = match mode {
                    OperationMode::BlockingApproval => self
                        .run_table
                        .operations()
                        .wait(&self.run_id, &operation.id)
                        .await
                        .map_err(operation_provider_error),
                    OperationMode::DeferredCommit => self
                        .run_table
                        .operations()
                        .wait_for_commit_or_reject(&self.run_id, &operation.id)
                        .await
                        .map_err(operation_provider_error),
                };
                guard.active = false;
                let host_decision = host_decision?;
                let still_waiting = self
                    .run_table
                    .operations()
                    .has_pending_operations(&self.run_id)
                    .map_err(|error| ProviderError::message(error.message()))?;
                match host_decision {
                    OperationDecision::Approve { .. } => {
                        if !still_waiting {
                            self.run_table
                                .set_state(&self.run_id, RunState::Running)
                                .map_err(|error| ProviderError::message(error.message()))?;
                        }
                        approved_operation = Some((operation.id, mode));
                    }
                    OperationDecision::Reject { reason } => {
                        if !still_waiting {
                            self.run_table
                                .set_state(&self.run_id, RunState::Running)
                                .map_err(|error| ProviderError::message(error.message()))?;
                        }
                        return Ok(tool_message(
                            &call,
                            ToolResult::from_value(serde_json::json!({
                                "ok": false,
                                "error": reason.unwrap_or_else(|| "Operation rejected.".to_string())
                            })),
                        ));
                    }
                };
            }
        }
        self.run_table
            .emit(
                &self.run_id,
                RunEvent::ToolStarted {
                    invocation_id: call.id,
                    name: call.name.clone(),
                    arguments: call.arguments.clone(),
                },
            )
            .map_err(|error| ProviderError::message(error.message()))?;
        if cancellation.is_cancelled() {
            if let Some((operation_id, mode)) = approved_operation {
                let _ = finish_host_operation(
                    &self.run_table,
                    &self.run_id,
                    operation_id,
                    mode,
                    Err("Run was cancelled.".to_string()),
                );
            }
            return Err(ProviderError::cancelled());
        }
        claim.start();
        let execution = tokio::select! {
            _ = cancellation.cancelled() => Err(ProviderError::cancelled()),
            result = executor.execute(invocation, ToolExecutionContext) => result
                .map_err(|error| ProviderError::message(error.message())),
        };
        let result = match execution {
            Ok(result) => result,
            Err(error) => {
                claim.fail(ToolExecutionError::Failed(error.message.clone()));
                if let Some((operation_id, mode)) = approved_operation {
                    let _ = finish_host_operation(
                        &self.run_table,
                        &self.run_id,
                        operation_id,
                        mode,
                        Err(error.to_string()),
                    );
                }
                return Err(error);
            }
        };
        claim.complete(result.clone());
        if let Some((operation_id, mode)) = approved_operation {
            finish_host_operation(&self.run_table, &self.run_id, operation_id, mode, Ok(()))
                .map_err(|error| ProviderError::message(error.message()))?;
        }
        self.run_table
            .emit(
                &self.run_id,
                RunEvent::ToolFinished {
                    invocation_id: call.id,
                    name: call.name.clone(),
                    result: result.value.clone(),
                },
            )
            .map_err(|error| ProviderError::message(error.message()))?;
        Ok(tool_message(&call, result))
    }

    fn finish_argument_validation(
        &self,
        call: &ToolCall,
        error: aifluxon_core::ToolValidationError,
    ) -> Result<Message, ProviderError> {
        let result = ToolResult::from_value(crate::validation_error_value(&error));
        self.run_table
            .emit(
                &self.run_id,
                RunEvent::ToolStarted {
                    invocation_id: call.id,
                    name: call.name.clone(),
                    arguments: call.arguments.clone(),
                },
            )
            .map_err(|error| ProviderError::message(error.message()))?;
        self.run_table
            .emit(
                &self.run_id,
                RunEvent::ToolFinished {
                    invocation_id: call.id,
                    name: call.name.clone(),
                    result: result.value.clone(),
                },
            )
            .map_err(|error| ProviderError::message(error.message()))?;
        Ok(tool_message(call, result))
    }

    fn finish_unregistered_tool(
        &self,
        call: &ToolCall,
        tools: &ToolRegistry,
    ) -> Result<Message, ProviderError> {
        self.consume_tool_invocation().map_err(|error| {
            ProviderError::new(
                aifluxon_core::ProviderErrorCode::BudgetExceeded,
                format!("Agent loop budget exceeded: {:?}", error.kind),
            )
        })?;
        let available = tools.advertised_tool_names();
        let suggestions = suggest_similar_tools(&call.name, &available, 6);
        let hint = if suggestions.is_empty() {
            String::new()
        } else {
            format!(" Similar available tools: {}.", suggestions.join(", "))
        };
        let payload = serde_json::json!({
            "ok": false,
            "unregisteredTool": true,
            "tool": call.name,
            "suggestions": suggestions,
            "error": format!(
                "Tool `{}` is not registered in this run.{hint} Use one of the currently available tools.",
                call.name
            ),
        });
        let result = ToolResult::from_value(payload);
        self.run_table
            .emit(
                &self.run_id,
                RunEvent::ToolStarted {
                    invocation_id: call.id,
                    name: call.name.clone(),
                    arguments: call.arguments.clone(),
                },
            )
            .map_err(|error| ProviderError::message(error.message()))?;
        self.run_table
            .emit(
                &self.run_id,
                RunEvent::ToolFinished {
                    invocation_id: call.id,
                    name: call.name.clone(),
                    result: result.value.clone(),
                },
            )
            .map_err(|error| ProviderError::message(error.message()))?;
        Ok(tool_message(call, result))
    }
}

struct TurnVisibleTracker {
    inner: Arc<dyn ModelEventSink>,
    saw_visible: AtomicBool,
}

impl TurnVisibleTracker {
    fn new(inner: Arc<dyn ModelEventSink>) -> Self {
        Self {
            inner,
            saw_visible: AtomicBool::new(false),
        }
    }

    fn saw_visible_output(&self) -> bool {
        self.saw_visible.load(Ordering::Relaxed)
    }
}

impl ModelEventSink for TurnVisibleTracker {
    fn on_text_delta(&self, delta: &str) {
        if !delta.is_empty() {
            self.saw_visible.store(true, Ordering::Relaxed);
        }
        self.inner.on_text_delta(delta);
    }

    fn on_reasoning_delta(&self, delta: &str) {
        self.inner.on_reasoning_delta(delta);
    }

    fn on_tool_call_delta(&self, delta: ToolCallDelta<'_>) {
        self.inner.on_tool_call_delta(delta);
    }

    fn on_boundary(&self, boundary: StreamContentBoundary) {
        self.inner.on_boundary(boundary);
    }

    fn on_usage(&self, usage: &Value) {
        self.inner.on_usage(usage);
    }
}

fn suggest_similar_tools(requested: &str, available: &[String], limit: usize) -> Vec<String> {
    if limit == 0 || available.is_empty() {
        return Vec::new();
    }
    let normalize = |raw: &str| -> String {
        raw.trim()
            .chars()
            .map(|ch| {
                if ch.is_ascii_alphanumeric() {
                    ch.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect()
    };
    let req_norm = normalize(requested);
    let req_tokens: Vec<&str> = req_norm
        .split('_')
        .filter(|tok| tok.len() >= 2 && *tok != "mcp")
        .collect();
    let mut scored: Vec<(usize, &String)> = available
        .iter()
        .map(|cand| {
            let cand_norm = normalize(cand);
            let mut score = 0usize;
            if cand_norm == req_norm {
                score += 100;
            } else if !req_norm.is_empty()
                && (cand_norm.contains(&req_norm) || req_norm.contains(&cand_norm))
            {
                score += 30;
            }
            for tok in &req_tokens {
                if cand_norm.contains(tok) {
                    score += 10;
                }
            }
            (score, cand)
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    let mut out = Vec::new();
    for (score, cand) in scored {
        if out.len() >= limit {
            break;
        }
        if score == 0 && !out.is_empty() {
            break;
        }
        out.push(cand.clone());
    }
    out
}

struct PendingOperationGuard<'a> {
    table: &'a RunTable,
    run_id: aifluxon_core::RunId,
    operation_id: OperationId,
    active: bool,
}

impl Drop for PendingOperationGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self
                .table
                .operations()
                .remove(&self.run_id, &self.operation_id);
        }
    }
}

fn operation_provider_error(error: crate::OperationError) -> ProviderError {
    if error == crate::OperationError::Cancelled {
        ProviderError::cancelled()
    } else {
        ProviderError::message(error.message())
    }
}

fn finish_host_operation(
    table: &RunTable,
    run_id: &aifluxon_core::RunId,
    operation_id: OperationId,
    mode: OperationMode,
    result: Result<(), String>,
) -> Result<(), crate::operations::OperationError> {
    match mode {
        OperationMode::BlockingApproval => {
            table
                .operations()
                .finish_blocking_approval(run_id, &operation_id, result)
        }
        OperationMode::DeferredCommit => {
            table
                .operations()
                .finish_commit(run_id, &operation_id, result)
        }
    }
}

// Providers are extensible. Enforce the same terminal contract even when a
// custom provider does not use the bundled protocol decoders.
fn validate_terminal(turn: &ModelTurn) -> Result<(), ProviderError> {
    match turn.terminal {
        ProviderTerminal::Cancelled => {
            return Err(ProviderError::cancelled());
        }
        ProviderTerminal::Error => {
            return Err(ProviderError::new(
                aifluxon_core::ProviderErrorCode::TerminalError,
                "PROVIDER_TERMINAL_ERROR: Provider ended the model turn with an error.",
            ));
        }
        ProviderTerminal::ToolCalls if !turn.tool_calls.is_empty() => {}
        ProviderTerminal::Stop | ProviderTerminal::Continue(_) if turn.tool_calls.is_empty() => {
            return Ok(());
        }
        _ => {
            return Err(ProviderError::new(
                aifluxon_core::ProviderErrorCode::InvalidTurn,
                "PROVIDER_INVALID_TURN: Terminal state does not match the tool calls.",
            ));
        }
    }
    if turn.tool_calls.len() == 1 {
        let call = &turn.tool_calls[0];
        if call.name.trim().is_empty()
            || !call.arguments.is_object()
            || call.wire_call_id_cow().trim().is_empty()
        {
            return Err(ProviderError::new(
                aifluxon_core::ProviderErrorCode::InvalidToolCall,
                "PROVIDER_INVALID_TOOL_CALL: Tool calls must have a name, object arguments, and unique identifiers.",
            ));
        }
        return Ok(());
    }
    let mut ids = std::collections::HashSet::with_capacity(turn.tool_calls.len());
    let mut wire_ids = std::collections::HashSet::with_capacity(turn.tool_calls.len());
    for call in &turn.tool_calls {
        let wire_id = call.wire_call_id_cow();
        if call.name.trim().is_empty()
            || !call.arguments.is_object()
            || wire_id.trim().is_empty()
            || !ids.insert(call.id)
            || !wire_ids.insert(wire_id)
        {
            return Err(ProviderError::new(aifluxon_core::ProviderErrorCode::InvalidToolCall,
                "PROVIDER_INVALID_TOOL_CALL: Tool calls must have a name, object arguments, and unique identifiers.",
            ));
        }
    }
    Ok(())
}

fn complete_without_tools(mut messages: Vec<Message>, turn: ModelTurn) -> RunExecutionResult {
    if !turn.text.is_empty() || !turn.reasoning.is_empty() || !turn.opaque.is_null() {
        messages.push(assistant_message(&turn));
    }
    RunExecutionResult { turn, messages }
}

fn assistant_message(turn: &ModelTurn) -> Message {
    Message {
        role: MessageRole::Assistant,
        content: (!turn.text.is_empty())
            .then(|| ContentPart::Text(turn.text.clone()))
            .into_iter()
            .collect(),
        tool_calls: turn.tool_calls.clone(),
        tool_call_id: None,
        provider_state: (!turn.opaque.is_null()).then(|| turn.opaque.clone()),
    }
}

fn tool_message(call: &ToolCall, result: ToolResult) -> Message {
    let content = result
        .content
        .filter(|content| !content.is_empty())
        .unwrap_or_else(|| vec![ContentPart::Text(result.value.to_string())]);
    Message {
        role: MessageRole::Tool,
        content,
        tool_calls: Vec::new(),
        tool_call_id: Some(call.id),
        provider_state: call
            .provider_call_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(|id| serde_json::json!({ "call_id": id })),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::AgentBudgetKind;
    use aifluxon_core::{ProviderCapabilities, ProviderSessionKey, RunId, ToolInvocationId};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    struct PausedTool {
        executions: Arc<AtomicUsize>,
        started: tokio::sync::Notify,
        finish: tokio::sync::Notify,
    }

    #[async_trait::async_trait]
    impl crate::ToolExecutor for PausedTool {
        async fn execute(
            &self,
            _: crate::ToolInvocation,
            _: ToolExecutionContext,
        ) -> Result<ToolResult, ToolExecutionError> {
            self.executions.fetch_add(1, Ordering::SeqCst);
            self.started.notify_one();
            self.finish.notified().await;
            Ok(ToolResult::from_value(serde_json::json!({"done": true})))
        }
    }

    #[tokio::test]
    async fn registered_tool_reserves_before_await_and_reuses_success_after_duplicate_rejection() {
        let coordinator = AgentCoordinator::new();
        let tools = Arc::new(ToolRegistry::new());
        let tool = Arc::new(PausedTool {
            executions: Arc::new(AtomicUsize::new(0)),
            started: Default::default(),
            finish: Default::default(),
        });
        tools
            .register(
                aifluxon_core::ToolDescriptor {
                    name: "effect".into(),
                    description: "side effect".into(),
                    input_schema: serde_json::json!({"type":"object"}),
                    effect: aifluxon_core::ToolEffect::ExternalSideEffect,
                    required_capabilities: vec![],
                    parallel_safe: false,
                },
                tool.clone(),
            )
            .unwrap();
        let call = ToolCall {
            id: ToolInvocationId::new(),
            name: "effect".into(),
            arguments: serde_json::json!({}),
            provider_call_id: Some("call".into()),
        };
        let authority = ExecutionAuthority {
            permission_mode: aifluxon_core::PermissionMode::Default,
            filesystem_scope: aifluxon_core::AgentFilesystemScope::Isolated,
            capabilities: Default::default(),
        };
        let cancellation = coordinator
            .run_table
            .cancellation_token(&coordinator.run_id)
            .unwrap();
        let first = coordinator.execute_registered_tool(
            call.clone(),
            tools.clone(),
            Arc::new(crate::AllowAllToolPolicy),
            authority.clone(),
            cancellation.clone(),
        );
        tokio::pin!(first);
        tokio::select! {
            _ = tool.started.notified() => {},
            result = &mut first => panic!("tool must remain in flight: {result:?}"),
        }
        let duplicate = coordinator
            .execute_registered_tool(
                call.clone(),
                tools.clone(),
                Arc::new(crate::AllowAllToolPolicy),
                authority.clone(),
                cancellation.clone(),
            )
            .await;
        assert!(duplicate.is_err());
        tool.finish.notify_one();
        let first = first.await.unwrap();
        let cached = coordinator
            .execute_registered_tool(
                call,
                tools,
                Arc::new(crate::AllowAllToolPolicy),
                authority,
                cancellation,
            )
            .await
            .unwrap();
        assert_eq!(first, cached);
        assert_eq!(tool.executions.load(Ordering::SeqCst), 1);
        assert_eq!(
            coordinator
                .run_table
                .events_since(&coordinator.run_id, 0)
                .unwrap()
                .iter()
                .filter(|event| matches!(event.event, RunEvent::ToolStarted { .. }))
                .count(),
            1
        );
    }
    struct CountingProvider {
        remaining_tool_turns: Mutex<u32>,
    }

    #[async_trait::async_trait]
    impl ModelProvider for CountingProvider {
        fn id(&self) -> &aifluxon_core::ProviderId {
            static ID: std::sync::OnceLock<aifluxon_core::ProviderId> = std::sync::OnceLock::new();
            ID.get_or_init(|| aifluxon_core::ProviderId::new("counting"))
        }

        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::openai_compatible()
        }

        async fn next_turn(
            &self,
            _request: ModelTurnRequest,
            _sink: Arc<dyn ModelEventSink>,
        ) -> Result<ModelTurn, ProviderError> {
            let mut remaining = self
                .remaining_tool_turns
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if *remaining == 0 {
                return Ok(ModelTurn {
                    text: "done".to_string(),
                    reasoning: String::new(),
                    tool_calls: Vec::new(),
                    usage: None,
                    terminal: aifluxon_core::ProviderTerminal::Stop,
                    opaque: serde_json::json!({ "thought_signature": "kept" }),
                });
            }
            *remaining -= 1;
            Ok(ModelTurn {
                text: String::new(),
                reasoning: String::new(),
                tool_calls: vec![ToolCall {
                    id: ToolInvocationId::from_stable_key("call-1"),
                    name: "read_file".to_string(),
                    arguments: serde_json::json!({}),
                    provider_call_id: Some("call-1".to_string()),
                }],
                usage: None,
                terminal: aifluxon_core::ProviderTerminal::ToolCalls,
                opaque: serde_json::json!({}),
            })
        }
    }

    #[test]
    fn bug_agent_014_budget_is_not_reset_after_provider_retry() {
        let coordinator = AgentCoordinator::new();
        coordinator.consume_model_round().unwrap();
        coordinator.consume_tool_invocation().unwrap();
        coordinator.consume_model_round().unwrap();
        assert!(coordinator.consume_model_round().is_ok());
        for _ in 0..61 {
            coordinator.consume_model_round().unwrap();
        }
        assert_eq!(
            coordinator.consume_model_round().unwrap_err().kind,
            AgentBudgetKind::ModelRounds
        );
        assert_eq!(
            coordinator.consume_model_round().unwrap_err().kind,
            AgentBudgetKind::ModelRounds
        );
    }

    #[tokio::test]
    async fn bug_agent_032_web_protocol_ledger_does_not_reexecute_runtime_tools() {
        let coordinator = AgentCoordinator::new();
        let invocations = AtomicUsize::new(0);
        let execute = |_call: &ToolCall| {
            invocations.fetch_add(1, Ordering::SeqCst);
            serde_json::json!({ "ok": true })
        };
        let provider = CountingProvider {
            remaining_tool_turns: Mutex::new(2),
        };
        let request = ModelTurnRequest {
            model: "test-model".to_string(),
            messages: Vec::new(),
            tools: Vec::new(),
            session_key: ProviderSessionKey::from_cache_session("session-a"),
            run_id: RunId::new(),
            opaque_state: None,
            features: Default::default(),
        };
        let turn = coordinator
            .run_model_tool_loop(&provider, request, execute)
            .await
            .unwrap();
        assert_eq!(turn.text, "done");
        assert_eq!(turn.opaque["thought_signature"], "kept");
        assert_eq!(invocations.load(Ordering::SeqCst), 1);
        assert_eq!(coordinator.execution_count(), 1);
    }

    struct ContinuationProvider {
        remaining: Mutex<u32>,
        session_keys: Mutex<Vec<String>>,
        run_ids: Mutex<Vec<RunId>>,
    }

    #[async_trait::async_trait]
    impl ModelProvider for ContinuationProvider {
        fn id(&self) -> &aifluxon_core::ProviderId {
            static ID: std::sync::OnceLock<aifluxon_core::ProviderId> = std::sync::OnceLock::new();
            ID.get_or_init(|| aifluxon_core::ProviderId::new("continuation"))
        }

        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::openai_compatible()
        }

        async fn next_turn(
            &self,
            request: ModelTurnRequest,
            _sink: Arc<dyn ModelEventSink>,
        ) -> Result<ModelTurn, ProviderError> {
            self.session_keys
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(request.session_key.as_str().to_string());
            self.run_ids
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(request.run_id);
            let mut remaining = self
                .remaining
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if *remaining == 0 {
                return Ok(ModelTurn {
                    text: "done".to_string(),
                    reasoning: String::new(),
                    tool_calls: Vec::new(),
                    usage: None,
                    terminal: ProviderTerminal::Stop,
                    opaque: serde_json::json!({ "cursor": "kept" }),
                });
            }
            *remaining -= 1;
            Ok(ModelTurn {
                text: "partial".to_string(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                usage: None,
                terminal: ProviderTerminal::Continue(
                    aifluxon_core::ContinuationReason::ProviderRequested,
                ),
                opaque: serde_json::json!({ "cursor": "kept" }),
            })
        }
    }

    fn continuation_request() -> ModelTurnRequest {
        ModelTurnRequest {
            model: "test-model".to_string(),
            messages: Vec::new(),
            tools: Vec::new(),
            session_key: ProviderSessionKey::from_cache_session("session-a"),
            run_id: RunId::new(),
            opaque_state: None,
            features: Default::default(),
        }
    }

    #[tokio::test]
    async fn continuation_runs_another_model_turn() {
        let coordinator = AgentCoordinator::new();
        let provider = ContinuationProvider {
            remaining: Mutex::new(1),
            session_keys: Mutex::new(Vec::new()),
            run_ids: Mutex::new(Vec::new()),
        };
        let turn = coordinator
            .run_model_tool_loop(
                &provider,
                continuation_request(),
                |_| serde_json::json!({ "ok": true }),
            )
            .await
            .unwrap();
        assert_eq!(turn.text, "done");
        assert_eq!(coordinator.model_rounds(), 2);
        assert_eq!(provider.session_keys.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn unlimited_simple_loop_continues_past_the_old_round_and_continuation_limits() {
        let table = RunTable::new();
        let context = table
            .start(None, None, aifluxon_core::RunLimits::unlimited())
            .unwrap();
        let coordinator = AgentCoordinator::for_run(table, context.run_id);
        let provider = ContinuationProvider {
            remaining: Mutex::new(128),
            session_keys: Mutex::new(Vec::new()),
            run_ids: Mutex::new(Vec::new()),
        };
        let turn = coordinator
            .run_model_tool_loop(
                &provider,
                continuation_request(),
                |_| serde_json::json!({ "ok": true }),
            )
            .await
            .unwrap();
        assert_eq!(turn.text, "done");
        assert_eq!(coordinator.model_rounds(), 129);
    }

    #[tokio::test]
    async fn continuation_does_not_reset_model_budget() {
        let coordinator = AgentCoordinator::new();
        let provider = ContinuationProvider {
            remaining: Mutex::new(1),
            session_keys: Mutex::new(Vec::new()),
            run_ids: Mutex::new(Vec::new()),
        };
        coordinator
            .run_model_tool_loop(
                &provider,
                continuation_request(),
                |_| serde_json::json!({ "ok": true }),
            )
            .await
            .unwrap();
        assert_eq!(coordinator.model_rounds(), 2);
        for _ in 0..62 {
            coordinator.consume_model_round().unwrap();
        }
        assert_eq!(
            coordinator.consume_model_round().unwrap_err().kind,
            AgentBudgetKind::ModelRounds
        );
    }

    #[tokio::test]
    async fn continuation_preserves_run_identity_and_session_key() {
        let coordinator = AgentCoordinator::new();
        let provider = ContinuationProvider {
            remaining: Mutex::new(1),
            session_keys: Mutex::new(Vec::new()),
            run_ids: Mutex::new(Vec::new()),
        };
        coordinator
            .run_model_tool_loop(
                &provider,
                continuation_request(),
                |_| serde_json::json!({ "ok": true }),
            )
            .await
            .unwrap();
        let keys = provider.session_keys.lock().unwrap().clone();
        let runs = provider.run_ids.lock().unwrap().clone();
        assert_eq!(keys, vec!["session-a".to_string(), "session-a".to_string()]);
        assert_eq!(runs[0], runs[1]);
    }
    struct TerminalProvider(ModelTurn);

    #[async_trait::async_trait]
    impl ModelProvider for TerminalProvider {
        fn id(&self) -> &aifluxon_core::ProviderId {
            static ID: std::sync::OnceLock<aifluxon_core::ProviderId> = std::sync::OnceLock::new();
            ID.get_or_init(|| aifluxon_core::ProviderId::new("terminal-fixture"))
        }
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::openai_compatible()
        }
        async fn next_turn(
            &self,
            _: ModelTurnRequest,
            _: Arc<dyn ModelEventSink>,
        ) -> Result<ModelTurn, ProviderError> {
            Ok(self.0.clone())
        }
    }

    #[tokio::test]
    async fn both_loops_reject_error_cancel_and_inconsistent_terminals_before_dispatch() {
        for (terminal, has_call, code) in [
            (ProviderTerminal::Error, false, "PROVIDER_TERMINAL_ERROR:"),
            (ProviderTerminal::Cancelled, false, "Run was cancelled."),
            (ProviderTerminal::ToolCalls, false, "PROVIDER_INVALID_TURN:"),
            (ProviderTerminal::Stop, true, "PROVIDER_INVALID_TURN:"),
            (
                ProviderTerminal::Continue(aifluxon_core::ContinuationReason::ProviderRequested),
                true,
                "PROVIDER_INVALID_TURN:",
            ),
        ] {
            let provider = Arc::new(TerminalProvider(ModelTurn {
                text: "visible text must not hide an invalid terminal".into(),
                reasoning: String::new(),
                usage: None,
                terminal,
                opaque: serde_json::json!({}),
                tool_calls: if has_call {
                    vec![ToolCall {
                        id: ToolInvocationId::new(),
                        name: "unregistered".into(),
                        arguments: serde_json::json!({}),
                        provider_call_id: Some("call-1".into()),
                    }]
                } else {
                    vec![]
                },
            }));
            let simple = AgentCoordinator::new();
            let error = simple
                .run_model_tool_loop(provider.as_ref(), continuation_request(), |_| {
                    panic!("invalid turn must never dispatch a tool")
                })
                .await
                .unwrap_err();
            assert!(error.message.starts_with(code), "{error}");
            assert_eq!(simple.model_rounds(), 1);
            let registered = AgentCoordinator::new();
            let error = registered
                .run_registered_model_tool_loop(
                    provider,
                    Arc::new(ToolRegistry::new()),
                    Arc::new(crate::AllowAllToolPolicy),
                    ExecutionAuthority {
                        permission_mode: aifluxon_core::PermissionMode::Default,
                        filesystem_scope: aifluxon_core::AgentFilesystemScope::Workspace,
                        capabilities: Default::default(),
                    },
                    continuation_request(),
                    Arc::new(NoopModelEventSink),
                )
                .await
                .unwrap_err();
            assert!(error.message.starts_with(code), "{error}");
            assert_eq!(registered.model_rounds(), 1);
            assert_eq!(registered.execution_count(), 0);
            if terminal == ProviderTerminal::Cancelled {
                assert_eq!(
                    registered
                        .run_table
                        .snapshot(&registered.run_id)
                        .unwrap()
                        .state,
                    aifluxon_core::RunState::Cancelled
                );
            }
        }
    }

    #[tokio::test]
    async fn parallel_tool_failure_does_not_deadlock_on_sibling_approval_wait() {
        struct FailingTool;
        #[async_trait::async_trait]
        impl crate::ToolExecutor for FailingTool {
            async fn execute(
                &self,
                _: crate::ToolInvocation,
                _: ToolExecutionContext,
            ) -> Result<ToolResult, ToolExecutionError> {
                tokio::task::yield_now().await;
                Err(ToolExecutionError::Failed("sibling failed".to_string()))
            }
        }
        struct OkTool;
        #[async_trait::async_trait]
        impl crate::ToolExecutor for OkTool {
            async fn execute(
                &self,
                _: crate::ToolInvocation,
                _: ToolExecutionContext,
            ) -> Result<ToolResult, ToolExecutionError> {
                Ok(ToolResult::from_value(serde_json::json!({ "ok": true })))
            }
        }
        struct ApprovalForSecondTool;
        impl ToolPolicy for ApprovalForSecondTool {
            fn evaluate(&self, input: &ToolPolicyInput<'_>) -> ToolDecision {
                if input.descriptor.name == "slow_approval" {
                    ToolDecision::RequireApproval {
                        operation: aifluxon_core::PendingOperationDraft {
                            invocation_id: Some(input.invocation.id),
                            effect: input.descriptor.effect,
                            mode: OperationMode::BlockingApproval,
                            summary: "wait forever unless cancelled".to_string(),
                            payload: Value::Null,
                            deadline: None,
                        },
                    }
                } else {
                    ToolDecision::Allow
                }
            }
        }

        let coordinator = AgentCoordinator::new();
        let tools = Arc::new(ToolRegistry::new());
        for (name, exec) in [
            (
                "fast_fail",
                Arc::new(FailingTool) as Arc<dyn crate::ToolExecutor>,
            ),
            (
                "slow_approval",
                Arc::new(OkTool) as Arc<dyn crate::ToolExecutor>,
            ),
        ] {
            tools
                .register(
                    aifluxon_core::ToolDescriptor {
                        name: name.to_string(),
                        description: name.to_string(),
                        input_schema: serde_json::json!({ "type": "object" }),
                        effect: aifluxon_core::ToolEffect::PureRead,
                        required_capabilities: vec![],
                        parallel_safe: true,
                    },
                    exec,
                )
                .unwrap();
        }
        let provider = Arc::new(TerminalProvider(ModelTurn {
            text: String::new(),
            reasoning: String::new(),
            tool_calls: vec![
                ToolCall {
                    id: ToolInvocationId::new(),
                    name: "slow_approval".to_string(),
                    arguments: serde_json::json!({}),
                    provider_call_id: Some("call-slow".to_string()),
                },
                ToolCall {
                    id: ToolInvocationId::new(),
                    name: "fast_fail".to_string(),
                    arguments: serde_json::json!({}),
                    provider_call_id: Some("call-fail".to_string()),
                },
            ],
            usage: None,
            terminal: ProviderTerminal::ToolCalls,
            opaque: Value::Null,
        }));
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            coordinator.run_registered_model_tool_loop(
                provider,
                tools,
                Arc::new(ApprovalForSecondTool),
                ExecutionAuthority {
                    permission_mode: aifluxon_core::PermissionMode::Default,
                    filesystem_scope: aifluxon_core::AgentFilesystemScope::Isolated,
                    capabilities: Default::default(),
                },
                continuation_request(),
                Arc::new(NoopModelEventSink),
            ),
        )
        .await
        .expect("parallel tool failure must not deadlock waiting for sibling approval");
        assert!(result.is_err());
        // Orphaned approval op was cleaned up, so run can cleanly transition to Failed.
        coordinator
            .run_table
            .finish_failed(&coordinator.run_id, "failed")
            .unwrap();
    }

    #[tokio::test]
    async fn unregistered_tool_feedback_policy_recovers_and_bounds_loops() {
        struct QueueProvider {
            turns: std::sync::Mutex<std::collections::VecDeque<Result<ModelTurn, ProviderError>>>,
            requests: std::sync::Mutex<Vec<ModelTurnRequest>>,
        }
        #[async_trait::async_trait]
        impl ModelProvider for QueueProvider {
            fn id(&self) -> &aifluxon_core::ProviderId {
                static ID: std::sync::OnceLock<aifluxon_core::ProviderId> =
                    std::sync::OnceLock::new();
                ID.get_or_init(|| aifluxon_core::ProviderId::new("queue-fixture"))
            }
            fn capabilities(&self) -> ProviderCapabilities {
                ProviderCapabilities::openai_compatible()
            }
            async fn next_turn(
                &self,
                request: ModelTurnRequest,
                _sink: Arc<dyn ModelEventSink>,
            ) -> Result<ModelTurn, ProviderError> {
                self.requests.lock().unwrap().push(request);
                self.turns.lock().unwrap().pop_front().expect("queued turn")
            }
        }
        struct OkTool;
        #[async_trait::async_trait]
        impl crate::ToolExecutor for OkTool {
            async fn execute(
                &self,
                _: crate::ToolInvocation,
                _: ToolExecutionContext,
            ) -> Result<ToolResult, ToolExecutionError> {
                Ok(ToolResult::from_value(serde_json::json!({ "ok": true })))
            }
        }

        let tools = Arc::new(ToolRegistry::new());
        tools
            .register(
                aifluxon_core::ToolDescriptor {
                    name: "mcp__multisim__check_netlist".to_string(),
                    description: "Check netlist".to_string(),
                    input_schema: serde_json::json!({ "type": "object" }),
                    effect: aifluxon_core::ToolEffect::PureRead,
                    required_capabilities: vec![],
                    parallel_safe: true,
                },
                Arc::new(OkTool),
            )
            .unwrap();

        // Case 1: Mixed valid + unregistered tool call feeds structured error with suggestions back to model,
        // allowing the model to recover on round 2.
        let provider = Arc::new(QueueProvider {
            turns: std::sync::Mutex::new(std::collections::VecDeque::from([
                Ok(ModelTurn {
                    text: String::new(),
                    reasoning: String::new(),
                    tool_calls: vec![
                        ToolCall {
                            id: ToolInvocationId::new(),
                            name: "mcp__multisim__check_netlist".to_string(),
                            arguments: serde_json::json!({}),
                            provider_call_id: Some("call-valid".to_string()),
                        },
                        ToolCall {
                            id: ToolInvocationId::new(),
                            name: "mcp__multisim__check_layout".to_string(),
                            arguments: serde_json::json!({}),
                            provider_call_id: Some("call-missing".to_string()),
                        },
                    ],
                    usage: None,
                    terminal: ProviderTerminal::ToolCalls,
                    opaque: Value::Null,
                }),
                Ok(ModelTurn {
                    text: "recovered".to_string(),
                    reasoning: String::new(),
                    tool_calls: vec![],
                    usage: None,
                    terminal: ProviderTerminal::Stop,
                    opaque: Value::Null,
                }),
            ])),
            requests: std::sync::Mutex::new(Vec::new()),
        });

        let coordinator =
            AgentCoordinator::new().with_recovery_policy(RuntimeRecoveryPolicy::resilient());
        let outcome = coordinator
            .run_registered_model_tool_loop(
                provider.clone(),
                tools.clone(),
                Arc::new(crate::AllowAllToolPolicy),
                ExecutionAuthority {
                    permission_mode: aifluxon_core::PermissionMode::Default,
                    filesystem_scope: aifluxon_core::AgentFilesystemScope::Isolated,
                    capabilities: Default::default(),
                },
                continuation_request(),
                Arc::new(NoopModelEventSink),
            )
            .await
            .expect("should recover via structured unregistered tool feedback");
        assert_eq!(outcome.turn.text, "recovered");
        assert_eq!(coordinator.execution_count(), 1);
        {
            let requests = provider.requests.lock().unwrap();
            let second_req = &requests[1];
            let tool_msgs: Vec<_> = second_req
                .messages
                .iter()
                .filter(|m| m.role == aifluxon_core::MessageRole::Tool)
                .collect();
            assert_eq!(tool_msgs.len(), 2);
            let err_text = match &tool_msgs[1].content[0] {
                aifluxon_core::ContentPart::Text(t) => t.as_str(),
                _ => panic!("expected text tool feedback"),
            };
            assert!(err_text.contains("unregisteredTool"));
            assert!(err_text.contains("mcp__multisim__check_netlist"));
        }

        // Case 2: Repeated unregistered-only rounds abort cleanly once max_consecutive_rounds is exceeded.
        let bad_turn = ModelTurn {
            text: String::new(),
            reasoning: String::new(),
            tool_calls: vec![ToolCall {
                id: ToolInvocationId::new(),
                name: "totally_missing".to_string(),
                arguments: serde_json::json!({}),
                provider_call_id: Some("call-bad".to_string()),
            }],
            usage: None,
            terminal: ProviderTerminal::ToolCalls,
            opaque: Value::Null,
        };
        let failing_provider = Arc::new(QueueProvider {
            turns: std::sync::Mutex::new(std::collections::VecDeque::from([
                Ok(bad_turn.clone()),
                Ok(bad_turn.clone()),
                Ok(bad_turn),
            ])),
            requests: std::sync::Mutex::new(Vec::new()),
        });
        let bounded = AgentCoordinator::new().with_recovery_policy(RuntimeRecoveryPolicy {
            unregistered_tool_policy: UnregisteredToolPolicy::FeedbackToModel {
                max_consecutive_rounds: 2,
            },
            max_invalid_tool_call_retries: 0,
        });
        let err = bounded
            .run_registered_model_tool_loop(
                failing_provider,
                tools,
                Arc::new(crate::AllowAllToolPolicy),
                ExecutionAuthority {
                    permission_mode: aifluxon_core::PermissionMode::Default,
                    filesystem_scope: aifluxon_core::AgentFilesystemScope::Isolated,
                    capabilities: Default::default(),
                },
                continuation_request(),
                Arc::new(NoopModelEventSink),
            )
            .await
            .unwrap_err();
        assert!(err.message.contains("unregistered tool `totally_missing`"));
        assert_eq!(bounded.model_rounds(), 3);
    }

    #[tokio::test]
    async fn invalid_tool_call_recovery_retries_only_when_no_visible_output_was_emitted() {
        struct InvalidThenValidProvider {
            emit_visible_before_error: bool,
            attempts: std::sync::atomic::AtomicUsize,
        }
        #[async_trait::async_trait]
        impl ModelProvider for InvalidThenValidProvider {
            fn id(&self) -> &aifluxon_core::ProviderId {
                static ID: std::sync::OnceLock<aifluxon_core::ProviderId> =
                    std::sync::OnceLock::new();
                ID.get_or_init(|| aifluxon_core::ProviderId::new("invalid-tool-fixture"))
            }
            fn capabilities(&self) -> ProviderCapabilities {
                ProviderCapabilities::openai_compatible()
            }
            async fn next_turn(
                &self,
                request: ModelTurnRequest,
                sink: Arc<dyn ModelEventSink>,
            ) -> Result<ModelTurn, ProviderError> {
                let attempt = self
                    .attempts
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if attempt == 0 {
                    if self.emit_visible_before_error {
                        sink.on_text_delta("already visible");
                    }
                    return Err(ProviderError::new(
                        aifluxon_core::ProviderErrorCode::InvalidToolCall,
                        "malformed json arguments",
                    ));
                }
                // Verify corrective feedback message was injected.
                assert!(request.messages.iter().any(|m| {
                    m.content.iter().any(|part| match part {
                        aifluxon_core::ContentPart::Text(t) => {
                            t.contains("malformed or incomplete")
                        }
                        _ => false,
                    })
                }));
                Ok(ModelTurn {
                    text: "recovered after malformed json".to_string(),
                    reasoning: String::new(),
                    tool_calls: vec![],
                    usage: None,
                    terminal: ProviderTerminal::Stop,
                    opaque: Value::Null,
                })
            }
        }

        struct NoopTool;
        #[async_trait::async_trait]
        impl crate::ToolExecutor for NoopTool {
            async fn execute(
                &self,
                _: crate::ToolInvocation,
                _: ToolExecutionContext,
            ) -> Result<ToolResult, ToolExecutionError> {
                Ok(ToolResult::from_value(serde_json::json!({ "ok": true })))
            }
        }
        let tools = Arc::new(ToolRegistry::new());
        tools
            .register(
                aifluxon_core::ToolDescriptor {
                    name: "write_file".to_string(),
                    description: "Write file".to_string(),
                    input_schema: serde_json::json!({ "type": "object" }),
                    effect: aifluxon_core::ToolEffect::PureRead,
                    required_capabilities: vec![],
                    parallel_safe: true,
                },
                Arc::new(NoopTool),
            )
            .unwrap();

        // Unpublished InvalidToolCall recovers cleanly.
        let recoverable = Arc::new(InvalidThenValidProvider {
            emit_visible_before_error: false,
            attempts: std::sync::atomic::AtomicUsize::new(0),
        });
        let coordinator =
            AgentCoordinator::new().with_recovery_policy(RuntimeRecoveryPolicy::resilient());
        let outcome = coordinator
            .run_registered_model_tool_loop(
                recoverable.clone(),
                tools.clone(),
                Arc::new(crate::AllowAllToolPolicy),
                ExecutionAuthority {
                    permission_mode: aifluxon_core::PermissionMode::Default,
                    filesystem_scope: aifluxon_core::AgentFilesystemScope::Isolated,
                    capabilities: Default::default(),
                },
                continuation_request(),
                Arc::new(NoopModelEventSink),
            )
            .await
            .expect("unpublished InvalidToolCall should recover");
        assert_eq!(outcome.turn.text, "recovered after malformed json");
        assert_eq!(
            recoverable
                .attempts
                .load(std::sync::atomic::Ordering::SeqCst),
            2
        );

        // Published visible text before InvalidToolCall must NOT retry.
        let published = Arc::new(InvalidThenValidProvider {
            emit_visible_before_error: true,
            attempts: std::sync::atomic::AtomicUsize::new(0),
        });
        let coordinator2 =
            AgentCoordinator::new().with_recovery_policy(RuntimeRecoveryPolicy::resilient());
        let err = coordinator2
            .run_registered_model_tool_loop(
                published.clone(),
                tools,
                Arc::new(crate::AllowAllToolPolicy),
                ExecutionAuthority {
                    permission_mode: aifluxon_core::PermissionMode::Default,
                    filesystem_scope: aifluxon_core::AgentFilesystemScope::Isolated,
                    capabilities: Default::default(),
                },
                continuation_request(),
                Arc::new(NoopModelEventSink),
            )
            .await
            .unwrap_err();
        assert_eq!(err.code, aifluxon_core::ProviderErrorCode::InvalidToolCall);
        assert_eq!(
            published.attempts.load(std::sync::atomic::Ordering::SeqCst),
            1
        );
    }
}
