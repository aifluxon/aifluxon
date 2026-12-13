use aifluxon_core::{
    Message, OperationSnapshot, PendingOperation, RunEvent, RunEventEnvelope, RunState,
};
use serde_json::{json, Value};

pub fn envelope_to_json(envelope: &RunEventEnvelope) -> Value {
    let mut object = event_to_json(&envelope.event);
    object["sequence"] = json!(envelope.sequence);
    object["run_id"] = json!(envelope.run_id.hyphenated());
    object
}

pub fn event_to_json(event: &RunEvent) -> Value {
    match event {
        RunEvent::RunStarted { context } => json!({
            "type": "run_started",
            "session_id": context.session_id.map(|id| id.hyphenated()),
            "parent_run_id": context.parent_run_id.map(|id| id.hyphenated()),
        }),
        RunEvent::StateChanged { state } => json!({
            "type": "state_changed",
            "state": run_state_name(*state),
        }),
        RunEvent::ModelDelta { delta } => json!({
            "type": "text_delta",
            "delta": delta,
        }),
        RunEvent::ReasoningDelta { delta } => json!({
            "type": "reasoning_delta",
            "delta": delta,
        }),
        RunEvent::ToolCallDelta {
            slot,
            call_id,
            name_delta,
            arguments_delta,
        } => json!({
            "type": "tool_call_delta",
            "slot": slot,
            "call_id": call_id,
            "name_delta": name_delta,
            "arguments_delta": arguments_delta,
        }),
        RunEvent::ContentBoundary { boundary } => json!({
            "type": "content_boundary",
            "boundary": boundary,
        }),
        RunEvent::ToolStarted {
            invocation_id,
            name,
            arguments,
        } => json!({
            "type": "tool_started",
            "invocation_id": invocation_id.hyphenated(),
            "name": name,
            "arguments": arguments,
        }),
        RunEvent::ToolFinished {
            invocation_id,
            name,
            result,
        } => json!({
            "type": "tool_finished",
            "invocation_id": invocation_id.hyphenated(),
            "name": name,
            "result": result,
        }),
        RunEvent::OperationRequested { operation } => json!({
            "type": "operation_requested",
            "operation": pending_operation_to_json(operation),
        }),
        RunEvent::UsageUpdated { usage } => json!({
            "type": "usage_updated",
            "usage": usage,
        }),
        RunEvent::ArtifactProduced { artifact } => json!({
            "type": "artifact_produced",
            "artifact": artifact.as_str(),
        }),
        RunEvent::Completed { output } => json!({
            "type": "completed",
            "output": output.iter().map(message_to_json).collect::<Vec<_>>(),
        }),
        RunEvent::Failed { message, error } => {
            let mut value = json!({ "type": "failed", "message": message });
            if let Some(error) = error {
                value["error_code"] = json!(error.code.as_str());
                value["error_kind"] = json!(provider_error_kind_name(error.code));
                value["http_status"] = json!(error.http_status);
                value["retry_after_ms"] = json!(error
                    .retry_after
                    .map(|delay| delay.as_millis().min(u64::MAX as u128) as u64));
                if let Some(upstream_code) = error.upstream_code() {
                    value["upstream_code"] = json!(upstream_code);
                }
                if let Some(upstream_type) = error.upstream_type() {
                    value["upstream_type"] = json!(upstream_type);
                }
                if let Some(upstream_param) = error.upstream_param() {
                    value["upstream_param"] = json!(upstream_param);
                }
                if let Some(request_id) = error.request_id() {
                    value["request_id"] = json!(request_id);
                }
            }
            value
        }
        RunEvent::Cancelled => json!({
            "type": "cancelled",
        }),
    }
}

pub fn pending_operation_to_json(operation: &PendingOperation) -> Value {
    json!({
        "id": operation.id.hyphenated(),
        "run_id": operation.run_id.hyphenated(),
        "invocation_id": operation.invocation_id.map(|id| id.hyphenated()),
        "effect": format!("{:?}", operation.effect),
        "mode": match operation.mode {
            aifluxon_core::OperationMode::BlockingApproval => "blocking_approval",
            aifluxon_core::OperationMode::DeferredCommit => "deferred_commit",
        },
        "summary": operation.summary,
        "payload": operation.payload,
    })
}

pub fn operation_snapshot_to_json(snapshot: &OperationSnapshot) -> Value {
    let mut value = pending_operation_to_json(&snapshot.operation);
    value["state"] = json!(format!("{:?}", snapshot.state));
    value
}

fn run_state_name(state: RunState) -> &'static str {
    match state {
        RunState::Running => "running",
        RunState::AwaitingOperation => "awaiting_operation",
        RunState::Completed => "completed",
        RunState::Failed => "failed",
        RunState::Cancelled => "cancelled",
    }
}

fn provider_error_kind_name(code: aifluxon_core::ProviderErrorCode) -> &'static str {
    use aifluxon_core::ProviderErrorCode;
    match code {
        ProviderErrorCode::Cancelled => "Cancelled",
        ProviderErrorCode::RateLimited => "RateLimited",
        ProviderErrorCode::BudgetExceeded => "BudgetExceeded",
        other if other.is_retryable() => "Transient",
        _ => "Provider",
    }
}

fn message_to_json(message: &Message) -> Value {
    serde_json::to_value(message).unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aifluxon_core::{ProviderError, ProviderErrorCode, StreamContentBoundary};

    #[test]
    fn event_to_json_serializes_tool_call_delta_boundary_and_upstream_error_metadata() {
        let delta_json = event_to_json(&RunEvent::ToolCallDelta {
            slot: 2,
            call_id: Some("call_9".to_string()),
            name_delta: Some("read_file".to_string()),
            arguments_delta: Some("{\"path\":".to_string()),
        });
        assert_eq!(delta_json["type"], "tool_call_delta");
        assert_eq!(delta_json["slot"], 2);
        assert_eq!(delta_json["call_id"], "call_9");
        assert_eq!(delta_json["name_delta"], "read_file");
        assert_eq!(delta_json["arguments_delta"], "{\"path\":");

        let boundary_json = event_to_json(&RunEvent::ContentBoundary {
            boundary: StreamContentBoundary::ReasoningPart,
        });
        assert_eq!(boundary_json["type"], "content_boundary");
        assert_eq!(boundary_json["boundary"], "reasoning_part");

        let err = ProviderError::new(ProviderErrorCode::FinishError, "stream error")
            .with_upstream_code(Some("usage_limit_exceeded".to_string()))
            .with_upstream_type(Some("insufficient_quota".to_string()))
            .with_request_id(Some("req_xyz".to_string()));
        let failed_json = event_to_json(&RunEvent::Failed {
            message: err.to_string(),
            error: Some(err),
        });
        assert_eq!(failed_json["type"], "failed");
        assert_eq!(failed_json["upstream_code"], "usage_limit_exceeded");
        assert_eq!(failed_json["upstream_type"], "insufficient_quota");
        assert_eq!(failed_json["request_id"], "req_xyz");
        assert!(failed_json.get("upstream_param").is_none());
    }
}
