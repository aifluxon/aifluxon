#![allow(dead_code)]

use aifluxon_core::{ToolCall, ToolInvocationId};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};

const MAX_PENDING_TOOL_CALLS: usize = 1024;

#[derive(Default)]
struct PendingToolCall {
    id: String,
    name: String,
    arguments: String,
    extra_content: Option<Value>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamDeltaKind {
    UsageOnly,
    Reasoning,
    VisibleAnswer,
    ToolCall,
    Empty,
}

#[derive(Default)]
pub struct ToolCallAssembler {
    calls: BTreeMap<u64, PendingToolCall>,
    next_fallback_index: u64,
    metadata_snapshots: bool,
    gemini_contract: bool,
    exceeded_limit: bool,
}

impl ToolCallAssembler {
    pub(crate) fn observed_call_count(&self) -> usize {
        self.calls.len()
    }

    pub(crate) fn use_gemini_contract(&mut self) {
        self.gemini_contract = true;
        self.metadata_snapshots = true;
    }
    pub(crate) fn use_metadata_snapshots(&mut self) {
        self.metadata_snapshots = true;
    }

    fn get_or_insert_slot(&mut self, index: u64) -> Option<&mut PendingToolCall> {
        if !self.calls.contains_key(&index) {
            if self.calls.len() >= MAX_PENDING_TOOL_CALLS {
                self.exceeded_limit = true;
                return None;
            }
            if index >= self.next_fallback_index {
                self.next_fallback_index = index.saturating_add(1);
            }
        }
        Some(self.calls.entry(index).or_default())
    }

    pub(crate) fn upsert_responses_call(
        &mut self,
        index: u64,
        call_id: Option<&str>,
        name: Option<&str>,
        arguments: Option<&str>,
        is_snapshot: bool,
    ) {
        let metadata_snapshots = self.metadata_snapshots;
        let Some(accumulator) = self.get_or_insert_slot(index) else {
            return;
        };
        if let Some(id) = call_id {
            if is_snapshot || metadata_snapshots {
                if !id.is_empty() {
                    accumulator.id.clear();
                    accumulator.id.push_str(id);
                }
            } else {
                accumulator.id.push_str(id);
            }
        }
        if let Some(name) = name {
            if is_snapshot || metadata_snapshots {
                if !name.is_empty() {
                    accumulator.name.clear();
                    accumulator.name.push_str(name);
                }
            } else {
                accumulator.name.push_str(name);
            }
        }
        if let Some(arguments) = arguments {
            if is_snapshot {
                accumulator.arguments.clear();
                accumulator.arguments.push_str(arguments);
            } else {
                accumulator.arguments.push_str(arguments);
            }
        }
    }

    pub(crate) fn append_responses_arguments(&mut self, index: u64, arguments_delta: &str) {
        if let Some(accumulator) = self.get_or_insert_slot(index) {
            accumulator.arguments.push_str(arguments_delta);
        }
    }

    pub(crate) fn validate(&self) -> Result<(), aifluxon_core::ProviderError> {
        if self.exceeded_limit {
            return Err(aifluxon_core::ProviderError::new(
                aifluxon_core::ProviderErrorCode::InvalidToolCall,
                "PROVIDER_INVALID_TOOL_CALL: Tool call count exceeded safety limit; no tools were dispatched.",
            ));
        }
        let mut ids = HashSet::with_capacity(self.calls.len());
        for call in self.calls.values() {
            if call.id.trim().is_empty()
                || call.name.trim().is_empty()
                || !ids.insert(call.id.as_str())
                || !serde_json::from_str::<Value>(&call.arguments)
                    .is_ok_and(|arguments| arguments.is_object())
            {
                return Err(aifluxon_core::ProviderError::new(
                    aifluxon_core::ProviderErrorCode::InvalidToolCall,
                    "PROVIDER_INVALID_TOOL_CALL: Incomplete tool identity or JSON arguments; no tools were dispatched.",
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn validate_and_finish(self) -> Result<Vec<ToolCall>, aifluxon_core::ProviderError> {
        if self.exceeded_limit {
            return Err(aifluxon_core::ProviderError::new(
                aifluxon_core::ProviderErrorCode::InvalidToolCall,
                "PROVIDER_INVALID_TOOL_CALL: Tool call count exceeded safety limit; no tools were dispatched.",
            ));
        }
        let mut ids = HashSet::with_capacity(self.calls.len());
        let mut result = Vec::with_capacity(self.calls.len());
        for (_, call) in self.calls {
            let trimmed_id = call.id.trim();
            if trimmed_id.is_empty() || call.name.trim().is_empty() {
                return Err(aifluxon_core::ProviderError::new(
                    aifluxon_core::ProviderErrorCode::InvalidToolCall,
                    "PROVIDER_INVALID_TOOL_CALL: Incomplete tool identity or JSON arguments; no tools were dispatched.",
                ));
            }
            let Ok(arguments) = serde_json::from_str::<Value>(&call.arguments) else {
                return Err(aifluxon_core::ProviderError::new(
                    aifluxon_core::ProviderErrorCode::InvalidToolCall,
                    "PROVIDER_INVALID_TOOL_CALL: Incomplete tool identity or JSON arguments; no tools were dispatched.",
                ));
            };
            if !arguments.is_object() {
                return Err(aifluxon_core::ProviderError::new(
                    aifluxon_core::ProviderErrorCode::InvalidToolCall,
                    "PROVIDER_INVALID_TOOL_CALL: Incomplete tool identity or JSON arguments; no tools were dispatched.",
                ));
            }
            let id = ToolInvocationId::from_stable_key(&call.id);
            if !ids.insert(call.id.clone()) {
                return Err(aifluxon_core::ProviderError::new(
                    aifluxon_core::ProviderErrorCode::InvalidToolCall,
                    "PROVIDER_INVALID_TOOL_CALL: Incomplete tool identity or JSON arguments; no tools were dispatched.",
                ));
            }
            result.push(ToolCall {
                id,
                name: call.name,
                arguments,
                provider_call_id: Some(call.id),
            });
        }
        Ok(result)
    }

    pub fn apply_chat_delta(
        &mut self,
        delta_tool_call: &Value,
        fallback_position: usize,
        is_snapshot: bool,
    ) {
        let index: u64 = if self.gemini_contract
            && delta_tool_call
                .get("index")
                .and_then(Value::as_u64)
                .is_none()
        {
            // Gemini emits separate, complete tool calls without OpenAI's index.
            // Their native ID distinguishes calls; position zero is not a stream identity.
            delta_tool_call
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .map(|id| {
                    self.calls
                        .iter()
                        .find(|(_, call)| call.id == id)
                        .map(|(&idx, _)| idx)
                        .unwrap_or(self.next_fallback_index)
                })
                .unwrap_or_else(|| {
                    streamed_tool_call_index_u64(
                        delta_tool_call,
                        fallback_position,
                        self.next_fallback_index,
                    )
                })
        } else {
            streamed_tool_call_index_u64(
                delta_tool_call,
                fallback_position,
                self.next_fallback_index,
            )
        };
        let metadata_snapshots = self.metadata_snapshots;
        let Some(accumulator) = self.get_or_insert_slot(index) else {
            return;
        };
        if let Some(extra) = delta_tool_call
            .get("extra_content")
            .filter(|value| value.is_object())
        {
            crate::gemini::merge_extra_content(
                accumulator
                    .extra_content
                    .get_or_insert_with(|| serde_json::json!({})),
                extra,
            );
        }
        if let Some(id) = delta_tool_call.get("id").and_then(Value::as_str) {
            if is_snapshot || metadata_snapshots {
                if !id.is_empty() {
                    accumulator.id.clear();
                    accumulator.id.push_str(id);
                }
            } else {
                accumulator.id.push_str(id);
            }
        }
        if let Some(function) = delta_tool_call.get("function") {
            if let Some(name) = function.get("name").and_then(Value::as_str) {
                if is_snapshot || metadata_snapshots {
                    if !name.is_empty() {
                        accumulator.name.clear();
                        accumulator.name.push_str(name);
                    }
                } else {
                    accumulator.name.push_str(name);
                }
            }
            if let Some(arguments) = function.get("arguments").and_then(Value::as_str) {
                if is_snapshot {
                    accumulator.arguments.clear();
                    accumulator.arguments.push_str(arguments);
                } else {
                    accumulator.arguments.push_str(arguments);
                }
            }
        }
        if let Some(name) = delta_tool_call.get("name").and_then(Value::as_str) {
            if is_snapshot {
                if !name.is_empty() {
                    accumulator.name.clear();
                    accumulator.name.push_str(name);
                }
            } else if accumulator.name.is_empty() {
                accumulator.name.push_str(name);
            }
        }
        if let Some(arguments) = delta_tool_call.get("arguments").and_then(Value::as_str) {
            if is_snapshot {
                accumulator.arguments.clear();
                accumulator.arguments.push_str(arguments);
            } else if delta_tool_call.get("function").is_none() {
                accumulator.arguments.push_str(arguments);
            }
        }
    }

    pub(crate) fn extra_content_by_call_id(&self) -> Value {
        let mut metadata = serde_json::Map::new();
        for call in self.calls.values() {
            if !call.id.is_empty() {
                if let Some(extra) = &call.extra_content {
                    metadata.insert(call.id.clone(), extra.clone());
                }
            }
        }
        Value::Object(metadata)
    }

    pub fn finish(self) -> Vec<ToolCall> {
        self.calls
            .into_values()
            .map(|call| {
                let provider_call_id = if call.id.trim().is_empty() {
                    None
                } else {
                    Some(call.id.clone())
                };
                let stable_key = provider_call_id
                    .clone()
                    .unwrap_or_else(|| format!("{}:{}", call.name, call.arguments));
                let arguments =
                    serde_json::from_str(&call.arguments).unwrap_or(Value::String(call.arguments));
                ToolCall {
                    id: ToolInvocationId::from_stable_key(&stable_key),
                    name: call.name,
                    arguments,
                    provider_call_id,
                }
            })
            .collect()
    }
}

fn streamed_tool_call_index_u64(
    delta_tool_call: &Value,
    fallback_position: usize,
    next_index: u64,
) -> u64 {
    delta_tool_call
        .get("index")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| {
            let fallback = fallback_position as u64;
            if fallback < next_index {
                fallback
            } else {
                next_index
            }
        })
}

pub fn streamed_tool_call_index(
    delta_tool_call: &Value,
    fallback_position: usize,
    tool_calls_len: usize,
) -> usize {
    delta_tool_call
        .get("index")
        .and_then(Value::as_u64)
        .map(|index| index as usize)
        .unwrap_or_else(|| {
            if fallback_position < tool_calls_len {
                fallback_position
            } else {
                tool_calls_len
            }
        })
}

pub fn classify_chat_completion_chunk(value: &Value) -> StreamDeltaKind {
    let delta = value
        .pointer("/choices/0/delta")
        .or_else(|| value.get("delta"));
    let has_tool_calls = delta
        .and_then(|delta| delta.get("tool_calls"))
        .and_then(Value::as_array)
        .is_some_and(|calls| !calls.is_empty());
    if has_tool_calls {
        return StreamDeltaKind::ToolCall;
    }
    let content = delta
        .and_then(|delta| delta.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let reasoning = delta
        .and_then(|delta| {
            delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
        })
        .and_then(Value::as_str)
        .unwrap_or("");
    if !reasoning.trim().is_empty() && content.trim().is_empty() {
        return StreamDeltaKind::Reasoning;
    }
    if !content.trim().is_empty() {
        return StreamDeltaKind::VisibleAnswer;
    }
    if value.get("usage").is_some() {
        return StreamDeltaKind::UsageOnly;
    }
    StreamDeltaKind::Empty
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn bug_agent_023_tool_argument_deltas_assemble_in_order() {
        let mut assembler = ToolCallAssembler::default();
        assembler.apply_chat_delta(
            &json!({ "index": 0, "id": "call_", "function": { "name": "she" } }),
            0,
            false,
        );
        assembler.apply_chat_delta(
            &json!({ "index": 1, "id": "call_b", "function": { "name": "read_file" } }),
            1,
            false,
        );
        assembler.apply_chat_delta(
            &json!({ "index": 0, "id": "a", "function": { "name": "ll", "arguments": "{\"com" } }),
            0,
            false,
        );
        assembler.apply_chat_delta(
            &json!({ "index": 0, "function": { "arguments": "mand\":\"echo \\\"{ok}\\\"\"}" } }),
            0,
            false,
        );
        assembler.apply_chat_delta(
            &json!({ "index": 1, "function": { "arguments": "{\"path\":\"src/lib.rs\"}" } }),
            1,
            false,
        );
        let calls = assembler.finish();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "shell");
        assert_eq!(calls[0].arguments, json!({ "command": "echo \"{ok}\"" }));
        assert_eq!(calls[1].name, "read_file");
        assert_eq!(calls[1].arguments, json!({ "path": "src/lib.rs" }));
        assert_ne!(calls[0].id, calls[1].id);
        assert_eq!(calls[0].provider_call_id.as_deref(), Some("call_a"));
        assert_eq!(calls[1].provider_call_id.as_deref(), Some("call_b"));
    }

    #[test]
    fn bug_agent_024_usage_only_deltas_do_not_fake_activity() {
        let kind = classify_chat_completion_chunk(&json!({
            "choices": [{ "delta": {}, "finish_reason": null }],
            "usage": { "prompt_tokens": 12, "completion_tokens": 0 }
        }));
        assert_eq!(kind, StreamDeltaKind::UsageOnly);
        assert_ne!(kind, StreamDeltaKind::VisibleAnswer);
        assert_ne!(kind, StreamDeltaKind::Reasoning);
    }

    #[test]
    fn bug_agent_025_reasoning_deltas_do_not_leak_as_answers() {
        let kind = classify_chat_completion_chunk(&json!({
            "choices": [{
                "delta": { "reasoning_content": "I should inspect the file first." }
            }]
        }));
        assert_eq!(kind, StreamDeltaKind::Reasoning);
        assert_ne!(kind, StreamDeltaKind::VisibleAnswer);
    }

    #[test]
    fn sparse_large_tool_indices_do_not_oom_or_emit_placeholders() {
        let mut assembler = ToolCallAssembler::default();
        assembler.use_metadata_snapshots();
        assembler.apply_chat_delta(
            &json!({ "index": 1_000_000_000_u64, "id": "call_sparse", "function": { "name": "lookup", "arguments": "{\"k\":" } }),
            0,
            false,
        );
        assembler.apply_chat_delta(
            &json!({ "index": 1_000_000_000_u64, "id": "", "function": { "name": "", "arguments": "\"v\"}" } }),
            0,
            false,
        );
        let calls = assembler.validate_and_finish().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "lookup");
        assert_eq!(calls[0].provider_call_id.as_deref(), Some("call_sparse"));
        assert_eq!(calls[0].arguments, json!({ "k": "v" }));
    }
}
