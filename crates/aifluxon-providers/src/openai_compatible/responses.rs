use super::chat_completions::{finished_tool_calls, image_is_file_id, usage_value};
use crate::common::{reconcile_terminal_text, TextDeltaReconciler, ToolCallAssembler};
use aifluxon_core::{
    ContentPart, ContinuationReason, Message, MessageRole, ModelEventSink, ModelTurn,
    ModelTurnRequest, ProviderError, ProviderTerminal, StreamContentBoundary, ToolCallDelta,
    ToolInvocationId,
};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

pub fn build_responses_body(request: &ModelTurnRequest) -> Value {
    build_responses_body_with_options(request, false)
}

pub fn build_responses_body_with_options(
    request: &ModelTurnRequest,
    promote_static_instructions_to_developer: bool,
) -> Value {
    let mut input = Vec::new();
    let mut instructions = Vec::new();
    let mut collecting_leading_instructions = true;
    let mut call_ids = HashMap::new();
    for message in &request.messages {
        if collecting_leading_instructions && message.role == MessageRole::System {
            if let Some(text) = single_text_content(message) {
                instructions.push(text);
                continue;
            }
        }
        collecting_leading_instructions = false;
        input.extend(message_to_responses_items(message, &mut call_ids));
    }
    let ephemeral = request
        .features
        .ephemeral_instructions
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let top_level_instructions = if promote_static_instructions_to_developer {
        if !instructions.is_empty() {
            input.insert(
                0,
                json!({
                    "role": "developer",
                    "content": [{ "type": "input_text", "text": instructions.join("\n\n") }],
                }),
            );
        }
        ephemeral.map(str::to_string)
    } else {
        if let Some(ephemeral) = ephemeral {
            instructions.push(ephemeral.to_string());
        }
        (!instructions.is_empty()).then(|| instructions.join("\n\n"))
    };
    let mut body = json!({
        "model": request.model,
        "input": input,
        "stream": true,
        "store": false,
    });
    if let Some(instructions) = top_level_instructions {
        body["instructions"] = json!(instructions);
    }
    if !request.tools.is_empty() {
        body["tools"] = Value::Array(
            request
                .tools
                .iter()
                .map(|descriptor| {
                    let mut parameters = descriptor.input_schema.clone();
                    if let Some(object) = parameters.as_object_mut() {
                        object.entry("type").or_insert_with(|| json!("object"));
                    }
                    json!({
                        "type": "function",
                        "name": descriptor.name,
                        "description": descriptor.description,
                        "parameters": parameters,
                    })
                })
                .collect(),
        );
        body["tool_choice"] = json!("auto");
    }
    body
}

fn message_to_responses_items(
    message: &Message,
    call_ids: &mut HashMap<ToolInvocationId, String>,
) -> Vec<Value> {
    if message.role == MessageRole::Tool {
        return vec![function_call_output_item(message, call_ids)];
    }

    let (replay_items, covers_full_turn) = replay_items_from_message(message);
    record_function_call_ids(&replay_items, call_ids);
    if covers_full_turn {
        return replay_items;
    }

    let mut items = replay_items;
    // Codex encrypted reasoning already lives in replay items. Only synthesize
    // plaintext reasoning_text when nothing was preserved, matching EasyPhy.
    if items.is_empty() {
        if let Some(reasoning) = reasoning_content_from_message(message) {
            items.push(json!({
                "type": "reasoning",
                "content": [{
                    "type": "reasoning_text",
                    "text": reasoning,
                }],
            }));
        }
    }

    let content = responses_content(message);
    if responses_content_is_present(&content) {
        items.push(json!({
            "role": responses_role(message.role),
            "content": content,
        }));
    }

    for call in &message.tool_calls {
        let call_id = call.wire_call_id();
        call_ids.insert(call.id, call_id.clone());
        items.push(json!({
            "type": "function_call",
            "call_id": call_id,
            "name": call.name,
            "arguments": arguments_to_responses_wire(&call.arguments),
        }));
    }
    items
}

fn function_call_output_item(
    message: &Message,
    call_ids: &HashMap<ToolInvocationId, String>,
) -> Value {
    json!({
        "type": "function_call_output",
        "call_id": resolve_function_call_id(message, call_ids),
        "output": tool_output_content(message),
    })
}

fn resolve_function_call_id(
    message: &Message,
    call_ids: &HashMap<ToolInvocationId, String>,
) -> String {
    if let Some(call_id) = message
        .provider_state
        .as_ref()
        .and_then(|state| state.get("call_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
    {
        return call_id.to_string();
    }
    message
        .tool_call_id
        .and_then(|id| call_ids.get(&id).cloned())
        .or_else(|| message.tool_call_id.map(|id| id.hyphenated()))
        .unwrap_or_default()
}

fn replay_items_from_message(message: &Message) -> (Vec<Value>, bool) {
    let Some(state) = message.provider_state.as_ref() else {
        return (Vec::new(), false);
    };
    if let Some(items) = state.as_array().filter(|items| !items.is_empty()) {
        return (filter_persisted_turn_items(items), true);
    }
    if let Some(items) = state
        .get("responses_turn_items")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
    {
        return (filter_persisted_turn_items(items), true);
    }
    for key in [
        "response_items",
        "responses_replay_items",
        "responses_reasoning_items",
    ] {
        if let Some(items) = state
            .get(key)
            .and_then(Value::as_array)
            .filter(|items| !items.is_empty())
        {
            // Codex/OpenAI: pass encrypted reasoning and hosted search items through
            // unchanged, then reconstruct function_call from canonical tool_calls.
            return (items.to_vec(), false);
        }
    }
    if let Some(items) = state
        .get("terminal_output")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
    {
        return (codex_style_partial_replay_items(items), false);
    }
    (Vec::new(), false)
}

fn filter_persisted_turn_items(items: &[Value]) -> Vec<Value> {
    items
        .iter()
        .filter_map(|item| match item.get("role").and_then(Value::as_str) {
            Some("tool") => Some(function_call_output_from_chat_item(item)),
            _ => match item.get("type").and_then(Value::as_str) {
                Some("message")
                    if item.get("role").and_then(Value::as_str) == Some("assistant") =>
                {
                    Some(item.clone())
                }
                Some(
                    "reasoning"
                    | "function_call"
                    | "function_call_output"
                    | "web_search_call"
                    | "custom_tool_call"
                    | "custom_tool_call_output",
                ) => Some(item.clone()),
                _ => None,
            },
        })
        .collect()
}

fn codex_style_partial_replay_items(items: &[Value]) -> Vec<Value> {
    items
        .iter()
        .filter(|item| {
            matches!(
                item.get("type").and_then(Value::as_str),
                Some("reasoning" | "web_search_call")
            )
        })
        .cloned()
        .collect()
}

fn function_call_output_from_chat_item(item: &Value) -> Value {
    json!({
        "type": "function_call_output",
        "call_id": item
            .get("tool_call_id")
            .or_else(|| item.get("call_id"))
            .and_then(Value::as_str)
            .unwrap_or_default(),
        "output": item
            .get("output")
            .or_else(|| item.get("content"))
            .map(value_to_tool_output)
            .unwrap_or_default(),
    })
}

fn single_text_content(message: &Message) -> Option<String> {
    match message.content.as_slice() {
        [ContentPart::Text(text)] => Some(text.clone()),
        _ => None,
    }
}

fn record_function_call_ids(items: &[Value], call_ids: &mut HashMap<ToolInvocationId, String>) {
    for item in items {
        if item.get("type").and_then(Value::as_str) != Some("function_call") {
            continue;
        }
        let Some(call_id) = item
            .get("call_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
        else {
            continue;
        };
        call_ids.insert(
            ToolInvocationId::from_stable_key(call_id),
            call_id.to_string(),
        );
    }
}

fn reasoning_content_from_message(message: &Message) -> Option<String> {
    message.provider_state.as_ref().and_then(|state| {
        state
            .get("reasoning_content")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|content| !content.is_empty())
            .map(str::to_string)
    })
}

fn responses_role(role: MessageRole) -> &'static str {
    match role {
        MessageRole::System => "system",
        MessageRole::User => "user",
        MessageRole::Assistant => "assistant",
        MessageRole::Tool => "user",
    }
}

fn responses_content(message: &Message) -> Value {
    if message.content.len() == 1 {
        if let ContentPart::Text(text) = &message.content[0] {
            return json!(text);
        }
    }
    let text_type = if message.role == MessageRole::Assistant {
        "output_text"
    } else {
        "input_text"
    };
    Value::Array(
        message
            .content
            .iter()
            .map(|part| match part {
                ContentPart::Text(text) => json!({ "type": text_type, "text": text }),
                ContentPart::Image(image) => image_to_responses_wire(image),
            })
            .collect(),
    )
}

fn image_to_responses_wire(image: &aifluxon_core::ImageContent) -> Value {
    if image_is_file_id(image.artifact.as_str()) {
        json!({
            "type": "input_image",
            "file_id": image.artifact.as_str(),
        })
    } else {
        json!({
            "type": "input_image",
            "image_url": image.artifact.as_str(),
        })
    }
}

fn responses_content_is_present(content: &Value) -> bool {
    match content {
        Value::String(text) => !text.trim().is_empty(),
        Value::Array(parts) => !parts.is_empty(),
        _ => false,
    }
}

fn tool_output_text(message: &Message) -> String {
    let texts = message
        .content
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text(text) => Some(text.as_str()),
            ContentPart::Image(_) => None,
        })
        .collect::<Vec<_>>();
    if texts.len() == 1 {
        texts[0].to_string()
    } else {
        texts.join("")
    }
}

fn tool_output_content(message: &Message) -> Value {
    if !message
        .content
        .iter()
        .any(|part| matches!(part, ContentPart::Image(_)))
    {
        return json!(tool_output_text(message));
    }

    Value::Array(
        message
            .content
            .iter()
            .map(|part| match part {
                ContentPart::Text(text) => json!({ "type": "input_text", "text": text }),
                ContentPart::Image(image) => image_to_responses_wire(image),
            })
            .collect(),
    )
}

fn value_to_tool_output(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

fn arguments_to_responses_wire(arguments: &Value) -> String {
    match arguments {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

#[derive(Default)]
pub struct ReasoningPartState {
    inner: TextDeltaReconciler,
}

impl ReasoningPartState {
    fn push<'a>(&mut self, delta: &'a str, allow_cumulative: bool) -> Option<&'a str> {
        self.inner
            .push_compatible_slice(delta, false, allow_cumulative)
    }

    fn complete<'a>(&mut self, text: &'a str) -> Result<Option<&'a str>, ProviderError> {
        self.inner
            .complete_slice(text)
            .map_err(ProviderError::message)
    }
}

#[derive(Default)]
pub struct OutputPartState {
    inner: TextDeltaReconciler,
}

impl OutputPartState {
    fn push<'a>(&mut self, delta: &'a str, allow_cumulative: bool) -> Option<&'a str> {
        self.inner
            .push_compatible_slice(delta, false, allow_cumulative)
    }

    fn complete<'a>(&mut self, text: &'a str) -> Result<Option<&'a str>, ProviderError> {
        self.inner
            .complete_slice(text)
            .map_err(ProviderError::message)
    }
}

#[derive(Default)]
pub struct ReplayState {
    items: Vec<Value>,
    index_by_key: HashMap<String, usize>,
}

impl ReplayState {
    fn upsert(&mut self, item: &Value) {
        let Some(key) = replay_item_key(item) else {
            if !self.items.iter().any(|existing| existing == item) {
                self.items.push(item.clone());
            }
            return;
        };
        if let Some(&idx) = self.index_by_key.get(&key) {
            self.items[idx] = item.clone();
        } else {
            let idx = self.items.len();
            self.items.push(item.clone());
            self.index_by_key.insert(key, idx);
        }
    }
}

enum TextPartKey {
    Item {
        item_id: String,
        content_index: u64,
    },
    Output {
        output_index: u64,
        content_index: u64,
    },
}

impl TextPartKey {
    fn matches(&self, item_id: Option<&str>, output_index: u64, content_index: u64) -> bool {
        match (self, item_id) {
            (
                Self::Item {
                    item_id: existing,
                    content_index: existing_ci,
                },
                Some(incoming),
            ) => *existing_ci == content_index && existing == incoming,
            (
                Self::Output {
                    output_index: existing_oi,
                    content_index: existing_ci,
                },
                None,
            ) => *existing_oi == output_index && *existing_ci == content_index,
            _ => false,
        }
    }

    fn from_parts(item_id: Option<&str>, output_index: u64, content_index: u64) -> Self {
        match item_id {
            Some(item_id) => Self::Item {
                item_id: item_id.to_string(),
                content_index,
            },
            None => Self::Output {
                output_index,
                content_index,
            },
        }
    }
}

struct PartMap<T> {
    entries: Vec<(TextPartKey, T)>,
}

impl<T> Default for PartMap<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
}

impl<T: Default> PartMap<T> {
    fn entry_for(&mut self, value: &Value) -> &mut T {
        let item_id = value.get("item_id").and_then(Value::as_str);
        let output_index = if item_id.is_none() {
            value
                .get("output_index")
                .and_then(Value::as_u64)
                .unwrap_or(0)
        } else {
            0
        };
        let content_index = value
            .get("summary_index")
            .or_else(|| value.get("content_index"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        self.entry_for_parts(item_id, output_index, content_index)
    }

    fn entry_for_parts(
        &mut self,
        item_id: Option<&str>,
        output_index: u64,
        content_index: u64,
    ) -> &mut T {
        let normalized_output_index = if item_id.is_none() { output_index } else { 0 };
        if let Some(pos) = self
            .entries
            .iter()
            .rposition(|(key, _)| key.matches(item_id, normalized_output_index, content_index))
        {
            return &mut self.entries[pos].1;
        }
        self.entries.push((
            TextPartKey::from_parts(item_id, normalized_output_index, content_index),
            T::default(),
        ));
        &mut self.entries.last_mut().expect("just pushed").1
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GeneratedArtifact {
    pub id: Option<String>,
    pub result: String,
    pub revised_prompt: Option<String>,
}

#[derive(Default)]
pub struct GeneratedArtifactState {
    images: Vec<GeneratedArtifact>,
    seen: HashSet<String>,
}

impl GeneratedArtifactState {
    fn capture(&mut self, item: &Value) {
        if item.get("type").and_then(Value::as_str) != Some("image_generation_call") {
            return;
        }
        let Some(result) = item
            .get("result")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|result| !result.is_empty())
        else {
            return;
        };
        let id = item
            .get("id")
            .or_else(|| item.get("call_id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(str::to_string);
        let key = id.clone().unwrap_or_else(|| {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            result.hash(&mut hasher);
            format!("result-{:016x}", hasher.finish())
        });
        if !self.seen.insert(key) {
            return;
        }
        self.images.push(GeneratedArtifact {
            id,
            result: result.to_string(),
            revised_prompt: item
                .get("revised_prompt")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|prompt| !prompt.is_empty())
                .map(str::to_string),
        });
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ResponsesTerminalStatus {
    Completed,
    Incomplete,
    Failed,
}

pub struct ResponsesTurnAssembler {
    allow_cumulative_delta: bool,
    state: ResponsesTurnState,
}

pub struct ResponsesTurnState {
    last_sequence_number: Option<u64>,
    seen_event_keys: HashSet<String>,
    reasoning_parts: PartMap<ReasoningPartState>,
    reasoning_summary_parts: PartMap<ReasoningPartState>,
    output_parts: PartMap<OutputPartState>,
    tools: ToolCallAssembler,
    replay: ReplayState,
    artifacts: GeneratedArtifactState,
    usage: Option<Value>,
    terminal: Option<ResponsesTerminalStatus>,
    terminal_event: Option<&'static str>,
    incomplete_reason: Option<String>,
    end_turn: Option<bool>,
    saw_output_done: bool,
    terminal_output_items: Vec<Value>,
    completed_output_items: Vec<(usize, Value)>,
    seen_summary_parts: u32,
    last_summary_index: Option<u64>,
    seen_message_items: u32,
    text: String,
    reasoning: String,
}

impl ResponsesTurnAssembler {
    pub fn new(allow_cumulative_delta: bool) -> Self {
        Self {
            allow_cumulative_delta,
            state: ResponsesTurnState {
                last_sequence_number: None,
                seen_event_keys: HashSet::new(),
                reasoning_parts: PartMap::default(),
                reasoning_summary_parts: PartMap::default(),
                output_parts: PartMap::default(),
                tools: ToolCallAssembler::default(),
                replay: ReplayState::default(),
                artifacts: GeneratedArtifactState::default(),
                usage: None,
                terminal: None,
                terminal_event: None,
                incomplete_reason: None,
                end_turn: None,
                saw_output_done: false,
                terminal_output_items: Vec::new(),
                completed_output_items: Vec::new(),
                seen_summary_parts: 0,
                last_summary_index: None,
                seen_message_items: 0,
                text: String::new(),
                reasoning: String::new(),
            },
        }
    }

    pub fn apply_value(
        &mut self,
        value: &Value,
        sink: &dyn ModelEventSink,
    ) -> Result<(), ProviderError> {
        if !looks_like_responses_stream_value(value) {
            return Ok(());
        }
        if !self.accept_event(value)? {
            return Ok(());
        }

        if let Some(status) = terminal_status(value) {
            self.state.terminal = Some(status);
            self.state.terminal_event = Some(match value.get("type").and_then(Value::as_str) {
                Some("response.completed") => "response.completed",
                Some("response.done") => "response.done",
                Some("response.incomplete") => "response.incomplete",
                Some("response.failed") => "response.failed",
                Some("response.cancelled") => "response.cancelled",
                Some("error") => "error",
                _ => "response_snapshot",
            });
        }
        if value
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|event_type| {
                event_type == "response.failed"
                    || event_type == "response.cancelled"
                    || event_type == "error"
            })
        {
            return Err(super::streaming::classify_stream_error(value, true));
        }

        if self.state.terminal.is_some() {
            let terminal = value.get("response").unwrap_or(value);
            if let Some(end_turn) = terminal.get("end_turn").filter(|value| !value.is_null()) {
                self.state.end_turn = Some(end_turn.as_bool().ok_or_else(|| {
                    ProviderError::new(
                        aifluxon_core::ProviderErrorCode::MalformedResponse,
                        "PROVIDER_MALFORMED_RESPONSE: end_turn must be a boolean.",
                    )
                })?);
            }
            if self.state.terminal == Some(ResponsesTerminalStatus::Incomplete) {
                self.state.incomplete_reason = terminal
                    .pointer("/incomplete_details/reason")
                    .or_else(|| terminal.pointer("/error/message"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| Some("incomplete".to_string()));
            }
        }

        if let Some(usage) = usage_from_responses(value) {
            self.state.usage = Some(usage.clone());
            sink.on_usage(&usage);
        }

        let output_index = value
            .get("output_index")
            .and_then(Value::as_u64)
            .map(|index| index as usize);
        match value.get("type").and_then(Value::as_str) {
            Some("response.reasoning_summary_part.added") => {
                let idx = value.get("summary_index").and_then(Value::as_u64);
                if self.state.seen_summary_parts > 0 {
                    sink.on_boundary(StreamContentBoundary::ReasoningPart);
                }
                self.state.seen_summary_parts = self.state.seen_summary_parts.saturating_add(1);
                if idx.is_some() {
                    self.state.last_summary_index = idx;
                }
                let text = value
                    .pointer("/part/text")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if !text.is_empty() {
                    self.push_reasoning_summary(value, text, sink);
                }
            }
            Some("response.reasoning_summary_text.delta") => {
                if let Some(idx) = value.get("summary_index").and_then(Value::as_u64) {
                    let changed = self
                        .state
                        .last_summary_index
                        .is_some_and(|previous| previous != idx);
                    self.state.last_summary_index = Some(idx);
                    if self.state.seen_summary_parts == 0 {
                        self.state.seen_summary_parts = 1;
                    }
                    if changed {
                        sink.on_boundary(StreamContentBoundary::ReasoningPart);
                    }
                }
                if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                    self.push_reasoning_summary(value, delta, sink);
                }
            }
            Some("response.reasoning_summary_text.done") => {
                if let Some(text) = value.get("text").and_then(Value::as_str) {
                    self.complete_reasoning_summary(value, text, sink)?;
                }
            }
            Some("response.reasoning_text.delta") => {
                if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                    self.push_reasoning(value, delta, sink);
                }
            }
            Some("response.reasoning_text.done") => {
                if let Some(text) = value.get("text").and_then(Value::as_str) {
                    self.complete_reasoning(value, text, sink)?;
                }
            }
            Some("response.output_text.delta" | "response.refusal.delta") => {
                if let Some(delta) = value.get("delta").and_then(Value::as_str) {
                    self.push_output(value, delta, sink);
                }
            }
            Some("response.output_text.done" | "response.refusal.done") => {
                self.state.saw_output_done = true;
                if let Some(text) = value
                    .get("text")
                    .or_else(|| value.get("refusal"))
                    .and_then(Value::as_str)
                {
                    self.complete_output(value, text, sink)?;
                }
            }
            Some("response.output_item.added") => {
                if let Some(item) = value.get("item") {
                    if item.get("type").and_then(Value::as_str) == Some("message") {
                        if self.state.seen_message_items > 0 {
                            sink.on_boundary(StreamContentBoundary::TextMessage);
                        }
                        self.state.seen_message_items =
                            self.state.seen_message_items.saturating_add(1);
                    }
                    if let Some(index) = output_index {
                        self.apply_function_call_item(index, item, false, sink);
                    }
                }
            }
            Some("response.function_call_arguments.delta") => {
                if let (Some(index), Some(delta)) =
                    (output_index, value.get("delta").and_then(Value::as_str))
                {
                    self.state
                        .tools
                        .append_responses_arguments(index as u64, delta);
                    if !delta.is_empty() {
                        sink.on_tool_call_delta(ToolCallDelta {
                            slot: index as u64,
                            call_id: None,
                            name_delta: None,
                            arguments_delta: Some(delta),
                            is_snapshot: false,
                        });
                    }
                }
            }
            Some("response.function_call_arguments.done") => {
                if let (Some(index), Some(arguments)) =
                    (output_index, value.get("arguments").and_then(Value::as_str))
                {
                    self.state.tools.upsert_responses_call(
                        index as u64,
                        None,
                        None,
                        Some(arguments),
                        true,
                    );
                    if !arguments.is_empty() {
                        sink.on_tool_call_delta(ToolCallDelta {
                            slot: index as u64,
                            call_id: None,
                            name_delta: None,
                            arguments_delta: Some(arguments),
                            is_snapshot: true,
                        });
                    }
                }
            }
            Some("response.output_item.done") => {
                if let (Some(index), Some(item)) = (output_index, value.get("item")) {
                    self.record_completed_output_item(index, item.clone());
                    self.state.artifacts.capture(item);
                    match item.get("type").and_then(Value::as_str) {
                        Some("reasoning" | "web_search_call") => self.state.replay.upsert(item),
                        Some("function_call") => {
                            self.apply_function_call_item(index, item, true, sink);
                        }
                        _ => {}
                    }
                }
            }
            _ => {
                if let Some(response) = terminal_snapshot(value) {
                    self.apply_terminal_snapshot(response, sink)?;
                }
            }
        }
        Ok(())
    }

    pub fn finish_checked(self) -> Result<ModelTurn, ProviderError> {
        self.finish_inner(true)
    }

    pub fn finish(self) -> Result<ModelTurn, ProviderError> {
        self.finish_inner(false)
    }

    fn finish_inner(self, validate_tools: bool) -> Result<ModelTurn, ProviderError> {
        match self.state.terminal {
            Some(ResponsesTerminalStatus::Completed) => {}
            Some(ResponsesTerminalStatus::Incomplete) => {
                let reason = self
                    .state
                    .incomplete_reason
                    .unwrap_or_else(|| "incomplete".to_string());
                return Err(ProviderError::new(
                    aifluxon_core::ProviderErrorCode::OutputIncomplete,
                    format!(
                        "PROVIDER_OUTPUT_INCOMPLETE: Responses stream ended incomplete: {reason}"
                    ),
                ));
            }
            Some(ResponsesTerminalStatus::Failed) => {
                return Err(ProviderError::message(
                    "Responses stream ended with a failed terminal.",
                ));
            }
            None => {
                return Err(ProviderError::new(aifluxon_core::ProviderErrorCode::StreamClosed,
                    "PROVIDER_STREAM_CLOSED: Responses stream ended without an explicit terminal event.",
                ));
            }
        }

        let observed_tool_calls = self.state.tools.observed_call_count();
        let tool_calls = if validate_tools {
            self.state.tools.validate_and_finish()?
        } else {
            finished_tool_calls(self.state.tools)
        };
        let generated_images = self
            .state
            .artifacts
            .images
            .iter()
            .map(|image| {
                json!({
                    "id": image.id,
                    "result": image.result,
                    "revised_prompt": image.revised_prompt,
                })
            })
            .collect::<Vec<_>>();
        let diagnostics = json!({
            "protocol": "responses",
            "terminal_status": "completed",
            "terminal_event": self.state.terminal_event,
            "end_turn": self.state.end_turn,
            "decoded_tool_calls": tool_calls.len(),
            "observed_tool_calls": observed_tool_calls,
            "replay_item_count": self.state.replay.items.len(),
            "terminal_output_count": self.state.terminal_output_items.len(),
        });
        Ok(ModelTurn {
            text: self.state.text,
            reasoning: self.state.reasoning,
            terminal: if tool_calls.is_empty() {
                if self.state.end_turn == Some(false) {
                    ProviderTerminal::Continue(ContinuationReason::ProviderRequested)
                } else {
                    ProviderTerminal::Stop
                }
            } else {
                ProviderTerminal::ToolCalls
            },
            tool_calls,
            usage: self.state.usage,
            opaque: json!({
                "protocol": "responses",
                "provider_diagnostics": diagnostics,
                "response_items": self.state.replay.items,
                "terminal_output": self.state.terminal_output_items,
                "generated_images": generated_images,
                "end_turn": self.state.end_turn,
                "incomplete_reason": self.state.incomplete_reason,
            }),
        })
    }
}

pub(super) struct FastResponsesDeltaEvent<'a> {
    pub event_type: &'a str,
    pub sequence_number: Option<u64>,
    pub item_id: Option<&'a str>,
    pub output_index: Option<u64>,
    pub content_index: u64,
    pub delta: Option<&'a str>,
}

impl ResponsesTurnAssembler {
    pub(super) fn apply_fast_delta(
        &mut self,
        event: FastResponsesDeltaEvent<'_>,
        sink: &dyn ModelEventSink,
    ) -> Result<(), ProviderError> {
        if let Some(sequence) = event.sequence_number {
            if !self.accept_sequence_number(sequence)? {
                return Ok(());
            }
        }
        let Some(delta) = event.delta else {
            return Ok(());
        };
        let allow = self.allow_cumulative_delta;
        match event.event_type {
            "response.output_text.delta" | "response.refusal.delta" => {
                if let Some(emitted) = self
                    .state
                    .output_parts
                    .entry_for_parts(
                        event.item_id,
                        event.output_index.unwrap_or(0),
                        event.content_index,
                    )
                    .push(delta, allow)
                {
                    self.state.text.push_str(emitted);
                    sink.on_text_delta(emitted);
                }
            }
            "response.reasoning_text.delta" => {
                if let Some(emitted) = self
                    .state
                    .reasoning_parts
                    .entry_for_parts(
                        event.item_id,
                        event.output_index.unwrap_or(0),
                        event.content_index,
                    )
                    .push(delta, allow)
                {
                    self.state.reasoning.push_str(emitted);
                    sink.on_reasoning_delta(emitted);
                }
            }
            "response.reasoning_summary_text.delta" => {
                let changed = self
                    .state
                    .last_summary_index
                    .is_some_and(|previous| previous != event.content_index);
                self.state.last_summary_index = Some(event.content_index);
                if self.state.seen_summary_parts == 0 {
                    self.state.seen_summary_parts = 1;
                }
                if changed {
                    sink.on_boundary(StreamContentBoundary::ReasoningPart);
                }
                if let Some(emitted) = self
                    .state
                    .reasoning_summary_parts
                    .entry_for_parts(
                        event.item_id,
                        event.output_index.unwrap_or(0),
                        event.content_index,
                    )
                    .push(delta, allow)
                {
                    self.state.reasoning.push_str(emitted);
                    sink.on_reasoning_delta(emitted);
                }
            }
            "response.function_call_arguments.delta" => {
                if let Some(index) = event.output_index {
                    self.state.tools.append_responses_arguments(index, delta);
                    if !delta.is_empty() {
                        sink.on_tool_call_delta(ToolCallDelta {
                            slot: index,
                            call_id: None,
                            name_delta: None,
                            arguments_delta: Some(delta),
                            is_snapshot: false,
                        });
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn accept_sequence_number(&mut self, sequence: u64) -> Result<bool, ProviderError> {
        match self.state.last_sequence_number {
            Some(previous) if sequence == previous => Ok(false),
            Some(previous) if sequence < previous => Err(ProviderError::message(format!(
                "Responses stream sequence_number {sequence} arrived after {previous}."
            ))),
            _ => {
                self.state.last_sequence_number = Some(sequence);
                Ok(true)
            }
        }
    }

    fn accept_event(&mut self, value: &Value) -> Result<bool, ProviderError> {
        if let Some(sequence) = value.get("sequence_number").and_then(Value::as_u64) {
            return self.accept_sequence_number(sequence);
        }
        if let Some(key) = event_key(value) {
            return Ok(self.state.seen_event_keys.insert(key));
        }
        Ok(true)
    }

    fn push_reasoning_summary(&mut self, value: &Value, delta: &str, sink: &dyn ModelEventSink) {
        let allow = self.allow_cumulative_delta;
        if let Some(delta) = self
            .state
            .reasoning_summary_parts
            .entry_for(value)
            .push(delta, allow)
        {
            self.state.reasoning.push_str(delta);
            sink.on_reasoning_delta(delta);
        }
    }

    fn complete_reasoning_summary(
        &mut self,
        value: &Value,
        text: &str,
        sink: &dyn ModelEventSink,
    ) -> Result<(), ProviderError> {
        if let Some(suffix) = self
            .state
            .reasoning_summary_parts
            .entry_for(value)
            .complete(text)?
        {
            self.state.reasoning.push_str(suffix);
            sink.on_reasoning_delta(suffix);
        }
        Ok(())
    }

    fn push_reasoning(&mut self, value: &Value, delta: &str, sink: &dyn ModelEventSink) {
        let allow = self.allow_cumulative_delta;
        if let Some(delta) = self
            .state
            .reasoning_parts
            .entry_for(value)
            .push(delta, allow)
        {
            self.state.reasoning.push_str(delta);
            sink.on_reasoning_delta(delta);
        }
    }

    fn complete_reasoning(
        &mut self,
        value: &Value,
        text: &str,
        sink: &dyn ModelEventSink,
    ) -> Result<(), ProviderError> {
        if let Some(suffix) = self.state.reasoning_parts.entry_for(value).complete(text)? {
            self.state.reasoning.push_str(suffix);
            sink.on_reasoning_delta(suffix);
        }
        Ok(())
    }

    fn push_output(&mut self, value: &Value, delta: &str, sink: &dyn ModelEventSink) {
        let allow = self.allow_cumulative_delta;
        if let Some(delta) = self.state.output_parts.entry_for(value).push(delta, allow) {
            self.state.text.push_str(delta);
            sink.on_text_delta(delta);
        }
    }

    fn complete_output(
        &mut self,
        value: &Value,
        text: &str,
        sink: &dyn ModelEventSink,
    ) -> Result<(), ProviderError> {
        if let Some(suffix) = self.state.output_parts.entry_for(value).complete(text)? {
            self.state.text.push_str(suffix);
            sink.on_text_delta(suffix);
        }
        Ok(())
    }

    fn record_completed_output_item(&mut self, index: usize, item: Value) {
        if let Some((_, existing)) = self
            .state
            .completed_output_items
            .iter_mut()
            .find(|(existing_index, _)| *existing_index == index)
        {
            *existing = item;
        } else {
            self.state.completed_output_items.push((index, item));
        }
    }

    fn apply_function_call_item(
        &mut self,
        index: usize,
        item: &Value,
        snapshot: bool,
        sink: &dyn ModelEventSink,
    ) {
        if item.get("type").and_then(Value::as_str) != Some("function_call") {
            return;
        }
        let call_id = item.get("call_id").and_then(Value::as_str);
        let name = item.get("name").and_then(Value::as_str);
        let arguments = item.get("arguments").and_then(Value::as_str);
        self.state
            .tools
            .upsert_responses_call(index as u64, call_id, name, arguments, snapshot);
        if call_id.is_some_and(|s| !s.is_empty())
            || name.is_some_and(|s| !s.is_empty())
            || arguments.is_some_and(|s| !s.is_empty())
        {
            sink.on_tool_call_delta(ToolCallDelta {
                slot: index as u64,
                call_id: call_id.filter(|s| !s.is_empty()),
                name_delta: name.filter(|s| !s.is_empty()),
                arguments_delta: arguments.filter(|s| !s.is_empty()),
                is_snapshot: snapshot,
            });
        }
    }

    fn apply_terminal_snapshot(
        &mut self,
        response: &Value,
        sink: &dyn ModelEventSink,
    ) -> Result<(), ProviderError> {
        let mut hydrated_output = false;
        let response_output = response.get("output").and_then(Value::as_array);
        if let Some(output) = response_output.filter(|items| !items.is_empty()) {
            self.state.terminal_output_items = output.clone();
        } else if !self.state.completed_output_items.is_empty() {
            // Some Responses endpoints emit `response.completed` with `"output": []`
            // even though every finalized item arrived via `response.output_item.done`.
            let mut sorted = self.state.completed_output_items.clone();
            sorted.sort_by_key(|(idx, _)| *idx);
            self.state.terminal_output_items = sorted.into_iter().map(|(_, item)| item).collect();
            hydrated_output = true;
        } else if let Some(output) = response_output {
            self.state.terminal_output_items = output.clone();
        }
        let complete_text = if hydrated_output
            && response
                .get("output_text")
                .and_then(Value::as_str)
                .is_none_or(str::is_empty)
        {
            extract_output_items_text(&self.state.terminal_output_items)
        } else {
            extract_responses_output_text(response)
        };
        match reconcile_terminal_text(&self.state.text, &complete_text, self.state.saw_output_done)
        {
            Ok(Some(suffix)) => {
                self.state.text.push_str(&suffix);
                sink.on_text_delta(&suffix);
            }
            Ok(None) => {}
            Err(message) => return Err(ProviderError::message(message)),
        }
        merge_snapshot_items(
            response,
            &mut self.state.tools,
            &mut self.state.replay,
            &mut self.state.artifacts,
        );
        Ok(())
    }
}

fn merge_snapshot_items(
    response: &Value,
    tools: &mut ToolCallAssembler,
    replay: &mut ReplayState,
    artifacts: &mut GeneratedArtifactState,
) {
    let Some(output) = response.get("output").and_then(Value::as_array) else {
        return;
    };
    for (index, item) in output.iter().enumerate() {
        artifacts.capture(item);
        match item.get("type").and_then(Value::as_str) {
            Some("reasoning" | "web_search_call") => replay.upsert(item),
            Some("function_call") => {
                tools.upsert_responses_call(
                    index as u64,
                    item.get("call_id").and_then(Value::as_str),
                    item.get("name").and_then(Value::as_str),
                    item.get("arguments").and_then(Value::as_str),
                    true,
                );
            }
            _ => {}
        }
    }
}

pub fn looks_like_responses_stream_value(value: &Value) -> bool {
    value
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|event_type| event_type == "error" || event_type.starts_with("response."))
        || value.get("output").and_then(Value::as_array).is_some()
        || value.get("object").and_then(Value::as_str) == Some("response")
}

fn event_key(value: &Value) -> Option<String> {
    let sequence = value
        .get("sequence_number")
        .or_else(|| value.get("event_id"))?;
    Some(sequence.to_string())
}

fn terminal_snapshot(value: &Value) -> Option<&Value> {
    if value.get("output").and_then(Value::as_array).is_some() {
        return Some(value);
    }
    match value.get("type").and_then(Value::as_str) {
        Some("response.completed" | "response.done" | "response.incomplete") => {
            value.get("response")
        }
        _ => None,
    }
}

fn terminal_status(value: &Value) -> Option<ResponsesTerminalStatus> {
    // Failed/incomplete payloads cannot be promoted by a success event label.
    let response = value.get("response").unwrap_or(value);
    match response.get("status").and_then(Value::as_str) {
        Some("incomplete") => return Some(ResponsesTerminalStatus::Incomplete),
        Some("failed" | "cancelled") => return Some(ResponsesTerminalStatus::Failed),
        _ => {}
    }
    match value.get("type").and_then(Value::as_str) {
        Some("response.completed" | "response.done") => {
            return Some(ResponsesTerminalStatus::Completed)
        }
        Some("response.incomplete") => return Some(ResponsesTerminalStatus::Incomplete),
        Some("response.failed" | "response.cancelled" | "error") => {
            return Some(ResponsesTerminalStatus::Failed)
        }
        _ => {}
    }

    let response = value.get("response").unwrap_or(value);
    if response.get("object").and_then(Value::as_str) != Some("response") {
        return None;
    }
    match response.get("status").and_then(Value::as_str) {
        Some("completed") => Some(ResponsesTerminalStatus::Completed),
        Some("incomplete") => Some(ResponsesTerminalStatus::Incomplete),
        Some("failed" | "cancelled") => Some(ResponsesTerminalStatus::Failed),
        _ => None,
    }
}

fn replay_item_key(item: &Value) -> Option<String> {
    let item_type = item.get("type").and_then(Value::as_str)?;
    let id = item
        .get("id")
        .or_else(|| item.get("call_id"))
        .and_then(Value::as_str)?;
    Some(format!("{item_type}:{id}"))
}

fn usage_from_responses(value: &Value) -> Option<Value> {
    if let Some(usage) = value
        .get("response")
        .and_then(|response| response.get("usage"))
        .filter(|usage| !usage.is_null())
    {
        return Some(usage.clone());
    }
    if value.get("usage").is_none()
        && value.get("response").is_none()
        && value
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|kind| kind.ends_with(".delta"))
    {
        return None;
    }
    usage_value(value)
}

fn extract_responses_output_text(value: &Value) -> String {
    if let Some(output_text) = value.get("output_text").and_then(Value::as_str) {
        return output_text.to_string();
    }

    value
        .get("output")
        .and_then(Value::as_array)
        .map(|items| extract_output_items_text(items))
        .unwrap_or_default()
}

fn extract_output_items_text(items: &[Value]) -> String {
    items
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
        .flat_map(|item| {
            item.get("content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        })
        .filter(|content| {
            matches!(
                content.get("type").and_then(Value::as_str),
                Some("output_text" | "refusal")
            )
        })
        .filter_map(|content| {
            content
                .get("text")
                .or_else(|| content.get("output_text"))
                .or_else(|| content.get("refusal"))
                .and_then(Value::as_str)
        })
        .collect::<Vec<_>>()
        .join("")
}
