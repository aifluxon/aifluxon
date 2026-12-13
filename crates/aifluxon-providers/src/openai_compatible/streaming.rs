use super::chat_completions::ChatCompletionsTurnAssembler;
use super::diagnostics::StreamDiagnostics;
use super::responses::{FastResponsesDeltaEvent, ResponsesTurnAssembler};
use super::{OpenAiApiMode, OpenAiWireResponse};
use crate::common::{IncrementalSseParser, SseEventRef};
use aifluxon_core::{ModelEventSink, ModelTurn, ProviderError};
use serde::de::{self, Deserialize, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::Value;
use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

pub fn decode_chat_response(
    response: &OpenAiWireResponse,
    sink: Arc<dyn ModelEventSink>,
) -> Result<ModelTurn, ProviderError> {
    decode_chat_response_with(response, sink, false)
}

pub fn decode_chat_response_with(
    response: &OpenAiWireResponse,
    sink: Arc<dyn ModelEventSink>,
    allow_cumulative_delta: bool,
) -> Result<ModelTurn, ProviderError> {
    feed_buffered(
        OpenAiApiMode::ChatCompletions,
        response,
        sink,
        allow_cumulative_delta,
    )
}

pub fn decode_responses_response(
    response: &OpenAiWireResponse,
    sink: Arc<dyn ModelEventSink>,
) -> Result<ModelTurn, ProviderError> {
    decode_responses_response_with(response, sink, false)
}

pub fn decode_responses_response_with(
    response: &OpenAiWireResponse,
    sink: Arc<dyn ModelEventSink>,
    allow_cumulative_delta: bool,
) -> Result<ModelTurn, ProviderError> {
    feed_buffered(
        OpenAiApiMode::Responses,
        response,
        sink,
        allow_cumulative_delta,
    )
}

pub(crate) fn feed_buffered(
    mode: OpenAiApiMode,
    response: &OpenAiWireResponse,
    sink: Arc<dyn ModelEventSink>,
    allow_cumulative_delta: bool,
) -> Result<ModelTurn, ProviderError> {
    let mut decoder =
        LiveStreamDecoder::new(mode, allow_cumulative_delta, response.content_type.clone());
    for chunk in &response.chunks {
        decoder.push(chunk, sink.as_ref())?;
        if decoder.is_complete() {
            break;
        }
    }
    decoder.finish(sink.as_ref())
}

pub struct LiveStreamDecoder {
    mode: OpenAiApiMode,
    content_type: Option<String>,
    parser: IncrementalSseParser,
    head: Vec<u8>,
    raw: Vec<u8>,
    sse: Option<bool>,
    chat: ChatCompletionsTurnAssembler,
    responses: ResponsesTurnAssembler,
    complete: bool,
    diagnostics: StreamDiagnostics,
}

impl LiveStreamDecoder {
    pub fn new(
        mode: OpenAiApiMode,
        allow_cumulative_delta: bool,
        content_type: Option<String>,
    ) -> Self {
        Self::with_diagnostics(
            mode,
            allow_cumulative_delta,
            content_type,
            StreamDiagnostics::new(mode),
        )
    }

    pub(super) fn with_diagnostics(
        mode: OpenAiApiMode,
        allow_cumulative_delta: bool,
        content_type: Option<String>,
        diagnostics: StreamDiagnostics,
    ) -> Self {
        Self {
            mode,
            content_type,
            parser: IncrementalSseParser::default(),
            head: Vec::new(),
            raw: Vec::new(),
            sse: None,
            chat: ChatCompletionsTurnAssembler::new(allow_cumulative_delta),
            responses: ResponsesTurnAssembler::new(allow_cumulative_delta),
            complete: false,
            diagnostics,
        }
    }

    pub(crate) fn with_deepseek_contract(mut self) -> Self {
        self.chat.use_deepseek_contract();
        self
    }

    pub fn with_gemini_contract(mut self) -> Self {
        self.chat.use_gemini_contract();
        self
    }

    pub fn is_complete(&self) -> bool {
        self.complete
    }

    pub fn push(
        &mut self,
        chunk: &[u8],
        sink: &dyn ModelEventSink,
    ) -> Result<usize, ProviderError> {
        self.diagnostics.chunk(chunk.len());
        let result = self.push_chunk(chunk, sink);
        self.diagnostics.decoded_complete(self.complete);
        if let Err(error) = &result {
            self.diagnostics.fail(error);
        }
        result
    }

    pub(super) fn record_failure(&mut self, error: &ProviderError) {
        self.diagnostics.fail(error);
    }

    fn push_chunk(
        &mut self,
        chunk: &[u8],
        sink: &dyn ModelEventSink,
    ) -> Result<usize, ProviderError> {
        if self.sse == Some(false) {
            self.raw.extend_from_slice(chunk);
            return Ok(0);
        }
        if self.sse.is_none() {
            self.head.extend_from_slice(chunk);
            match detect_sse(&self.content_type, &self.head) {
                None => return Ok(0),
                Some(false) => {
                    self.sse = Some(false);
                    self.raw.append(&mut self.head);
                    return Ok(0);
                }
                Some(true) => {
                    self.sse = Some(true);
                    let head = std::mem::take(&mut self.head);
                    return self.push_sse(&head, sink);
                }
            }
        }
        self.push_sse(chunk, sink)
    }

    fn push_sse(
        &mut self,
        chunk: &[u8],
        sink: &dyn ModelEventSink,
    ) -> Result<usize, ProviderError> {
        let mut applied = 0usize;
        let mode = self.mode;
        let chat = &mut self.chat;
        let responses = &mut self.responses;
        let complete = &mut self.complete;
        let diagnostics = &mut self.diagnostics;
        self.parser.push_with(chunk, |event| {
            if *complete {
                return Ok(());
            }
            if event.is_done() {
                diagnostics.done();
                *complete = true;
                return Ok(());
            }
            if event.data.trim().is_empty() {
                return Ok(());
            }
            if apply_sse_event_ref(mode, chat, responses, complete, diagnostics, event, sink)? {
                applied += 1;
            }
            Ok(())
        })?;
        Ok(applied)
    }

    pub fn finish(mut self, sink: &dyn ModelEventSink) -> Result<ModelTurn, ProviderError> {
        if self.sse.is_none() {
            match detect_sse(&self.content_type, &self.head) {
                Some(false) | None => {
                    self.sse = Some(false);
                    self.raw.append(&mut self.head);
                }
                Some(true) => {
                    self.sse = Some(true);
                    let head = std::mem::take(&mut self.head);
                    self.push_sse(&head, sink)?;
                }
            }
        }
        if self.sse == Some(true) {
            // An unterminated SSE tail is truncation, never an executable tool call.
            if !self.complete {
                self.diagnostics.fail(&ProviderError::new(
                    aifluxon_core::ProviderErrorCode::StreamClosed,
                    "PROVIDER_STREAM_CLOSED:",
                ));
                return Err(ProviderError::new(
                    aifluxon_core::ProviderErrorCode::StreamClosed,
                    "PROVIDER_STREAM_CLOSED: Stream ended before its terminal event.",
                ));
            }
            self.chat.flush_content(sink);
            return self.finish_turn();
        }
        if self.raw.is_empty() {
            self.diagnostics.fail(&ProviderError::new(
                aifluxon_core::ProviderErrorCode::EmptyResponse,
                "PROVIDER_EMPTY_RESPONSE:",
            ));
            return Err(ProviderError::new(
                aifluxon_core::ProviderErrorCode::EmptyResponse,
                "PROVIDER_EMPTY_RESPONSE: Provider returned an empty body.",
            ));
        }
        let value = serde_json::from_slice::<Value>(&self.raw).map_err(|_| {
            let error = ProviderError::new(
                aifluxon_core::ProviderErrorCode::MalformedResponse,
                "PROVIDER_MALFORMED_RESPONSE: Provider returned invalid JSON.",
            );
            self.diagnostics.fail(&error);
            error
        })?;
        self.diagnostics.observe(&value);
        if value.get("error").is_some_and(|error| !error.is_null()) {
            let error = classify_stream_error(&value, false);
            self.diagnostics.fail(&error);
            return Err(error);
        }
        match self.mode {
            OpenAiApiMode::ChatCompletions => self.chat.apply_value(&value, sink),
            OpenAiApiMode::Responses => self
                .responses
                .apply_value(&value, sink)
                .inspect_err(|error| self.diagnostics.fail(error))?,
        }
        self.chat.flush_content(sink);
        self.finish_turn()
    }

    fn finish_turn(mut self) -> Result<ModelTurn, ProviderError> {
        let result = (|| {
            let turn = match self.mode {
                OpenAiApiMode::ChatCompletions => self.chat.finish_checked()?,
                OpenAiApiMode::Responses => self.responses.finish_checked()?,
            };
            super::reliability::validate_turn(&turn)?;
            Ok(turn)
        })();
        self.diagnostics.finish(&result);
        result
    }
}

fn apply_sse_event_ref(
    mode: OpenAiApiMode,
    chat: &mut ChatCompletionsTurnAssembler,
    responses: &mut ResponsesTurnAssembler,
    complete: &mut bool,
    diagnostics: &mut StreamDiagnostics,
    event: SseEventRef<'_>,
    sink: &dyn ModelEventSink,
) -> Result<bool, ProviderError> {
    if !diagnostics.is_enabled() && event.event != Some("error") {
        match mode {
            OpenAiApiMode::ChatCompletions if !chat.has_gemini_contract() => {
                if let Ok(fast) = serde_json::from_str::<FastChatChunk<'_>>(event.data) {
                    if !fast.fallback {
                        if let Some(choice) = fast.choice {
                            chat.apply_fast_delta(
                                choice.finish_reason.as_deref(),
                                choice.content.as_deref(),
                                choice
                                    .reasoning_content
                                    .as_deref()
                                    .or(choice.reasoning.as_deref()),
                                sink,
                            );
                        }
                        return Ok(true);
                    }
                }
            }
            OpenAiApiMode::Responses => {
                if let Ok(fast) = serde_json::from_str::<FastResponsesDelta<'_>>(event.data) {
                    if !fast.fallback {
                        if let Some(event_type) = fast.event_type.as_deref() {
                            responses.apply_fast_delta(
                                FastResponsesDeltaEvent {
                                    event_type,
                                    sequence_number: fast.sequence_number,
                                    item_id: fast.item_id.as_deref(),
                                    output_index: fast.output_index,
                                    content_index: fast
                                        .summary_index
                                        .or(fast.content_index)
                                        .unwrap_or(0),
                                    delta: fast.delta.as_deref(),
                                },
                                sink,
                            )?;
                            return Ok(true);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let value: Value = serde_json::from_str(event.data).map_err(|_| {
        ProviderError::new(
            aifluxon_core::ProviderErrorCode::MalformedResponse,
            "PROVIDER_MALFORMED_RESPONSE: Invalid JSON in a stream event.",
        )
    })?;
    diagnostics.observe(&value);
    if value.get("error").is_some_and(|error| !error.is_null()) || event.event == Some("error") {
        let error = classify_stream_error(&value, true);
        diagnostics.fail(&error);
        return Err(error);
    }
    match mode {
        OpenAiApiMode::ChatCompletions => chat.apply_value(&value, sink),
        OpenAiApiMode::Responses => {
            responses.apply_value(&value, sink)?;
            *complete = matches!(
                value.get("type").and_then(Value::as_str),
                Some(
                    "response.completed"
                        | "response.done"
                        | "response.incomplete"
                        | "response.failed"
                        | "response.cancelled"
                )
            );
        }
    }
    Ok(true)
}

/// Extracts strictly safe machine identifiers (`code`, `type`, `param`) from an
/// upstream error event without ever echoing free-form prose or secrets, and
/// classifies transient stream errors so callers can retry or diagnose cleanly.
pub(super) fn classify_stream_error(value: &Value, is_sse: bool) -> ProviderError {
    use aifluxon_core::{sanitize_error_identifier, ProviderErrorCode};

    let err_obj = value
        .pointer("/response/error")
        .or_else(|| value.get("error"))
        .filter(|entry| entry.is_object());
    let raw_code = err_obj
        .and_then(|obj| obj.get("code").and_then(Value::as_str))
        .or_else(|| value.get("error").and_then(Value::as_str))
        .or_else(|| value.get("code").and_then(Value::as_str));
    let raw_type = err_obj
        .and_then(|obj| obj.get("type").and_then(Value::as_str))
        .or_else(|| {
            value
                .get("type")
                .and_then(Value::as_str)
                .filter(|t| !matches!(*t, "error" | "response.failed" | "response.cancelled"))
        });
    let raw_param = err_obj
        .and_then(|obj| obj.get("param").and_then(Value::as_str))
        .or_else(|| value.get("param").and_then(Value::as_str));

    let upstream_code = raw_code.and_then(|s| sanitize_error_identifier(s, 96));
    let upstream_type = raw_type.and_then(|s| sanitize_error_identifier(s, 96));
    let upstream_param = raw_param.and_then(|s| sanitize_error_identifier(s, 96));

    let lower_code = upstream_code
        .as_deref()
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let lower_type = upstream_type
        .as_deref()
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let event_type = value
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default();

    let code = if event_type == "response.cancelled" || lower_code == "cancelled" {
        ProviderErrorCode::Cancelled
    } else if lower_code == "insufficient_quota"
        || lower_code.contains("usage_limit_exceeded")
        || lower_code == "quota_exceeded"
        || lower_code == "billing_hard_limit_reached"
        || lower_type == "insufficient_quota"
    {
        ProviderErrorCode::FinishError
    } else if matches!(
        lower_code.as_str(),
        "rate_limit_exceeded"
            | "too_many_requests"
            | "rate_limited"
            | "rpm_limit_exceeded"
            | "tpm_limit_exceeded"
    ) || lower_type == "rate_limit_error"
    {
        ProviderErrorCode::RateLimited
    } else if lower_code == "insufficient_system_resource" {
        ProviderErrorCode::ResourceUnavailable
    } else if matches!(
        lower_code.as_str(),
        "server_error"
            | "internal_error"
            | "internal_server_error"
            | "overloaded"
            | "overloaded_error"
            | "engine_overloaded"
            | "model_overloaded"
            | "service_unavailable"
            | "bad_gateway"
            | "gateway_timeout"
            | "upstream_error"
            | "upstream_timeout"
            | "timeout"
            | "request_timeout"
    ) || matches!(
        lower_type.as_str(),
        "server_error" | "overloaded_error" | "api_error"
    ) {
        ProviderErrorCode::TransientHttp
    } else {
        ProviderErrorCode::FinishError
    };

    let mut details = Vec::new();
    if let Some(ref c) = upstream_code {
        details.push(format!("code: {c}"));
    }
    if let Some(ref t) = upstream_type {
        if upstream_code.as_deref() != Some(t.as_str()) {
            details.push(format!("type: {t}"));
        }
    }
    if let Some(ref p) = upstream_param {
        details.push(format!("param: {p}"));
    }
    let base = if is_sse {
        "Provider returned a stream error"
    } else {
        "Provider returned a response error"
    };
    let message = if details.is_empty() {
        format!("{}: {base}.", code.as_str())
    } else {
        format!("{}: {base} ({}).", code.as_str(), details.join(", "))
    };

    ProviderError::new(code, message)
        .with_upstream_code(upstream_code)
        .with_upstream_type(upstream_type)
        .with_upstream_param(upstream_param)
}

struct BorrowedStr<'de>(Cow<'de, str>);

impl<'de> Deserialize<'de> for BorrowedStr<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StrVisitor;
        impl<'de> Visitor<'de> for StrVisitor {
            type Value = BorrowedStr<'de>;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a string")
            }
            fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Borrowed(v)))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Owned(v.to_owned())))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(BorrowedStr(Cow::Owned(v)))
            }
        }
        deserializer.deserialize_str(StrVisitor)
    }
}

#[derive(Default)]
struct FastChatDelta<'de> {
    content: Option<Cow<'de, str>>,
    reasoning_content: Option<Cow<'de, str>>,
    reasoning: Option<Cow<'de, str>>,
    fallback: bool,
}

impl<'de> Deserialize<'de> for FastChatDelta<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct DeltaVisitor;
        impl<'de> Visitor<'de> for DeltaVisitor {
            type Value = FastChatDelta<'de>;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a chat delta object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = FastChatDelta::default();
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.0.as_ref() {
                        "content" => {
                            out.content =
                                map.next_value::<Option<BorrowedStr<'de>>>()?.map(|s| s.0);
                        }
                        "reasoning_content" => {
                            out.reasoning_content =
                                map.next_value::<Option<BorrowedStr<'de>>>()?.map(|s| s.0);
                        }
                        "reasoning" => {
                            out.reasoning =
                                map.next_value::<Option<BorrowedStr<'de>>>()?.map(|s| s.0);
                        }
                        "tool_calls" | "extra_content" | "refusal" => {
                            if map.next_value::<Option<IgnoredAny>>()?.is_some() {
                                out.fallback = true;
                            }
                        }
                        _ => {
                            let _: IgnoredAny = map.next_value()?;
                        }
                    }
                }
                Ok(out)
            }
        }
        deserializer.deserialize_map(DeltaVisitor)
    }
}

#[derive(Default)]
struct FastChatChoice<'de> {
    finish_reason: Option<Cow<'de, str>>,
    content: Option<Cow<'de, str>>,
    reasoning_content: Option<Cow<'de, str>>,
    reasoning: Option<Cow<'de, str>>,
    fallback: bool,
}

impl<'de> Deserialize<'de> for FastChatChoice<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ChoiceVisitor;
        impl<'de> Visitor<'de> for ChoiceVisitor {
            type Value = FastChatChoice<'de>;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a chat choice object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = FastChatChoice::default();
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.0.as_ref() {
                        "index" | "logprobs" | "native_finish_reason" => {
                            let _: IgnoredAny = map.next_value()?;
                        }
                        "finish_reason" => {
                            out.finish_reason =
                                map.next_value::<Option<BorrowedStr<'de>>>()?.map(|s| s.0);
                        }
                        "delta" => {
                            if let Some(delta) = map.next_value::<Option<FastChatDelta<'de>>>()? {
                                out.content = delta.content;
                                out.reasoning_content = delta.reasoning_content;
                                out.reasoning = delta.reasoning;
                                out.fallback |= delta.fallback;
                            }
                        }
                        _ => {
                            let _: IgnoredAny = map.next_value()?;
                            out.fallback = true;
                        }
                    }
                }
                Ok(out)
            }
        }
        deserializer.deserialize_map(ChoiceVisitor)
    }
}

#[derive(Default)]
struct FastChatChoices<'de> {
    first: Option<FastChatChoice<'de>>,
    fallback: bool,
}

impl<'de> Deserialize<'de> for FastChatChoices<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ChoicesVisitor;
        impl<'de> Visitor<'de> for ChoicesVisitor {
            type Value = FastChatChoices<'de>;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a choices array")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = FastChatChoices::default();
                if let Some(first) = seq.next_element::<FastChatChoice<'de>>()? {
                    out.fallback |= first.fallback;
                    out.first = Some(first);
                }
                while seq.next_element::<IgnoredAny>()?.is_some() {
                    out.fallback = true;
                }
                Ok(out)
            }
        }
        deserializer.deserialize_seq(ChoicesVisitor)
    }
}

#[derive(Default)]
struct FastChatChunk<'de> {
    choice: Option<FastChatChoice<'de>>,
    fallback: bool,
}

impl<'de> Deserialize<'de> for FastChatChunk<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ChunkVisitor;
        impl<'de> Visitor<'de> for ChunkVisitor {
            type Value = FastChatChunk<'de>;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a chat chunk object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = FastChatChunk::default();
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.0.as_ref() {
                        "id" | "object" | "created" | "model" | "system_fingerprint"
                        | "service_tier" => {
                            let _: IgnoredAny = map.next_value()?;
                        }
                        "usage" | "error" => {
                            if map.next_value::<Option<IgnoredAny>>()?.is_some() {
                                out.fallback = true;
                            }
                        }
                        "choices" => {
                            if let Some(choices) =
                                map.next_value::<Option<FastChatChoices<'de>>>()?
                            {
                                out.fallback |= choices.fallback;
                                out.choice = choices.first;
                            }
                        }
                        _ => {
                            let _: IgnoredAny = map.next_value()?;
                            out.fallback = true;
                        }
                    }
                }
                Ok(out)
            }
        }
        deserializer.deserialize_map(ChunkVisitor)
    }
}

#[derive(Default)]
struct FastResponsesDelta<'de> {
    event_type: Option<Cow<'de, str>>,
    sequence_number: Option<u64>,
    item_id: Option<Cow<'de, str>>,
    output_index: Option<u64>,
    content_index: Option<u64>,
    summary_index: Option<u64>,
    delta: Option<Cow<'de, str>>,
    fallback: bool,
}

impl<'de> Deserialize<'de> for FastResponsesDelta<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ResponsesVisitor;
        impl<'de> Visitor<'de> for ResponsesVisitor {
            type Value = FastResponsesDelta<'de>;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a responses delta object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = FastResponsesDelta::default();
                while let Some(key) = map.next_key::<BorrowedStr<'de>>()? {
                    match key.0.as_ref() {
                        "type" => {
                            let value = map.next_value::<Option<BorrowedStr<'de>>>()?.map(|s| s.0);
                            if !matches!(
                                value.as_deref(),
                                Some(
                                    "response.output_text.delta"
                                        | "response.refusal.delta"
                                        | "response.reasoning_text.delta"
                                        | "response.reasoning_summary_text.delta"
                                        | "response.function_call_arguments.delta"
                                )
                            ) {
                                out.fallback = true;
                            }
                            out.event_type = value;
                        }
                        "sequence_number" => {
                            out.sequence_number = map.next_value()?;
                        }
                        "item_id" => {
                            out.item_id =
                                map.next_value::<Option<BorrowedStr<'de>>>()?.map(|s| s.0);
                        }
                        "output_index" => {
                            out.output_index = map.next_value()?;
                        }
                        "content_index" => {
                            out.content_index = map.next_value()?;
                        }
                        "summary_index" => {
                            out.summary_index = map.next_value()?;
                        }
                        "delta" => {
                            out.delta = map.next_value::<Option<BorrowedStr<'de>>>()?.map(|s| s.0);
                        }
                        "logprobs" | "obfuscation" => {
                            let _: IgnoredAny = map.next_value()?;
                        }
                        "usage" | "error" => {
                            if map.next_value::<Option<IgnoredAny>>()?.is_some() {
                                out.fallback = true;
                            }
                        }
                        _ => {
                            let _: IgnoredAny = map.next_value()?;
                            out.fallback = true;
                        }
                    }
                }
                Ok(out)
            }
        }
        deserializer.deserialize_map(ResponsesVisitor)
    }
}

fn contains_ascii_ignore_case(haystack: &str, needle: &[u8]) -> bool {
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|window| window.eq_ignore_ascii_case(needle))
}

fn detect_sse(content_type: &Option<String>, bytes: &[u8]) -> Option<bool> {
    if content_type
        .as_deref()
        .is_some_and(|value| contains_ascii_ignore_case(value, b"text/event-stream"))
    {
        return Some(true);
    }
    let mut slice = bytes;
    if slice.starts_with(&[0xEF, 0xBB, 0xBF]) {
        slice = &slice[3..];
    } else if !slice.is_empty() && slice.len() < 3 && [0xEF, 0xBB, 0xBF].starts_with(slice) {
        return None;
    }
    let start_idx = slice.iter().position(|byte| !byte.is_ascii_whitespace())?;
    let start = &slice[start_idx..];
    if start[0] == b'{' || start[0] == b'[' {
        return Some(false);
    }
    const SSE_PREFIXES: &[&[u8]] = &[b":", b"data:", b"event:", b"id:", b"retry:"];
    if SSE_PREFIXES.iter().any(|prefix| start.starts_with(prefix)) {
        return Some(true);
    }
    if SSE_PREFIXES.iter().any(|prefix| prefix.starts_with(start)) {
        return None;
    }
    Some(false)
}

#[cfg(test)]
mod live_tests {
    use super::*;
    use aifluxon_core::ModelEventSink;
    use std::sync::Mutex;

    #[derive(Default)]
    struct RecordingSink(Mutex<Vec<String>>);

    impl ModelEventSink for RecordingSink {
        fn on_text_delta(&self, delta: &str) {
            self.0.lock().unwrap().push(delta.to_string());
        }
    }

    #[test]
    fn chat_deltas_are_emitted_as_each_sse_chunk_arrives() {
        let sink = Arc::new(RecordingSink::default());
        let mut decoder = LiveStreamDecoder::new(
            OpenAiApiMode::ChatCompletions,
            false,
            Some("text/event-stream".to_string()),
        );
        decoder
            .push(
                br#"data: {"choices":[{"delta":{"content":"Hel"}}]}"#,
                sink.as_ref(),
            )
            .unwrap();
        decoder.push(b"\n\n", sink.as_ref()).unwrap();
        assert_eq!(*sink.0.lock().unwrap(), vec!["Hel".to_string()]);
        decoder
            .push(
                br#"data: {"choices":[{"delta":{"content":"lo"}}]}"#,
                sink.as_ref(),
            )
            .unwrap();
        decoder.push(b"\n\n", sink.as_ref()).unwrap();
        assert_eq!(
            *sink.0.lock().unwrap(),
            vec!["Hel".to_string(), "lo".to_string()]
        );
        decoder.push(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", sink.as_ref()).unwrap();
        let turn = decoder.finish(sink.as_ref()).unwrap();
        assert_eq!(turn.text, "Hello");
    }

    #[test]
    fn reasoning_deltas_are_emitted_before_visible_text() {
        let sink = Arc::new(RecordingSink::default());
        let mut decoder = LiveStreamDecoder::new(
            OpenAiApiMode::ChatCompletions,
            false,
            Some("text/event-stream".to_string()),
        );
        let reasoning = concat!(
            r#"data: {"choices":[{"delta":{"reasoning_content":"plan"}}]}"#,
            "\n\n"
        );
        decoder.push(reasoning.as_bytes(), sink.as_ref()).unwrap();
        assert!(sink.0.lock().unwrap().is_empty());
        let text = concat!(
            r#"data: {"choices":[{"delta":{"content":"answer"}}]}"#,
            "\n\n"
        );
        decoder.push(text.as_bytes(), sink.as_ref()).unwrap();
        assert_eq!(*sink.0.lock().unwrap(), vec!["answer".to_string()]);
        decoder.push(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", sink.as_ref()).unwrap();
        let turn = decoder.finish(sink.as_ref()).unwrap();
        assert_eq!(turn.reasoning, "plan");
        assert_eq!(turn.text, "answer");
        assert_eq!(turn.opaque["reasoning_content"], "plan");
    }

    #[test]
    fn fast_path_handles_escaped_strings_and_falls_back_for_usage_and_errors() {
        let sink = Arc::new(RecordingSink::default());
        let mut decoder = LiveStreamDecoder::new(
            OpenAiApiMode::ChatCompletions,
            false,
            Some("text/event-stream".to_string()),
        );
        let payload = concat!(
            "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\\\"b\\nc\"},\"finish_reason\":null}],\"usage\":null}\n\n",
            "data: {\"id\":\"2\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"total_tokens\":9}}\n\n",
            "data: [DONE]\n\n"
        );
        decoder.push(payload.as_bytes(), sink.as_ref()).unwrap();
        let turn = decoder.finish(sink.as_ref()).unwrap();
        assert_eq!(turn.text, "a\"b\nc");
        assert_eq!(turn.usage.as_ref().unwrap()["total_tokens"], 9);

        let mut err_decoder = LiveStreamDecoder::new(
            OpenAiApiMode::ChatCompletions,
            false,
            Some("text/event-stream".to_string()),
        );
        let err = err_decoder
            .push(
                b"data: {\"error\":{\"message\":\"boom\"}}\n\n",
                sink.as_ref(),
            )
            .unwrap_err();
        assert_eq!(err.code, aifluxon_core::ProviderErrorCode::FinishError);
    }
}
