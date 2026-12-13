mod chat_completions;
mod decorate;
#[cfg(test)]
mod deepseek_tests;
mod diagnostics;
#[cfg(test)]
mod family_tests;
#[cfg(test)]
mod gemini_tests;
mod reliability;
#[cfg(test)]
mod reliability_tests;
mod responses;
mod streaming;
pub mod tools;
#[cfg(test)]
mod turn_engine_tests;

use aifluxon_auth::{CredentialSource, StaticBearerCredential};
use aifluxon_core::{
    ContentPart, MessageRole, ModelEventSink, ModelProvider, ModelTurn, ModelTurnRequest,
    ProviderCapabilities, ProviderError, ProviderId,
};
use futures_util::{Stream, StreamExt};
use serde_json::Value;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::Duration;
use streaming::LiveStreamDecoder;
use tracing::Instrument;

pub use chat_completions::{build_chat_completions_body, ChatCompletionsTurnAssembler};
pub use decorate::effective_api_mode;
pub use responses::{
    build_responses_body, build_responses_body_with_options, ResponsesTurnAssembler,
};
pub use streaming::{
    decode_chat_response, decode_chat_response_with, decode_responses_response,
    decode_responses_response_with, LiveStreamDecoder as OpenAiStreamDecoder,
};
pub use tools::descriptor_to_openai_tool;

/// Typed context passed to [`OpenAiWireHook::before_send`] right before a wire
/// request is handed to [`OpenAiTransport`].
pub struct WireRequestContext<'a> {
    pub model_request: &'a ModelTurnRequest,
    pub api_mode: OpenAiApiMode,
    pub family: ApiFamily,
}

/// First-class per-request wire middleware hook for modifying outbound headers,
/// URL, or JSON body with full typed access to [`ModelTurnRequest`].
pub trait OpenAiWireHook: Send + Sync {
    fn before_send(
        &self,
        _ctx: &WireRequestContext<'_>,
        _wire: &mut OpenAiWireRequest,
    ) -> Result<(), ProviderError> {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OpenAiApiMode {
    ChatCompletions,
    Responses,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ApiFamily {
    OpenAi,
    DeepSeek,
    Qwen,
    Kimi,
    Gemini,
    Codex,
    Custom,
}

impl ApiFamily {
    pub fn from_provider_id(id: &str) -> Self {
        match id.trim().to_ascii_lowercase().as_str() {
            "openai" => Self::OpenAi,
            "deepseek" => Self::DeepSeek,
            "qwen" => Self::Qwen,
            "kimi" => Self::Kimi,
            "gemini" => Self::Gemini,
            "codex" => Self::Codex,
            _ => Self::Custom,
        }
    }
}

#[derive(Clone)]
pub struct OpenAiCompatibleConfig {
    pub http_client_tuning: crate::common::HttpClientTuning,
    pub provider_id: ProviderId,
    pub base_url: String,
    pub credential_source: Arc<dyn CredentialSource>,
    pub api_mode: OpenAiApiMode,
    pub allow_cumulative_delta: bool,
    pub family: ApiFamily,
    pub retry_without_tools_on_tool_mode_error: bool,
    pub send_tool_choice_auto: bool,
    pub parallel_tool_calls: bool,
    pub include_stream_usage: bool,
    pub chatgpt_account_id: Option<String>,
    /// When `true` in Responses API mode, leading static system instructions are
    /// promoted into `input[0]` (`role: "developer"`) so top-level `instructions`
    /// only carries per-turn `ephemeral_instructions`, maximizing prefix caching.
    pub promote_static_instructions_to_developer: bool,
    /// First-class wire hooks executed in order before every `OpenAiTransport::stream` call.
    pub wire_hooks: Vec<Arc<dyn OpenAiWireHook>>,
}

impl std::fmt::Debug for OpenAiCompatibleConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiCompatibleConfig")
            .field("http_client_tuning", &self.http_client_tuning)
            .field("provider_id", &self.provider_id)
            .field("base_url", &self.base_url)
            .field("credential_source", &"CredentialSource([redacted])")
            .field("api_mode", &self.api_mode)
            .field("allow_cumulative_delta", &self.allow_cumulative_delta)
            .field("family", &self.family)
            .field(
                "retry_without_tools_on_tool_mode_error",
                &self.retry_without_tools_on_tool_mode_error,
            )
            .field("send_tool_choice_auto", &self.send_tool_choice_auto)
            .field("parallel_tool_calls", &self.parallel_tool_calls)
            .field("include_stream_usage", &self.include_stream_usage)
            .field("chatgpt_account_id", &self.chatgpt_account_id)
            .field(
                "promote_static_instructions_to_developer",
                &self.promote_static_instructions_to_developer,
            )
            .field("wire_hook_count", &self.wire_hooks.len())
            .finish()
    }
}

impl OpenAiCompatibleConfig {
    pub fn new(
        provider_id: impl Into<ProviderId>,
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        api_mode: OpenAiApiMode,
        allow_cumulative_delta: bool,
    ) -> Self {
        Self::with_credential(
            provider_id,
            base_url,
            Arc::new(StaticBearerCredential::new(api_key.into())),
            api_mode,
            allow_cumulative_delta,
        )
    }

    pub fn with_credential(
        provider_id: impl Into<ProviderId>,
        base_url: impl Into<String>,
        credential_source: Arc<dyn CredentialSource>,
        api_mode: OpenAiApiMode,
        allow_cumulative_delta: bool,
    ) -> Self {
        let provider_id = provider_id.into();
        let family = ApiFamily::from_provider_id(provider_id.as_str());
        Self {
            http_client_tuning: crate::common::HttpClientTuning::default(),
            family,
            send_tool_choice_auto: family != ApiFamily::DeepSeek,
            parallel_tool_calls: !matches!(family, ApiFamily::DeepSeek | ApiFamily::Gemini),
            include_stream_usage: true,
            retry_without_tools_on_tool_mode_error: false,
            provider_id,
            base_url: base_url.into(),
            credential_source,
            api_mode,
            allow_cumulative_delta,
            chatgpt_account_id: None,
            promote_static_instructions_to_developer: false,
            wire_hooks: Vec::new(),
        }
    }

    pub fn with_wire_hook(mut self, hook: Arc<dyn OpenAiWireHook>) -> Self {
        self.wire_hooks.push(hook);
        self
    }

    pub fn with_promote_static_instructions_to_developer(mut self, enabled: bool) -> Self {
        self.promote_static_instructions_to_developer = enabled;
        self
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenAiWireRequest {
    pub url: String,
    pub api_key: String,
    pub extra_headers: Vec<(String, String)>,
    pub body: serde_json::Value,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenAiWireResponse {
    pub status: u16,
    pub content_type: Option<String>,
    pub chunks: Vec<Vec<u8>>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenAiStreamHead {
    pub retry_after: Option<Duration>,
    pub status: u16,
    pub content_type: Option<String>,
    pub request_id: Option<String>,
}

impl OpenAiStreamHead {
    pub fn new(status: u16) -> Self {
        Self {
            retry_after: None,
            status,
            content_type: None,
            request_id: None,
        }
    }
}

pub type OpenAiBodyStream = Pin<Box<dyn Stream<Item = Result<Vec<u8>, ProviderError>> + Send>>;

#[async_trait::async_trait]
pub trait OpenAiTransport: Send + Sync {
    async fn execute(
        &self,
        request: OpenAiWireRequest,
    ) -> Result<OpenAiWireResponse, ProviderError>;

    async fn stream(
        &self,
        request: OpenAiWireRequest,
    ) -> Result<(OpenAiStreamHead, OpenAiBodyStream), ProviderError> {
        Ok(buffered_body_stream(self.execute(request).await?))
    }
}

fn buffered_body_stream(response: OpenAiWireResponse) -> (OpenAiStreamHead, OpenAiBodyStream) {
    let head = OpenAiStreamHead {
        retry_after: None,
        status: response.status,
        content_type: response.content_type,
        request_id: None,
    };
    let body = Box::pin(futures_util::stream::iter(
        response.chunks.into_iter().map(Ok),
    ));
    (head, body)
}

fn extract_request_id(headers: &reqwest::header::HeaderMap) -> Option<String> {
    for name in ["x-request-id", "request-id", "openai-request-id"] {
        if let Some(raw) = headers.get(name).and_then(|value| value.to_str().ok()) {
            if let Some(id) = aifluxon_core::sanitize_error_identifier(raw, 128) {
                return Some(id);
            }
        }
    }
    None
}

fn log_reqwest_transport_failure(
    error: &reqwest::Error,
    api_key: &str,
    phase: &'static str,
    code: aifluxon_core::ProviderErrorCode,
) {
    if !tracing::enabled!(tracing::Level::WARN) {
        return;
    }
    use std::error::Error as StdError;
    let mut chain = error.to_string();
    let mut source = error.source();
    for _ in 0..8 {
        let Some(cause) = source else { break };
        chain.push_str(": ");
        chain.push_str(&cause.to_string());
        source = cause.source();
    }
    let sanitized = crate::common::sanitize_provider_error(chain, &[api_key]);
    tracing::warn!(
        category = "agent",
        component = "agent.provider",
        event_code = "PROVIDER_TRANSPORT_FAILED",
        outcome = "failed",
        phase,
        failure_kind = code.as_str(),
        timeout = error.is_timeout(),
        connect = error.is_connect(),
        detail = sanitized.as_str(),
        "Provider HTTP transport error"
    );
}

async fn collect_openai_stream(
    (head, mut body): (OpenAiStreamHead, OpenAiBodyStream),
) -> Result<OpenAiWireResponse, ProviderError> {
    let mut chunks = Vec::new();
    while let Some(chunk) = body.next().await {
        chunks.push(chunk?);
    }
    Ok(OpenAiWireResponse {
        status: head.status,
        content_type: head.content_type,
        chunks,
    })
}

async fn send_openai_reqwest(
    client: &reqwest::Client,
    request: &OpenAiWireRequest,
    retry_policy: Option<crate::common::HttpRetryPolicy>,
) -> Result<reqwest::Response, ProviderError> {
    // Credentials remain strictly per-request; the instance pool has no authorization headers.
    let mut builder = client
        .post(&request.url)
        .bearer_auth(&request.api_key)
        .header(reqwest::header::ACCEPT_ENCODING, "identity");
    for (name, value) in &request.extra_headers {
        builder = builder.header(name.as_str(), value.as_str());
    }
    let builder = builder.json(&request.body);
    if let Some(policy) = retry_policy {
        return crate::common::send_http_request_structured(
            "Provider generation",
            builder,
            &[&request.api_key],
            policy,
        )
        .await;
    }
    builder.send().await.map_err(|error| {
        let code = if crate::common::is_transient_reqwest_error(&error) {
            aifluxon_core::ProviderErrorCode::TransientTransport
        } else {
            aifluxon_core::ProviderErrorCode::Transport
        };
        let redacted = error.without_url();
        log_reqwest_transport_failure(&redacted, &request.api_key, "request", code);
        ProviderError::new(
            code,
            format!("{}: Provider request could not be sent.", code.as_str()),
        )
    })
}

#[derive(Default)]
pub struct ReqwestOpenAiTransport {
    tuning: crate::common::HttpClientTuning,
    client: OnceLock<Result<reqwest::Client, String>>,
}

impl ReqwestOpenAiTransport {
    pub fn new(tuning: crate::common::HttpClientTuning) -> Self {
        Self {
            tuning,
            client: OnceLock::new(),
        }
    }

    /// Supply a preconfigured client for custom TLS roots and other reqwest options.
    /// Its default headers must not contain provider credentials.
    pub fn with_client(client: reqwest::Client) -> Self {
        Self {
            tuning: Default::default(),
            client: OnceLock::from(Ok(client)),
        }
    }

    fn client(&self) -> Result<&reqwest::Client, ProviderError> {
        self.client
            .get_or_init(|| crate::common::build_http_client(self.tuning.clone()))
            .as_ref()
            .map_err(|message| ProviderError::message(message.clone()))
    }
}

#[async_trait::async_trait]
impl OpenAiTransport for ReqwestOpenAiTransport {
    async fn execute(
        &self,
        request: OpenAiWireRequest,
    ) -> Result<OpenAiWireResponse, ProviderError> {
        collect_openai_stream(self.stream(request).await?).await
    }

    async fn stream(
        &self,
        request: OpenAiWireRequest,
    ) -> Result<(OpenAiStreamHead, OpenAiBodyStream), ProviderError> {
        let api_key = request.api_key.clone();
        let response = send_openai_reqwest(self.client()?, &request, None).await?;
        let head = OpenAiStreamHead {
            retry_after: crate::common::retry_after(response.headers()),
            status: response.status().as_u16(),
            content_type: response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .map(str::to_string),
            request_id: extract_request_id(response.headers()),
        };
        let body = response.bytes_stream().map(move |chunk| {
            chunk.map(|bytes| bytes.to_vec()).map_err(|error| {
                let redacted = error.without_url();
                let code = aifluxon_core::ProviderErrorCode::TransientTransport;
                log_reqwest_transport_failure(&redacted, &api_key, "response_stream", code);
                ProviderError::new(
                    code,
                    "PROVIDER_TRANSIENT_TRANSPORT: Provider response stream failed.",
                )
            })
        });
        Ok((head, Box::pin(body)))
    }
}

pub struct OpenAiCompatibleProvider {
    config: OpenAiCompatibleConfig,
    transport: Arc<dyn OpenAiTransport>,
    http_transport: Arc<ReqwestOpenAiTransport>,
}

impl OpenAiCompatibleProvider {
    /// Compatibility constructor for registry/boundary tests. A configured transport is required
    /// before `next_turn`; no implicit endpoint or credential is invented.
    pub fn new(provider: impl Into<String>) -> Self {
        Self::configured(OpenAiCompatibleConfig::new(
            ProviderId::new(provider.into()),
            String::new(),
            String::new(),
            OpenAiApiMode::ChatCompletions,
            false,
        ))
    }

    pub fn configured(config: OpenAiCompatibleConfig) -> Self {
        let http_transport = Arc::new(ReqwestOpenAiTransport::new(
            config.http_client_tuning.clone(),
        ));
        Self {
            config,
            transport: http_transport.clone(),
            http_transport,
        }
    }

    pub fn with_transport(
        config: OpenAiCompatibleConfig,
        transport: Arc<dyn OpenAiTransport>,
    ) -> Self {
        let http_transport = Arc::new(ReqwestOpenAiTransport::new(
            config.http_client_tuning.clone(),
        ));
        Self {
            config,
            transport,
            http_transport,
        }
    }

    fn endpoint_for(&self, mode: OpenAiApiMode) -> Result<String, ProviderError> {
        let base = self.config.base_url.trim().trim_end_matches('/');
        if base.is_empty() {
            return Err(ProviderError::message(
                "OpenAI-compatible provider requires an explicit base URL.",
            ));
        }
        Ok(format!(
            "{base}/{}",
            match mode {
                OpenAiApiMode::ChatCompletions => "chat/completions",
                OpenAiApiMode::Responses => "responses",
            }
        ))
    }

    async fn resolve_bearer(&self, force: bool) -> Result<String, ProviderError> {
        let credential = if force {
            self.config.credential_source.force_refresh().await
        } else {
            self.config.credential_source.bearer().await
        };
        credential
            .map(|bearer| bearer.token().to_string())
            .map_err(|error| ProviderError::message(error.to_string()))
    }

    fn wire_request(
        &self,
        mode: OpenAiApiMode,
        body: serde_json::Value,
        token: &str,
        session_key: &str,
        turn_state: Option<&str>,
    ) -> Result<OpenAiWireRequest, ProviderError> {
        Ok(OpenAiWireRequest {
            url: self.endpoint_for(mode)?,
            api_key: token.to_string(),
            extra_headers: crate::codex::oauth_request_headers(
                self.config.chatgpt_account_id.as_deref(),
                session_key,
                turn_state,
            ),
            body,
        })
    }

    pub async fn send_http(
        &self,
        body: serde_json::Value,
        session_key: Option<&str>,
        turn_state: Option<&str>,
    ) -> Result<reqwest::Response, ProviderError> {
        let mode = decorate::effective_api_mode(
            &self.config,
            body.get("model")
                .and_then(|value| value.as_str())
                .unwrap_or(""),
        );
        let mut token = self.resolve_bearer(false).await?;
        let mut retried = false;
        loop {
            let request = self.wire_request(
                mode,
                body.clone(),
                &token,
                session_key.unwrap_or(""),
                turn_state,
            )?;
            let response = send_openai_reqwest(
                self.http_transport.client()?,
                &request,
                Some(crate::common::generation_retry_policy(&body)),
            )
            .await?;
            if response.status().as_u16() == 401
                && !retried
                && self.config.credential_source.supports_refresh()
            {
                token = self.resolve_bearer(true).await?;
                retried = true;
                continue;
            }
            return Ok(response);
        }
    }

    fn wrap_family_sink(&self, sink: Arc<dyn ModelEventSink>) -> FamilyWrappedSink {
        match self.config.family {
            ApiFamily::Qwen => {
                let qwen = Arc::new(crate::qwen::SummaryFilterSink::new(sink));
                let sink: Arc<dyn ModelEventSink> = qwen.clone();
                FamilyWrappedSink {
                    sink,
                    kimi_think: None,
                    qwen_summary: Some(qwen),
                }
            }
            ApiFamily::Kimi => {
                let think = Arc::new(crate::kimi::ThinkTagSink::new(sink));
                let sink: Arc<dyn ModelEventSink> = think.clone();
                FamilyWrappedSink {
                    sink,
                    kimi_think: Some(think),
                    qwen_summary: None,
                }
            }
            _ => FamilyWrappedSink {
                sink,
                kimi_think: None,
                qwen_summary: None,
            },
        }
    }

    fn apply_wire_hooks(
        &self,
        mode: OpenAiApiMode,
        model_request: &ModelTurnRequest,
        wire: &mut OpenAiWireRequest,
    ) -> Result<(), ProviderError> {
        if self.config.wire_hooks.is_empty() {
            return Ok(());
        }
        let ctx = WireRequestContext {
            model_request,
            api_mode: mode,
            family: self.config.family,
        };
        for hook in &self.config.wire_hooks {
            hook.before_send(&ctx, wire)?;
        }
        Ok(())
    }

    async fn stream_turn(
        &self,
        mode: OpenAiApiMode,
        body: serde_json::Value,
        token: &str,
        model_request: &ModelTurnRequest,
        turn_state: Option<&str>,
        sink: Arc<dyn ModelEventSink>,
    ) -> Result<StreamTurnOutput, ProviderError> {
        let mut diagnostics = diagnostics::StreamDiagnostics::new(mode);
        let mut wire = self.wire_request(
            mode,
            body,
            token,
            model_request.session_key.as_str(),
            turn_state,
        )?;
        if let Err(error) = self.apply_wire_hooks(mode, model_request, &mut wire) {
            diagnostics.fail(&error);
            return Err(error);
        }
        tracing::info!(
            category = "agent",
            component = "agent.provider",
            event_code = "PROVIDER_REQUEST_STARTED",
            outcome = "started",
            "Provider HTTP exchange started"
        );
        let response = self.transport.stream(wire).await;
        let (head, mut chunks) = match response {
            Ok(response) => response,
            Err(error) => {
                diagnostics.fail(&error);
                return Err(error);
            }
        };
        let request_id = head
            .request_id
            .as_deref()
            .and_then(|id| aifluxon_core::sanitize_error_identifier(id, 128));
        diagnostics.headers(
            head.status,
            head.content_type.as_deref(),
            head.retry_after.map(|delay| delay.as_millis() as u64),
            request_id.as_deref(),
        );
        if !(200..300).contains(&head.status) {
            diagnostics.http_error();
            // Do not wait for an error body's EOF before refreshing OAuth credentials
            // or respecting retryable backoff.
            if (head.status == 401 && self.config.credential_source.supports_refresh())
                || crate::common::is_retryable_http_status(head.status)
            {
                return Ok(StreamTurnOutput {
                    status: head.status,
                    preview: String::new(),
                    turn: None,
                    retry_after: head.retry_after,
                    request_id,
                });
            }
            let mut raw = Vec::new();
            while let Some(chunk) = chunks.next().await {
                let chunk = match chunk {
                    Ok(chunk) => chunk,
                    Err(error) => {
                        let error = error.with_request_id(request_id.clone());
                        diagnostics.fail(&error);
                        return Err(error);
                    }
                };
                diagnostics.chunk(chunk.len());
                raw.extend_from_slice(&chunk[..chunk.len().min(4096 - raw.len())]);
                if raw.len() >= 4096 {
                    break;
                }
            }
            return Ok(StreamTurnOutput {
                status: head.status,
                preview: String::from_utf8_lossy(&raw).into_owned(),
                turn: None,
                retry_after: head.retry_after,
                request_id,
            });
        }
        let FamilyWrappedSink {
            sink,
            kimi_think,
            qwen_summary,
        } = self.wrap_family_sink(sink);
        let mut decoder = LiveStreamDecoder::with_diagnostics(
            mode,
            self.config.allow_cumulative_delta,
            head.content_type,
            diagnostics,
        );
        if self.config.family == ApiFamily::DeepSeek {
            decoder = decoder.with_deepseek_contract();
        }
        if self.config.family == ApiFamily::Gemini {
            decoder = decoder.with_gemini_contract();
        }
        let mut applied_since_yield: usize = 0;
        while let Some(chunk) = chunks.next().await {
            let chunk = match chunk {
                Ok(chunk) => chunk,
                Err(error) => {
                    let error = error.with_request_id(request_id.clone());
                    decoder.record_failure(&error);
                    return Err(error);
                }
            };
            let applied = match decoder.push(&chunk, sink.as_ref()) {
                Ok(applied) => applied,
                Err(error) => {
                    let error = error.with_request_id(request_id.clone());
                    return Err(error);
                }
            };
            if decoder.is_complete() {
                break;
            }
            if applied > 0 {
                applied_since_yield += applied;
                if applied_since_yield >= 16 {
                    applied_since_yield = 0;
                    tokio::task::yield_now().await;
                }
            }
        }
        let mut turn = decoder
            .finish(sink.as_ref())
            .map_err(|error| error.with_request_id(request_id.clone()))?;
        if let Some(ref req_id) = request_id {
            if let Some(obj) = turn.opaque.as_object_mut() {
                obj.entry("request_id".to_string())
                    .or_insert_with(|| Value::String(req_id.clone()));
            }
        }
        if let Some(think) = kimi_think {
            think.flush();
            crate::kimi::apply_think_tags_to_turn(&mut turn);
        }
        if let Some(summary) = qwen_summary {
            summary.flush();
            crate::qwen::apply_summary_to_turn(&mut turn);
        }
        Ok(StreamTurnOutput {
            status: head.status,
            preview: String::new(),
            turn: Some(turn),
            retry_after: head.retry_after,
            request_id,
        })
    }

    async fn stream_turn_with_auth(
        &self,
        mode: OpenAiApiMode,
        body: serde_json::Value,
        request: &ModelTurnRequest,
        sink: Arc<dyn ModelEventSink>,
    ) -> Result<(StreamTurnOutput, String), ProviderError> {
        let turn_state = request
            .opaque_state
            .as_ref()
            .and_then(|value| value.get("x-codex-turn-state"))
            .and_then(|value| value.as_str());
        let mut token = self.resolve_bearer(false).await?;
        let supports_refresh = self.config.credential_source.supports_refresh();
        if !supports_refresh {
            let fut = self.stream_turn(mode, body, &token, request, turn_state, sink);
            let streamed = if tracing::enabled!(tracing::Level::INFO) {
                let exchange = tracing::info_span!(
                    "provider_http_exchange",
                    wire_request_id = %uuid::Uuid::new_v4(),
                    auth_attempt = 1_u64
                );
                fut.instrument(exchange).await
            } else {
                fut.await
            }
            .map_err(|mut error| {
                error.message = crate::common::sanitize_provider_error(error.message, &[&token]);
                error
            })?;
            return Ok((streamed, token));
        }
        let mut body_slot = Some(body);
        let mut retried = false;
        loop {
            let attempt_body = if retried {
                body_slot.take().expect("retry body exists")
            } else {
                body_slot.as_ref().expect("initial body exists").clone()
            };
            let fut = self.stream_turn(
                mode,
                attempt_body,
                &token,
                request,
                turn_state,
                sink.clone(),
            );
            let streamed = if tracing::enabled!(tracing::Level::INFO) {
                let exchange = tracing::info_span!(
                    "provider_http_exchange",
                    wire_request_id = %uuid::Uuid::new_v4(),
                    auth_attempt = if retried { 2_u64 } else { 1_u64 }
                );
                fut.instrument(exchange).await
            } else {
                fut.await
            }
            .map_err(|mut error| {
                error.message = crate::common::sanitize_provider_error(error.message, &[&token]);
                error
            })?;
            if streamed.status == 401 && !retried {
                token = self.resolve_bearer(true).await?;
                retried = true;
                continue;
            }
            return Ok((streamed, token));
        }
    }
}

struct StreamTurnOutput {
    status: u16,
    preview: String,
    turn: Option<ModelTurn>,
    retry_after: Option<Duration>,
    request_id: Option<String>,
}

#[async_trait::async_trait]
impl ModelProvider for OpenAiCompatibleProvider {
    fn id(&self) -> &ProviderId {
        &self.config.provider_id
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::openai_compatible()
    }

    async fn next_turn(
        &self,
        request: ModelTurnRequest,
        sink: Arc<dyn ModelEventSink>,
    ) -> Result<ModelTurn, ProviderError> {
        for attempt in 0..3 {
            let attempt_sink = Arc::new(reliability::AttemptSink::new(sink.clone()));
            let outcome = if tracing::enabled!(tracing::Level::INFO) {
                let run_id = request.run_id.hyphenated();
                let span = tracing::info_span!(
                    "provider_model_attempt",
                    run_id = run_id.as_str(),
                    provider = self.config.provider_id.as_str(),
                    model = request.model.as_str(),
                    attempt = attempt + 1
                );
                tokio::time::timeout(
                    Duration::from_secs(15 * 60),
                    self.next_turn_once(&request, attempt_sink.clone())
                        .instrument(span),
                )
                .await
            } else {
                tokio::time::timeout(
                    Duration::from_secs(15 * 60),
                    self.next_turn_once(&request, attempt_sink.clone()),
                )
                .await
            }
            .unwrap_or_else(|_| {
                Err(ProviderError::new(
                    aifluxon_core::ProviderErrorCode::Deadline,
                    "PROVIDER_DEADLINE: Model attempt exceeded its time budget.",
                )
                .into())
            });
            match outcome {
                Ok(turn) => return Ok(turn),
                Err(failure) => {
                    let error = failure.error;
                    let delay = failure
                        .retry_after
                        .unwrap_or_else(|| crate::common::retry_backoff(attempt + 1));
                    // No tools dispatch until a validated ModelTurn reaches Runtime. Never
                    // replay visible partial answers or provider-hosted operations automatically.
                    let retry = attempt < 2
                        && delay <= Duration::from_secs(60)
                        && !attempt_sink.has_visible_output()
                        && !request.features.web_search
                        && !request.features.image_generation
                        && reliability::retryable_error(&error);
                    if tracing::enabled!(tracing::Level::WARN) {
                        let run_id = request.run_id.hyphenated();
                        tracing::warn!(
                            category = "agent",
                            component = "agent.provider",
                            event_code = "PROVIDER_MODEL_ATTEMPT_FAILED",
                            provider = self.config.provider_id.as_str(),
                            model = request.model.as_str(),
                            run_id = run_id.as_str(),
                            attempt = attempt + 1,
                            failure_kind = diagnostics::failure_code(&error),
                            partial_output_seen = attempt_sink.has_visible_output(),
                            retry_delay_ms = if retry { delay.as_millis() as u64 } else { 0 },
                            retry,
                            outcome = if retry { "retrying" } else { "failed" },
                            error_code = if reliability::retryable_error(&error) {
                                "PROVIDER_RECOVERABLE"
                            } else {
                                "PROVIDER_RESPONSE_ERROR"
                            },
                            "Model attempt failed validation or transport"
                        );
                    }
                    if !retry {
                        return Err(error);
                    }
                    tokio::time::sleep(delay).await;
                }
            }
        }
        unreachable!("bounded attempts always return")
    }
}

impl OpenAiCompatibleProvider {
    async fn next_turn_once(
        &self,
        request: &ModelTurnRequest,
        sink: Arc<dyn ModelEventSink>,
    ) -> Result<ModelTurn, reliability::TurnAttemptError> {
        let mut request = std::borrow::Cow::Borrowed(request);
        let mode = decorate::effective_api_mode(&self.config, &request.model);
        validate_deepseek_image_request(&self.config, mode, &request)?;
        let mut body = match mode {
            OpenAiApiMode::ChatCompletions => build_chat_completions_body(&request),
            OpenAiApiMode::Responses => build_responses_body_with_options(
                &request,
                self.config.promote_static_instructions_to_developer,
            ),
        };
        decorate::decorate_turn_body(&mut body, &self.config, mode, &request);
        validate_deepseek_request_body_size(&self.config, &request, &body)?;
        if tracing::enabled!(tracing::Level::INFO) {
            let serialized_bytes = json_serialized_byte_len(&body, usize::MAX).unwrap_or(0);
            tracing::info!(
                category = "agent",
                component = "agent.provider",
                event_code = "PROVIDER_REQUEST_PREPARED",
                outcome = "prepared",
                api_mode = match mode {
                    OpenAiApiMode::Responses => "responses",
                    OpenAiApiMode::ChatCompletions => "chat_completions",
                },
                message_count = request.messages.len(),
                tool_definition_count = request.tools.len(),
                serialized_bytes,
                hosted_web_search = request.features.web_search,
                hosted_image_generation = request.features.image_generation,
                "Provider generation request prepared"
            );
        }
        let mut streamed = self
            .stream_turn_with_auth(mode, body, &request, sink.clone())
            .await?;
        if self.config.retry_without_tools_on_tool_mode_error
            && !request.tools.is_empty()
            && crate::deepseek::tool_mode_error_status(streamed.0.status)
        {
            request.to_mut().tools.clear();
            request.to_mut().messages.push(aifluxon_core::Message {
                role: aifluxon_core::MessageRole::System,
                content: vec![aifluxon_core::ContentPart::Text(
                    "Tool mode is unavailable for this DeepSeek request. Do not call tools. Answer based on the provided conversation and active file context only.".to_string(),
                )],
                tool_calls: Vec::new(),
                tool_call_id: None,
                provider_state: None,
            });
            let mut fallback = match mode {
                OpenAiApiMode::ChatCompletions => build_chat_completions_body(&request),
                OpenAiApiMode::Responses => build_responses_body_with_options(
                    &request,
                    self.config.promote_static_instructions_to_developer,
                ),
            };
            decorate::decorate_turn_body(&mut fallback, &self.config, mode, &request);
            validate_deepseek_request_body_size(&self.config, &request, &fallback)?;
            streamed = self
                .stream_turn_with_auth(mode, fallback, &request, sink)
                .await?;
        }
        let (
            StreamTurnOutput {
                status,
                preview,
                turn,
                retry_after,
                request_id,
            },
            token,
        ) = streamed;
        if !(200..300).contains(&status) {
            if crate::common::is_retryable_http_status(status) {
                return Err(reliability::TurnAttemptError {
                    error: ProviderError::new(
                        aifluxon_core::ProviderErrorCode::TransientHttp,
                        format!("PROVIDER_TRANSIENT_HTTP: Provider returned HTTP {status}."),
                    )
                    .with_http_status(status)
                    .with_retry_after(retry_after)
                    .with_request_id(request_id),
                    retry_after,
                });
            }
            return Err(
                ProviderError::message(crate::common::sanitize_provider_error(
                    format!("Provider returned HTTP {status}: {preview}"),
                    &[&token],
                ))
                .with_http_status(status)
                .with_retry_after(retry_after)
                .with_request_id(request_id)
                .into(),
            );
        }
        let turn = turn.ok_or_else(|| {
            ProviderError::message("Provider returned a success status without a model turn.")
                .with_request_id(request_id)
        })?;
        reliability::validate_turn(&turn)?;
        Ok(turn)
    }
}

const DEEPSEEK_MAX_IMAGE_COUNT: usize = 600;
const DEEPSEEK_MAX_EXTERNAL_URL_CHARS: usize = 8192;
const DEEPSEEK_MAX_INLINE_IMAGE_BYTES: usize = 32 * 1024 * 1024;
const DEEPSEEK_MAX_REQUEST_BYTES: usize = 48 * 1024 * 1024;

fn validate_deepseek_image_request(
    config: &OpenAiCompatibleConfig,
    mode: OpenAiApiMode,
    request: &ModelTurnRequest,
) -> Result<(), ProviderError> {
    if config.family != ApiFamily::DeepSeek {
        return Ok(());
    }
    let images = request
        .messages
        .iter()
        .flat_map(|message| {
            message.content.iter().filter_map(move |part| match part {
                ContentPart::Image(image) => Some((message.role, image)),
                ContentPart::Text(_) => None,
            })
        })
        .collect::<Vec<_>>();
    if images.is_empty() {
        return Ok(());
    }
    if images.len() > DEEPSEEK_MAX_IMAGE_COUNT {
        return Err(ProviderError::message(format!(
            "DeepSeek vision accepts at most {DEEPSEEK_MAX_IMAGE_COUNT} images per request."
        )));
    }

    for (role, image) in images {
        let role_allowed = role == MessageRole::User
            || (mode == OpenAiApiMode::Responses && role == MessageRole::Tool);
        if !role_allowed {
            return Err(ProviderError::message(
                "DeepSeek vision accepts images only in user messages or Responses tool outputs.",
            ));
        }
        let mime = image.mime_type.trim();
        let mime_supported = mime.eq_ignore_ascii_case("image/jpeg")
            || mime.eq_ignore_ascii_case("image/png")
            || mime.eq_ignore_ascii_case("image/gif")
            || mime.eq_ignore_ascii_case("image/webp");
        if !mime_supported {
            return Err(ProviderError::message(format!(
                "DeepSeek vision does not support image MIME type `{}`.",
                image.mime_type
            )));
        }
        validate_deepseek_image_reference(image.artifact.as_str())?;
    }
    Ok(())
}

fn validate_deepseek_image_reference(reference: &str) -> Result<(), ProviderError> {
    let reference = reference.trim();
    if reference.starts_with("file-api-") {
        return Ok(());
    }
    if reference.starts_with("http://") || reference.starts_with("https://") {
        if reference.chars().count() > DEEPSEEK_MAX_EXTERNAL_URL_CHARS {
            return Err(ProviderError::message(format!(
                "DeepSeek vision external image URLs may contain at most {DEEPSEEK_MAX_EXTERNAL_URL_CHARS} characters."
            )));
        }
        return Ok(());
    }
    const SUPPORTED_DATA_URL_PREFIXES: &[&str] = &[
        "data:image/jpeg;base64,",
        "data:image/png;base64,",
        "data:image/gif;base64,",
        "data:image/webp;base64,",
    ];
    let supported_data_url = SUPPORTED_DATA_URL_PREFIXES.iter().find(|prefix| {
        reference.len() >= prefix.len()
            && reference.is_char_boundary(prefix.len())
            && reference[..prefix.len()].eq_ignore_ascii_case(prefix)
    });
    let Some(prefix) = supported_data_url else {
        return Err(ProviderError::message(
            "DeepSeek vision image references must be supported base64 data URLs, public HTTP(S) URLs, or Files API file ids.",
        ));
    };
    let payload = &reference[prefix.len()..];
    let padding = payload
        .as_bytes()
        .iter()
        .rev()
        .take_while(|&&byte| byte == b'=')
        .count();
    let decoded_bytes = payload
        .len()
        .saturating_mul(3)
        .checked_div(4)
        .unwrap_or(usize::MAX)
        .saturating_sub(padding.min(2));
    if decoded_bytes > DEEPSEEK_MAX_INLINE_IMAGE_BYTES {
        return Err(ProviderError::message(
            "DeepSeek vision inline images may not exceed 32 MiB each.",
        ));
    }
    Ok(())
}

struct FamilyWrappedSink {
    sink: Arc<dyn ModelEventSink>,
    kimi_think: Option<Arc<crate::kimi::ThinkTagSink>>,
    qwen_summary: Option<Arc<crate::qwen::SummaryFilterSink>>,
}

struct FmtByteCounter(usize);

impl std::fmt::Write for FmtByteCounter {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0 = self.0.saturating_add(s.len());
        Ok(())
    }
}

fn json_string_serialized_len(s: &str) -> usize {
    let bytes = s.as_bytes();
    // Process 64-byte chunks without inner branches so LLVM auto-vectorizes the common escape-free case.
    let mut has_escape = false;
    let (chunks, remainder) = bytes.as_chunks::<64>();
    for chunk in chunks {
        let mut chunk_escape = false;
        for &byte in chunk {
            chunk_escape |= (byte < 0x20) | (byte == b'"') | (byte == b'\\');
        }
        if chunk_escape {
            has_escape = true;
            break;
        }
    }
    if !has_escape {
        for &byte in remainder {
            has_escape |= (byte < 0x20) | (byte == b'"') | (byte == b'\\');
        }
    }
    if !has_escape {
        return bytes.len().saturating_add(2);
    }
    let mut extra = 0usize;
    for &byte in bytes {
        if byte < 0x20 || byte == b'"' || byte == b'\\' {
            extra += match byte {
                b'"' | b'\\' | 0x08 | 0x0c | b'\n' | b'\r' | b'\t' => 1,
                _ => 5,
            };
        }
    }
    bytes.len().saturating_add(2).saturating_add(extra)
}

fn accumulate_json_byte_len(value: &Value, total: &mut usize, limit: usize) -> bool {
    let add = |total: &mut usize, n: usize| -> bool {
        *total = total.saturating_add(n);
        *total <= limit
    };
    match value {
        Value::Null => add(total, 4),
        Value::Bool(true) => add(total, 4),
        Value::Bool(false) => add(total, 5),
        Value::Number(num) => {
            use std::fmt::Write as _;
            let mut counter = FmtByteCounter(0);
            let _ = write!(&mut counter, "{num}");
            add(total, counter.0)
        }
        Value::String(s) => {
            if total.saturating_add(s.len().saturating_add(2)) > limit {
                return false;
            }
            add(total, json_string_serialized_len(s))
        }
        Value::Array(items) => {
            if !add(total, 2 + items.len().saturating_sub(1)) {
                return false;
            }
            for item in items {
                if !accumulate_json_byte_len(item, total, limit) {
                    return false;
                }
            }
            true
        }
        Value::Object(map) => {
            if !add(total, 2 + map.len().saturating_sub(1) + map.len()) {
                return false;
            }
            for (key, val) in map {
                if !add(total, json_string_serialized_len(key)) {
                    return false;
                }
                if !accumulate_json_byte_len(val, total, limit) {
                    return false;
                }
            }
            true
        }
    }
}

fn json_serialized_byte_len(value: &Value, limit: usize) -> Result<usize, bool> {
    let mut total = 0usize;
    if accumulate_json_byte_len(value, &mut total, limit) {
        Ok(total)
    } else {
        Err(true)
    }
}

fn validate_deepseek_request_body_size(
    config: &OpenAiCompatibleConfig,
    request: &ModelTurnRequest,
    body: &Value,
) -> Result<(), ProviderError> {
    if config.family != ApiFamily::DeepSeek
        || !request.messages.iter().any(|message| {
            message
                .content
                .iter()
                .any(|part| matches!(part, ContentPart::Image(_)))
        })
    {
        return Ok(());
    }
    match json_serialized_byte_len(body, DEEPSEEK_MAX_REQUEST_BYTES) {
        Ok(_) => Ok(()),
        Err(true) => Err(ProviderError::message(
            "DeepSeek vision request bodies may not exceed 48 MiB; upload large images through the Files API and pass their file ids.",
        )),
        Err(false) => Err(ProviderError::message(
            "DeepSeek vision request could not be serialized.",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aifluxon_core::{ContentPart, Message, MessageRole, ProviderSessionKey, RunId};
    use std::sync::Mutex;

    struct FakeTransport {
        response: OpenAiWireResponse,
        request: Mutex<Option<OpenAiWireRequest>>,
    }

    #[async_trait::async_trait]
    impl OpenAiTransport for FakeTransport {
        async fn execute(
            &self,
            request: OpenAiWireRequest,
        ) -> Result<OpenAiWireResponse, ProviderError> {
            *self.request.lock().unwrap() = Some(request);
            Ok(self.response.clone())
        }
    }

    fn request() -> ModelTurnRequest {
        ModelTurnRequest {
            model: "model-1".to_string(),
            messages: vec![Message {
                role: MessageRole::User,
                content: vec![ContentPart::Text("hello".to_string())],
                tool_calls: Vec::new(),
                tool_call_id: None,
                provider_state: None,
            }],
            tools: Vec::new(),
            session_key: ProviderSessionKey::from_cache_session("session-a"),
            run_id: RunId::new(),
            opaque_state: None,
            features: Default::default(),
        }
    }

    #[tokio::test]
    async fn configured_provider_executes_chat_protocol_through_injected_transport() {
        let transport = Arc::new(FakeTransport {
            response: OpenAiWireResponse {
                status: 200,
                content_type: Some("application/json".to_string()),
                chunks: vec![br#"{"choices":[{"message":{"content":"done"},"finish_reason":"stop"}],"usage":{"total_tokens":2}}"#.to_vec()],
            },
            request: Mutex::new(None),
        });
        let provider = OpenAiCompatibleProvider::with_transport(
            OpenAiCompatibleConfig::new(
                "custom_gateway",
                "https://provider.invalid/v1",
                "credential",
                OpenAiApiMode::ChatCompletions,
                false,
            ),
            transport.clone(),
        );
        let turn = provider
            .next_turn(request(), Arc::new(aifluxon_core::NoopModelEventSink))
            .await
            .unwrap();
        assert_eq!(turn.text, "done");
        assert_eq!(provider.id().as_str(), "custom_gateway");
        let sent = transport.request.lock().unwrap().clone().unwrap();
        assert_eq!(sent.url, "https://provider.invalid/v1/chat/completions");
        assert_eq!(sent.body["model"], "model-1");
    }

    #[tokio::test]
    async fn next_turn_performs_exactly_one_remote_call_even_when_tools_are_returned() {
        let transport = Arc::new(FakeTransport {
            response: OpenAiWireResponse {
                status: 200,
                content_type: Some("text/event-stream".to_string()),
                chunks: vec![concat!(
                    "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_a\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.rs\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                    "data: [DONE]\n\n"
                ).as_bytes().to_vec()],
            },
            request: Mutex::new(None),
        });
        let provider = OpenAiCompatibleProvider::with_transport(
            OpenAiCompatibleConfig::new(
                "openai",
                "https://provider.invalid/v1",
                "credential",
                OpenAiApiMode::ChatCompletions,
                false,
            ),
            transport.clone(),
        );
        let turn = provider
            .next_turn(request(), Arc::new(aifluxon_core::NoopModelEventSink))
            .await
            .unwrap();
        assert_eq!(turn.terminal, aifluxon_core::ProviderTerminal::ToolCalls);
        assert_eq!(turn.tool_calls.len(), 1);
        assert_eq!(turn.tool_calls[0].name, "read_file");
        assert!(transport.request.lock().unwrap().is_some());
    }

    struct DelayedChunkTransport {
        chunks: Vec<Vec<u8>>,
        delay: std::time::Duration,
    }

    #[async_trait::async_trait]
    impl OpenAiTransport for DelayedChunkTransport {
        async fn execute(
            &self,
            _request: OpenAiWireRequest,
        ) -> Result<OpenAiWireResponse, ProviderError> {
            Ok(OpenAiWireResponse {
                status: 200,
                content_type: Some("text/event-stream".to_string()),
                chunks: self.chunks.clone(),
            })
        }

        async fn stream(
            &self,
            _request: OpenAiWireRequest,
        ) -> Result<(OpenAiStreamHead, OpenAiBodyStream), ProviderError> {
            let chunks = self.chunks.clone();
            let delay = self.delay;
            let body = futures_util::stream::unfold(0usize, move |index| {
                let chunks = chunks.clone();
                async move {
                    if index >= chunks.len() {
                        return None;
                    }
                    if index > 0 {
                        tokio::time::sleep(delay).await;
                    }
                    Some((Ok(chunks[index].clone()), index + 1))
                }
            });
            Ok((
                OpenAiStreamHead {
                    retry_after: None,
                    status: 200,
                    content_type: Some("text/event-stream".to_string()),
                    request_id: None,
                },
                Box::pin(body),
            ))
        }
    }

    #[derive(Default)]
    struct TimingSink {
        events: Mutex<Vec<(std::time::Instant, String)>>,
    }

    impl ModelEventSink for TimingSink {
        fn on_text_delta(&self, delta: &str) {
            self.events
                .lock()
                .unwrap()
                .push((std::time::Instant::now(), delta.to_string()));
        }
    }

    #[tokio::test]
    async fn next_turn_emits_text_deltas_before_later_http_chunks_arrive() {
        let first = concat!(r#"data: {"choices":[{"delta":{"content":"Hel"}}]}"#, "\n\n");
        let second = concat!(
            r#"data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}"#,
            "\n\n",
            "data: [DONE]\n\n"
        );
        let sink = Arc::new(TimingSink::default());
        let provider = OpenAiCompatibleProvider::with_transport(
            OpenAiCompatibleConfig::new(
                "openai",
                "https://provider.invalid/v1",
                "credential",
                OpenAiApiMode::ChatCompletions,
                false,
            ),
            Arc::new(DelayedChunkTransport {
                chunks: vec![first.as_bytes().to_vec(), second.as_bytes().to_vec()],
                delay: std::time::Duration::from_millis(40),
            }),
        );
        let turn = provider.next_turn(request(), sink.clone()).await.unwrap();
        assert_eq!(turn.text, "Hello");
        let events = sink.events.lock().unwrap().clone();
        assert_eq!(
            events
                .iter()
                .map(|(_, delta)| delta.as_str())
                .collect::<Vec<_>>(),
            vec!["Hel", "lo"]
        );
        assert!(events[1].0.duration_since(events[0].0) >= std::time::Duration::from_millis(20));
    }

    #[tokio::test]
    async fn next_turn_emits_reasoning_deltas_before_visible_text() {
        #[derive(Default)]
        struct OrderSink(Mutex<Vec<String>>);
        impl ModelEventSink for OrderSink {
            fn on_text_delta(&self, delta: &str) {
                self.0.lock().unwrap().push(format!("text:{delta}"));
            }
            fn on_reasoning_delta(&self, delta: &str) {
                self.0.lock().unwrap().push(format!("reason:{delta}"));
            }
        }
        let body = concat!(
            r#"data: {"choices":[{"delta":{"reasoning_content":"plan"}}]}"#,
            "\n\n",
            r#"data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]}"#,
            "\n\n",
            "data: [DONE]\n\n"
        );
        let sink = Arc::new(OrderSink::default());
        let provider = OpenAiCompatibleProvider::with_transport(
            OpenAiCompatibleConfig::new(
                "openai",
                "https://provider.invalid/v1",
                "credential",
                OpenAiApiMode::ChatCompletions,
                false,
            ),
            Arc::new(FakeTransport {
                response: OpenAiWireResponse {
                    status: 200,
                    content_type: Some("text/event-stream".to_string()),
                    chunks: vec![body.as_bytes().to_vec()],
                },
                request: Mutex::new(None),
            }),
        );
        let turn = provider.next_turn(request(), sink.clone()).await.unwrap();
        assert_eq!(turn.reasoning, "plan");
        assert_eq!(turn.text, "answer");
        assert_eq!(
            *sink.0.lock().unwrap(),
            vec!["reason:plan".to_string(), "text:answer".to_string()]
        );
    }

    struct SequenceTransport {
        responses: Mutex<Vec<OpenAiWireResponse>>,
        requests: Mutex<Vec<OpenAiWireRequest>>,
    }

    #[async_trait::async_trait]
    impl OpenAiTransport for SequenceTransport {
        async fn execute(
            &self,
            request: OpenAiWireRequest,
        ) -> Result<OpenAiWireResponse, ProviderError> {
            self.requests.lock().unwrap().push(request);
            let mut responses = self.responses.lock().unwrap();
            if responses.is_empty() {
                return Err(ProviderError::message("no remaining responses"));
            }
            Ok(responses.remove(0))
        }
    }

    struct RotatingCredential {
        tokens: Mutex<Vec<String>>,
        refresh_count: std::sync::atomic::AtomicUsize,
        calls: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl aifluxon_auth::CredentialSource for RotatingCredential {
        async fn bearer(
            &self,
        ) -> Result<aifluxon_auth::BearerCredential, aifluxon_auth::AuthError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let tokens = self.tokens.lock().unwrap();
            Ok(aifluxon_auth::BearerCredential::new(tokens[0].clone()))
        }

        async fn force_refresh(
            &self,
        ) -> Result<aifluxon_auth::BearerCredential, aifluxon_auth::AuthError> {
            self.refresh_count
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut tokens = self.tokens.lock().unwrap();
            if tokens.len() > 1 {
                tokens.remove(0);
            }
            Ok(aifluxon_auth::BearerCredential::new(tokens[0].clone()))
        }

        fn supports_refresh(&self) -> bool {
            true
        }
    }

    fn success_chat() -> OpenAiWireResponse {
        OpenAiWireResponse {
            status: 200,
            content_type: Some("application/json".to_string()),
            chunks: vec![br#"{"choices":[{"message":{"content":"done"},"finish_reason":"stop"}],"usage":{"total_tokens":2}}"#.to_vec()],
        }
    }

    fn success_responses() -> OpenAiWireResponse {
        OpenAiWireResponse {
            status: 200,
            content_type: Some("text/event-stream".to_string()),
            chunks: vec![concat!(
                r#"data: {"type":"response.output_text.delta","sequence_number":1,"delta":"done"}"#,
                "\n\n",
                r#"data: {"type":"response.completed","sequence_number":2,"response":{"end_turn":true}}"#,
                "\n\n"
            )
            .as_bytes()
            .to_vec()],
        }
    }

    #[tokio::test]
    async fn provider_uses_dynamic_bearer_token() {
        let credential = Arc::new(RotatingCredential {
            tokens: Mutex::new(vec!["token-a".to_string()]),
            refresh_count: std::sync::atomic::AtomicUsize::new(0),
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let transport = Arc::new(SequenceTransport {
            responses: Mutex::new(vec![success_chat()]),
            requests: Mutex::new(Vec::new()),
        });
        let provider = OpenAiCompatibleProvider::with_transport(
            OpenAiCompatibleConfig::with_credential(
                "openai",
                "https://provider.invalid/v1",
                credential,
                OpenAiApiMode::ChatCompletions,
                false,
            ),
            transport.clone(),
        );
        provider
            .next_turn(request(), Arc::new(aifluxon_core::NoopModelEventSink))
            .await
            .unwrap();
        assert_eq!(transport.requests.lock().unwrap()[0].api_key, "token-a");
    }

    #[tokio::test]
    async fn provider_does_not_cache_oauth_token_forever() {
        let credential = Arc::new(RotatingCredential {
            tokens: Mutex::new(vec!["token-a".to_string(), "token-b".to_string()]),
            refresh_count: std::sync::atomic::AtomicUsize::new(0),
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let transport = Arc::new(SequenceTransport {
            responses: Mutex::new(vec![success_chat(), success_chat()]),
            requests: Mutex::new(Vec::new()),
        });
        let provider = OpenAiCompatibleProvider::with_transport(
            OpenAiCompatibleConfig::with_credential(
                "openai",
                "https://provider.invalid/v1",
                credential.clone(),
                OpenAiApiMode::ChatCompletions,
                false,
            ),
            transport.clone(),
        );
        provider
            .next_turn(request(), Arc::new(aifluxon_core::NoopModelEventSink))
            .await
            .unwrap();
        credential.force_refresh().await.unwrap();
        provider
            .next_turn(request(), Arc::new(aifluxon_core::NoopModelEventSink))
            .await
            .unwrap();
        let keys: Vec<String> = transport
            .requests
            .lock()
            .unwrap()
            .iter()
            .map(|request| request.api_key.clone())
            .collect();
        assert_eq!(keys, vec!["token-a".to_string(), "token-b".to_string()]);
        assert_eq!(
            credential.calls.load(std::sync::atomic::Ordering::SeqCst),
            2
        );
    }

    #[tokio::test]
    async fn provider_401_forces_at_most_one_refresh_retry() {
        let credential = Arc::new(RotatingCredential {
            tokens: Mutex::new(vec!["token-a".to_string(), "token-b".to_string()]),
            refresh_count: std::sync::atomic::AtomicUsize::new(0),
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let transport = Arc::new(SequenceTransport {
            responses: Mutex::new(vec![
                OpenAiWireResponse {
                    status: 401,
                    content_type: Some("application/json".to_string()),
                    chunks: vec![br#"{"error":"unauthorized"}"#.to_vec()],
                },
                success_chat(),
            ]),
            requests: Mutex::new(Vec::new()),
        });
        let provider = OpenAiCompatibleProvider::with_transport(
            OpenAiCompatibleConfig::with_credential(
                "openai",
                "https://provider.invalid/v1",
                credential.clone(),
                OpenAiApiMode::ChatCompletions,
                false,
            ),
            transport.clone(),
        );
        let turn = provider
            .next_turn(request(), Arc::new(aifluxon_core::NoopModelEventSink))
            .await
            .unwrap();
        assert_eq!(turn.text, "done");
        assert_eq!(
            credential
                .refresh_count
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        let keys: Vec<String> = transport
            .requests
            .lock()
            .unwrap()
            .iter()
            .map(|request| request.api_key.clone())
            .collect();
        assert_eq!(keys, vec!["token-a".to_string(), "token-b".to_string()]);
    }

    #[tokio::test]
    async fn provider_second_401_surfaces_error() {
        let credential = Arc::new(RotatingCredential {
            tokens: Mutex::new(vec!["token-a".to_string(), "token-b".to_string()]),
            refresh_count: std::sync::atomic::AtomicUsize::new(0),
            calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let unauthorized = OpenAiWireResponse {
            status: 401,
            content_type: Some("application/json".to_string()),
            chunks: vec![br#"{"error":"unauthorized"}"#.to_vec()],
        };
        let transport = Arc::new(SequenceTransport {
            responses: Mutex::new(vec![unauthorized.clone(), unauthorized]),
            requests: Mutex::new(Vec::new()),
        });
        let provider = OpenAiCompatibleProvider::with_transport(
            OpenAiCompatibleConfig::with_credential(
                "openai",
                "https://provider.invalid/v1",
                credential.clone(),
                OpenAiApiMode::ChatCompletions,
                false,
            ),
            transport.clone(),
        );
        let error = provider
            .next_turn(request(), Arc::new(aifluxon_core::NoopModelEventSink))
            .await
            .unwrap_err();
        assert!(error.message.contains("401"));
        assert_eq!(transport.requests.lock().unwrap().len(), 2);
        assert_eq!(
            credential
                .refresh_count
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );
    }

    #[tokio::test]
    async fn static_api_key_path_still_works() {
        let transport = Arc::new(FakeTransport {
            response: success_responses(),
            request: Mutex::new(None),
        });
        let provider = OpenAiCompatibleProvider::with_transport(
            OpenAiCompatibleConfig::new(
                "codex",
                "https://api.openai.com/v1",
                "sk-static",
                OpenAiApiMode::Responses,
                false,
            ),
            transport.clone(),
        );
        provider
            .next_turn(request(), Arc::new(aifluxon_core::NoopModelEventSink))
            .await
            .unwrap();
        let sent = transport.request.lock().unwrap().clone().unwrap();
        assert_eq!(sent.api_key, "sk-static");
        assert!(sent.extra_headers.is_empty());
        assert_eq!(sent.url, "https://api.openai.com/v1/responses");
    }

    #[tokio::test]
    async fn oauth_codex_credential_path_sends_backend_headers() {
        let transport = Arc::new(FakeTransport {
            response: success_responses(),
            request: Mutex::new(None),
        });
        let provider = OpenAiCompatibleProvider::with_transport(
            crate::codex::oauth_config(
                Arc::new(aifluxon_auth::StaticBearerCredential::new("oauth-token")),
                "account-123",
            ),
            transport.clone(),
        );
        provider
            .next_turn(request(), Arc::new(aifluxon_core::NoopModelEventSink))
            .await
            .unwrap();
        let sent = transport.request.lock().unwrap().clone().unwrap();
        assert_eq!(sent.api_key, "oauth-token");
        assert_eq!(sent.url, "https://chatgpt.com/backend-api/codex/responses");
        assert!(sent
            .extra_headers
            .iter()
            .any(|(name, value)| name == "ChatGPT-Account-ID" && value == "account-123"));
        assert!(sent
            .extra_headers
            .iter()
            .any(|(name, value)| name == "originator" && value == crate::codex::ORIGINATOR));
    }

    #[test]
    fn json_serialized_byte_len_matches_serde_json_exact_output() {
        let mut all_controls = String::new();
        for b in 0u8..=0x25 {
            all_controls.push(b as char);
        }
        all_controls.push_str("\\\"中文🚀line\n\r\t\x08\x0c");
        let sample = serde_json::json!({
            "null": null,
            "t": true,
            "f": false,
            "nums": [0, -1, 42, u64::MAX, -9876543210_i64, 12.3456],
            "plain": "data:image/png;base64,QUJDREVGRw==",
            "escaped": all_controls,
            "empty_arr": [],
            "empty_obj": {},
            "nested": { "k\"1": [1, "a\\b", { "x": null }] }
        });
        let exact = serde_json::to_vec(&sample).unwrap().len();
        assert_eq!(json_serialized_byte_len(&sample, usize::MAX), Ok(exact));
        assert_eq!(json_serialized_byte_len(&sample, exact), Ok(exact));
        assert_eq!(json_serialized_byte_len(&sample, exact - 1), Err(true));
    }
}
