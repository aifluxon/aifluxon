use std::time::Duration;
use thiserror::Error;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BeginRunError {
    Busy,
    LockPoisoned,
}

/// Machine-readable failure classification, independent of display text.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ProviderErrorCode {
    Other,
    Cancelled,
    RateLimited,
    TransientHttp,
    TransientTransport,
    Transport,
    Http,
    StreamClosed,
    InvalidToolCall,
    EmptyResponse,
    MalformedResponse,
    ResourceUnavailable,
    OutputLimit,
    OutputIncomplete,
    FinishError,
    Deadline,
    TerminalError,
    InvalidTurn,
    BudgetExceeded,
}

impl ProviderErrorCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Other => "PROVIDER_RESPONSE_ERROR",
            Self::Cancelled => "PROVIDER_CANCELLED",
            Self::RateLimited => "PROVIDER_RATE_LIMITED",
            Self::TransientHttp => "PROVIDER_TRANSIENT_HTTP",
            Self::TransientTransport => "PROVIDER_TRANSIENT_TRANSPORT",
            Self::Transport => "PROVIDER_TRANSPORT",
            Self::Http => "PROVIDER_HTTP",
            Self::StreamClosed => "PROVIDER_STREAM_CLOSED",
            Self::InvalidToolCall => "PROVIDER_INVALID_TOOL_CALL",
            Self::EmptyResponse => "PROVIDER_EMPTY_RESPONSE",
            Self::MalformedResponse => "PROVIDER_MALFORMED_RESPONSE",
            Self::ResourceUnavailable => "PROVIDER_RESOURCE_UNAVAILABLE",
            Self::OutputLimit => "PROVIDER_OUTPUT_LIMIT",
            Self::OutputIncomplete => "PROVIDER_OUTPUT_INCOMPLETE",
            Self::FinishError => "PROVIDER_FINISH_ERROR",
            Self::Deadline => "PROVIDER_DEADLINE",
            Self::TerminalError => "PROVIDER_TERMINAL_ERROR",
            Self::InvalidTurn => "PROVIDER_INVALID_TURN",
            Self::BudgetExceeded => "RUN_BUDGET_EXCEEDED",
        }
    }

    pub fn is_retryable(self) -> bool {
        matches!(
            self,
            Self::RateLimited
                | Self::TransientHttp
                | Self::TransientTransport
                | Self::StreamClosed
                | Self::InvalidToolCall
                | Self::EmptyResponse
                | Self::MalformedResponse
                | Self::ResourceUnavailable
        )
    }
}

/// Sanitizes a bounded upstream machine identifier (error code, error type,
/// parameter path, or request ID) so free-form prose or secrets never cross
/// into structured metadata or logs.
pub fn sanitize_error_identifier(raw: &str, max_len: usize) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > max_len {
        return None;
    }
    if trimmed.bytes().all(|byte| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b':' | b'[' | b']')
    }) {
        Some(trimmed.to_string())
    } else {
        None
    }
}

/// Sanitized upstream protocol diagnostics attached to a [`ProviderError`].
/// Boxed inside `ProviderError` to keep `Result<_, ProviderError>` compact on the stack.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct UpstreamErrorDetails {
    pub code: Option<String>,
    pub kind: Option<String>,
    pub param: Option<String>,
    pub request_id: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq, Error)]
#[error("{message}")]
pub struct ProviderError {
    pub message: String,
    pub code: ProviderErrorCode,
    pub http_status: Option<u16>,
    pub retry_after: Option<Duration>,
    pub upstream: Option<Box<UpstreamErrorDetails>>,
}

impl ProviderError {
    pub fn message(message: impl Into<String>) -> Self {
        Self::new(ProviderErrorCode::Other, message)
    }

    pub fn new(code: ProviderErrorCode, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code,
            http_status: None,
            retry_after: None,
            upstream: None,
        }
    }

    pub fn cancelled() -> Self {
        Self::new(ProviderErrorCode::Cancelled, "Run was cancelled.")
    }

    pub fn with_http_status(mut self, status: u16) -> Self {
        self.http_status = Some(status);
        self.code = match status {
            429 => ProviderErrorCode::RateLimited,
            408 | 500 | 502 | 503 | 504 => ProviderErrorCode::TransientHttp,
            _ => ProviderErrorCode::Http,
        };
        self
    }

    pub fn with_retry_after(mut self, retry_after: Option<Duration>) -> Self {
        self.retry_after = retry_after;
        self
    }

    fn upstream_mut(&mut self) -> &mut UpstreamErrorDetails {
        self.upstream
            .get_or_insert_with(|| Box::new(UpstreamErrorDetails::default()))
    }

    pub fn with_upstream_code(mut self, upstream_code: Option<String>) -> Self {
        let sanitized = upstream_code
            .as_deref()
            .and_then(|value| sanitize_error_identifier(value, 96));
        if let Some(code) = sanitized {
            self.upstream_mut().code = Some(code);
        } else if let Some(details) = self.upstream.as_mut() {
            details.code = None;
        }
        self
    }

    pub fn with_upstream_type(mut self, upstream_type: Option<String>) -> Self {
        let sanitized = upstream_type
            .as_deref()
            .and_then(|value| sanitize_error_identifier(value, 96));
        if let Some(kind) = sanitized {
            self.upstream_mut().kind = Some(kind);
        } else if let Some(details) = self.upstream.as_mut() {
            details.kind = None;
        }
        self
    }

    pub fn with_upstream_param(mut self, upstream_param: Option<String>) -> Self {
        let sanitized = upstream_param
            .as_deref()
            .and_then(|value| sanitize_error_identifier(value, 96));
        if let Some(param) = sanitized {
            self.upstream_mut().param = Some(param);
        } else if let Some(details) = self.upstream.as_mut() {
            details.param = None;
        }
        self
    }

    pub fn with_request_id(mut self, request_id: Option<String>) -> Self {
        let sanitized = request_id
            .as_deref()
            .and_then(|value| sanitize_error_identifier(value, 128));
        if let Some(id) = sanitized {
            self.upstream_mut().request_id = Some(id);
        } else if let Some(details) = self.upstream.as_mut() {
            details.request_id = None;
        }
        self
    }

    pub fn upstream_code(&self) -> Option<&str> {
        self.upstream.as_deref().and_then(|d| d.code.as_deref())
    }

    pub fn upstream_type(&self) -> Option<&str> {
        self.upstream.as_deref().and_then(|d| d.kind.as_deref())
    }

    pub fn upstream_param(&self) -> Option<&str> {
        self.upstream.as_deref().and_then(|d| d.param.as_deref())
    }

    pub fn request_id(&self) -> Option<&str> {
        self.upstream
            .as_deref()
            .and_then(|d| d.request_id.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_is_independent_of_display_text() {
        let message = "PROVIDER_STREAM_CLOSED: merely quoted by a remote server";
        let plain = ProviderError::message(message);
        assert_eq!(plain.code, ProviderErrorCode::Other);
        assert!(!plain.code.is_retryable());
        let structured = ProviderError::new(ProviderErrorCode::StreamClosed, "localized failure");
        assert!(structured.code.is_retryable());
        assert_eq!(structured.to_string(), "localized failure");
        assert_eq!(plain.to_string(), message);
        assert_eq!(
            ProviderError::cancelled().code,
            ProviderErrorCode::Cancelled
        );
    }

    #[test]
    fn http_metadata_classifies_rate_limits_and_transient_statuses() {
        for (status, code, retryable) in [
            (429, ProviderErrorCode::RateLimited, true),
            (503, ProviderErrorCode::TransientHttp, true),
            (401, ProviderErrorCode::Http, false),
            (400, ProviderErrorCode::Http, false),
        ] {
            let error = ProviderError::message("redacted")
                .with_http_status(status)
                .with_retry_after(Some(Duration::from_secs(2)));
            assert_eq!(error.code, code);
            assert_eq!(error.http_status, Some(status));
            assert_eq!(error.retry_after, Some(Duration::from_secs(2)));
            assert_eq!(error.code.is_retryable(), retryable);
            assert_eq!(error.to_string(), "redacted");
        }
    }

    #[test]
    fn upstream_metadata_accepts_safe_identifiers_and_rejects_prose() {
        let error = ProviderError::new(ProviderErrorCode::TransientHttp, "stream failed")
            .with_upstream_code(Some("server_error".to_string()))
            .with_upstream_type(Some("invalid_request_error".to_string()))
            .with_upstream_param(Some("input[0].tools".to_string()))
            .with_request_id(Some("req_abc-123.xyz".to_string()));
        assert_eq!(error.upstream_code(), Some("server_error"));
        assert_eq!(error.upstream_type(), Some("invalid_request_error"));
        assert_eq!(error.upstream_param(), Some("input[0].tools"));
        assert_eq!(error.request_id(), Some("req_abc-123.xyz"));

        let unsafe_err = ProviderError::new(ProviderErrorCode::FinishError, "stream failed")
            .with_upstream_code(Some("secret prompt text with spaces".to_string()))
            .with_request_id(Some("a".repeat(200)));
        assert!(unsafe_err.upstream_code().is_none());
        assert!(unsafe_err.request_id().is_none());
    }
}
