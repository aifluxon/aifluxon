use std::fmt::{Display, Formatter};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AuthErrorKind {
    Configuration,
    Browser,
    CallbackBind,
    CallbackTimeout,
    CallbackProtocol,
    StateMismatch,
    TokenExchange,
    TokenRefresh,
    AuthenticationRequired,
    AccountSelectionRequired,
    AccountNotFound,
    CredentialStore,
    CredentialStoreUnavailable,
    CredentialStoreLocked,
    CredentialCorrupted,
    UnsupportedPlatform,
    Cancelled,
    Network,
}

impl AuthErrorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Configuration => "Configuration",
            Self::Browser => "Browser",
            Self::CallbackBind => "CallbackBind",
            Self::CallbackTimeout => "CallbackTimeout",
            Self::CallbackProtocol => "CallbackProtocol",
            Self::StateMismatch => "StateMismatch",
            Self::TokenExchange => "TokenExchange",
            Self::TokenRefresh => "TokenRefresh",
            Self::AuthenticationRequired => "AuthenticationRequired",
            Self::AccountSelectionRequired => "AccountSelectionRequired",
            Self::AccountNotFound => "AccountNotFound",
            Self::CredentialStore => "CredentialStore",
            Self::CredentialStoreUnavailable => "CredentialStoreUnavailable",
            Self::CredentialStoreLocked => "CredentialStoreLocked",
            Self::CredentialCorrupted => "CredentialCorrupted",
            Self::UnsupportedPlatform => "UnsupportedPlatform",
            Self::Cancelled => "Cancelled",
            Self::Network => "Network",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub struct AuthError {
    kind: AuthErrorKind,
    message: String,
}

impl AuthError {
    pub fn new(kind: AuthErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: sanitize_secrets(message.into()),
        }
    }

    pub fn kind(&self) -> AuthErrorKind {
        self.kind
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl Display for AuthError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

pub(crate) fn sanitize_secrets(message: String) -> String {
    let mut sanitized = redact_bearer_tokens(message);
    for needle in [
        "refresh_token",
        "access_token",
        "id_token",
        "code_verifier",
        "authorization_code",
    ] {
        if sanitized.contains(needle) {
            sanitized = sanitized.replace(needle, "[redacted]");
        }
    }
    sanitized
}

fn redact_bearer_tokens(input: String) -> String {
    const PREFIX: &[u8] = b"bearer ";
    let bytes = input.as_bytes();
    if bytes.len() <= PREFIX.len() {
        return input;
    }
    let mut out: Option<String> = None;
    let mut last_copied = 0;
    let mut i = 0;
    while i + PREFIX.len() <= bytes.len() {
        if bytes[i..i + PREFIX.len()].eq_ignore_ascii_case(PREFIX) {
            let token_start = i + PREFIX.len();
            let mut token_end = token_start;
            while token_end < bytes.len()
                && !bytes[token_end].is_ascii_whitespace()
                && !matches!(
                    bytes[token_end],
                    b'"' | b'\'' | b',' | b';' | b')' | b'}' | b']'
                )
            {
                token_end += 1;
            }
            if token_end > token_start {
                let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
                buf.push_str(&input[last_copied..token_start]);
                buf.push_str("[redacted]");
                last_copied = token_end;
                i = token_end;
                continue;
            }
        }
        i += 1;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&input[last_copied..]);
            buf
        }
        None => input,
    }
}

pub(crate) fn redact_known(message: impl Into<String>, secrets: &[&str]) -> String {
    let mut sanitized = message.into();
    let mut filtered: Vec<&str> = secrets
        .iter()
        .map(|s| s.trim())
        .filter(|s| s.len() >= 8)
        .collect();
    filtered.sort_unstable_by_key(|s| std::cmp::Reverse(s.len()));
    for secret in filtered {
        if sanitized.contains(secret) {
            sanitized = sanitized.replace(secret, "[redacted]");
        }
    }
    sanitize_secrets(sanitized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auth_error_redacts_known_secret_material() {
        let error = AuthError::new(
            AuthErrorKind::Network,
            redact_known(
                "failed Authorization: Bearer secret-token-value-1234",
                &["secret-token-value-1234"],
            ),
        );
        let text = error.to_string();
        assert!(!text.contains("secret-token-value-1234"));
        assert!(!text.contains("Bearer secret-token-value-1234"));

        let direct = AuthError::new(
            AuthErrorKind::Network,
            "failed Authorization: Bearer raw-unknown-token-999 while connecting",
        );
        assert!(!direct.to_string().contains("raw-unknown-token-999"));
        assert!(direct.to_string().contains("Bearer [redacted]"));
    }
}
