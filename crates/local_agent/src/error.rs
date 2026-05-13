use std::error::Error as _;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum LocalAgentError {
    #[error("HTTP request failed: {} ({})", _0, describe_reqwest(_0))]
    Http(#[from] reqwest::Error),

    #[error("invalid base URL: {0}")]
    InvalidUrl(#[from] url::ParseError),

    #[error("failed to parse model response: {0}")]
    Decode(#[from] serde_json::Error),

    #[error("backend returned non-success status {status}: {body}")]
    BackendStatus { status: u16, body: String },

    #[error("stream ended unexpectedly")]
    UnexpectedEndOfStream,
}

/// Walk a reqwest error's source chain to produce a single string with all
/// the context. Without this, callers only see the top-level reqwest message
/// (e.g. "error sending request for url (...)") and lose the underlying
/// cause (timeout vs. dns vs. tls vs. connect-refused), making diagnosis
/// of transient failures much harder.
fn describe_reqwest(err: &reqwest::Error) -> String {
    let mut kind_tags: Vec<&'static str> = Vec::new();
    if err.is_timeout() {
        kind_tags.push("timeout");
    }
    if err.is_connect() {
        kind_tags.push("connect");
    }
    if err.is_request() {
        kind_tags.push("request");
    }
    if err.is_body() {
        kind_tags.push("body");
    }
    if err.is_decode() {
        kind_tags.push("decode");
    }
    if err.is_redirect() {
        kind_tags.push("redirect");
    }
    if err.is_status() {
        kind_tags.push("status");
    }

    let mut chain: Vec<String> = Vec::new();
    let mut source: Option<&dyn std::error::Error> = err.source();
    while let Some(s) = source {
        chain.push(s.to_string());
        source = s.source();
    }

    let mut out = String::new();
    if !kind_tags.is_empty() {
        out.push_str("kind=");
        out.push_str(&kind_tags.join("+"));
    }
    if !chain.is_empty() {
        if !out.is_empty() {
            out.push_str(", ");
        }
        out.push_str("caused by: ");
        out.push_str(&chain.join(" -> "));
    }
    if out.is_empty() {
        out.push_str("no further detail");
    }
    out
}
