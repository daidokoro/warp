use thiserror::Error;

#[derive(Debug, Error)]
pub enum LocalAgentError {
    #[error("HTTP request failed: {0}")]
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
