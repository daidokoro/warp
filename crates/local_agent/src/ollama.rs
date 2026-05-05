//! [`LlmClient`] implementation against an Ollama server (`/api/chat`).
//!
//! Ollama returns newline-delimited JSON; each line is one delta. The
//! terminator line carries `"done": true` plus optional final stats.

use async_trait::async_trait;
use futures::stream::StreamExt;
use serde::{Deserialize, Serialize};
use url::Url;
use uuid::Uuid;

use crate::error::LocalAgentError;
use crate::llm::{
    ChatMessage, ChatStream, LlmClient, StreamChunk, ToolCall, ToolDef, ToolFunctionCall,
};

const DEFAULT_BASE_URL: &str = "http://localhost:11434";

#[derive(Debug, Clone)]
pub struct OllamaConfig {
    pub base_url: Url,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            base_url: Url::parse(DEFAULT_BASE_URL).expect("default base URL parses"),
        }
    }
}

impl OllamaConfig {
    pub fn with_base_url(base_url: &str) -> Result<Self, LocalAgentError> {
        Ok(Self {
            base_url: Url::parse(base_url)?,
        })
    }

    pub fn chat_endpoint(&self) -> Result<Url, LocalAgentError> {
        Ok(self.base_url.join("api/chat")?)
    }
}

#[derive(Debug, Clone)]
pub struct OllamaClient {
    config: OllamaConfig,
    http: reqwest::Client,
}

impl OllamaClient {
    pub fn new(config: OllamaConfig) -> Result<Self, LocalAgentError> {
        let http = reqwest::Client::builder().build()?;
        Ok(Self { config, http })
    }

    /// Query `GET /api/tags` for the list of locally-installed Ollama models.
    /// Returns names, sizes (bytes), and modification timestamps so callers
    /// can render a useful summary.
    pub async fn list_models(&self) -> Result<Vec<OllamaModelInfo>, LocalAgentError> {
        let url = self.config.base_url.join("api/tags")?;
        let response = self.http.get(url).send().await?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(LocalAgentError::BackendStatus {
                status: status.as_u16(),
                body: text,
            });
        }
        let parsed: TagsResponse = response.json().await?;
        Ok(parsed.models)
    }
}

/// Metadata for one locally-installed Ollama model. Matches the shape of
/// entries in the `/api/tags` response.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OllamaModelInfo {
    pub name: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub modified_at: String,
}

#[derive(Deserialize)]
struct TagsResponse {
    #[serde(default)]
    models: Vec<OllamaModelInfo>,
}

#[derive(Debug, Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    stream: bool,
    #[serde(skip_serializing_if = "<[ToolDef]>::is_empty")]
    tools: &'a [ToolDef],
}

#[derive(Debug, Deserialize)]
struct ChatResponseLine {
    #[serde(default)]
    message: Option<ResponseMessage>,
    #[serde(default)]
    done: bool,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ResponseMessage {
    #[serde(default)]
    content: String,
    /// Ollama returns this on the assistant turn that wants to call tools.
    /// Each entry has `function: { name, arguments }`; we synthesize an `id`
    /// since Ollama does not include one.
    #[serde(default)]
    tool_calls: Vec<RawToolCall>,
}

#[derive(Debug, Deserialize)]
struct RawToolCall {
    #[serde(default)]
    id: Option<String>,
    function: ToolFunctionCall,
}

#[async_trait]
impl LlmClient for OllamaClient {
    async fn chat(
        &self,
        model: &str,
        messages: &[ChatMessage],
    ) -> Result<ChatStream, LocalAgentError> {
        self.chat_with_tools(model, messages, &[]).await
    }

    async fn chat_with_tools(
        &self,
        model: &str,
        messages: &[ChatMessage],
        tools: &[ToolDef],
    ) -> Result<ChatStream, LocalAgentError> {
        let url = self.config.chat_endpoint()?;
        let body = ChatRequest {
            model,
            messages,
            stream: true,
            tools,
        };

        let response = self.http.post(url).json(&body).send().await?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(LocalAgentError::BackendStatus {
                status: status.as_u16(),
                body: text,
            });
        }

        // Stream is newline-delimited JSON. Reassemble lines across byte
        // chunks because reqwest hands us arbitrary buffer boundaries.
        let byte_stream = response.bytes_stream();
        let stream = ndjson_stream(byte_stream).filter_map(|result| async move {
            match result {
                Err(e) => Some(Err(e)),
                Ok(line) => match serde_json::from_str::<ChatResponseLine>(&line) {
                    Err(e) => Some(Err(LocalAgentError::Decode(e))),
                    Ok(parsed) => {
                        if let Some(err) = parsed.error {
                            return Some(Err(LocalAgentError::BackendStatus {
                                status: 200,
                                body: err,
                            }));
                        }
                        let (delta, tool_calls) = match parsed.message {
                            Some(m) => (m.content, finalize_tool_calls(m.tool_calls)),
                            None => (String::new(), Vec::new()),
                        };
                        // Suppress empty non-terminal chunks with no signal.
                        if !parsed.done && delta.is_empty() && tool_calls.is_empty() {
                            return None;
                        }
                        Some(Ok(StreamChunk {
                            delta,
                            tool_calls,
                            done: parsed.done,
                        }))
                    }
                },
            }
        });

        Ok(Box::pin(stream))
    }
}

/// Synthesize a stable id for any tool call the model didn't id itself.
fn finalize_tool_calls(raw: Vec<RawToolCall>) -> Vec<ToolCall> {
    raw.into_iter()
        .map(|r| ToolCall {
            id: r.id.filter(|s| !s.is_empty()).unwrap_or_else(|| {
                // Caller-side id is sufficient for correlation — Ollama
                // doesn't enforce a particular format.
                format!("call_{}", Uuid::new_v4().simple())
            }),
            function: r.function,
            thought_signature: None,
        })
        .collect()
}

/// Reframe a byte stream into one item per `\n`-terminated line.
fn ndjson_stream<S>(input: S) -> impl futures::Stream<Item = Result<String, LocalAgentError>>
where
    S: futures::Stream<Item = reqwest::Result<bytes::Bytes>> + Send + 'static,
{
    use futures::stream::unfold;

    struct State<S> {
        upstream: S,
        buf: Vec<u8>,
        finished: bool,
    }

    let state = State {
        upstream: Box::pin(input),
        buf: Vec::new(),
        finished: false,
    };

    unfold(state, |mut state| async move {
        loop {
            // Emit any buffered complete line first.
            if let Some(pos) = state.buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = state.buf.drain(..=pos).collect();
                let line = match std::str::from_utf8(&line_bytes[..line_bytes.len() - 1]) {
                    Ok(s) => s.trim().to_string(),
                    Err(_) => continue,
                };
                if line.is_empty() {
                    continue;
                }
                return Some((Ok(line), state));
            }

            if state.finished {
                // Flush any trailing partial line as the last item.
                if !state.buf.is_empty() {
                    let line = std::str::from_utf8(&state.buf)
                        .map(|s| s.trim().to_string())
                        .unwrap_or_default();
                    state.buf.clear();
                    if !line.is_empty() {
                        return Some((Ok(line), state));
                    }
                }
                return None;
            }

            match state.upstream.next().await {
                Some(Ok(chunk)) => state.buf.extend_from_slice(&chunk),
                Some(Err(e)) => return Some((Err(LocalAgentError::Http(e)), state)),
                None => state.finished = true,
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_endpoint_appends_path() {
        let cfg = OllamaConfig::default();
        assert_eq!(
            cfg.chat_endpoint().unwrap().as_str(),
            "http://localhost:11434/api/chat"
        );
    }

    #[test]
    fn config_with_custom_base_url() {
        let cfg = OllamaConfig::with_base_url("http://192.168.1.50:11434").unwrap();
        assert_eq!(
            cfg.chat_endpoint().unwrap().as_str(),
            "http://192.168.1.50:11434/api/chat"
        );
    }
}
