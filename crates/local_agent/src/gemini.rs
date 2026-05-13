//! [`LlmClient`] implementation against Google's Gemini API.
//!
//! Uses the public `generativelanguage.googleapis.com` endpoint. Auth via
//! API key query parameter. Streaming via SSE (`alt=sse`); each event carries
//! one JSON object with one or more candidate parts. We translate Gemini's
//! shape into the OpenAI/Ollama-flavored [`ChatMessage`] / [`ToolCall`] /
//! [`StreamChunk`] types so callers can stay backend-agnostic.
//!
//! Notable differences from Ollama that the adapter has to handle:
//! - Gemini's roles are `user` / `model` (not `assistant`) and there is no
//!   `system` role — system text goes in a separate `system_instruction` field.
//! - Tool calls arrive as `functionCall` parts; ids are not provided, so we
//!   synthesize one (same as Ollama).
//! - Tool results go back as a `user` message with `functionResponse` parts.
//! - Streaming is SSE-framed (`data: <json>\n\n`), not NDJSON.

use async_trait::async_trait;
use futures::stream::StreamExt;
use serde::{Deserialize, Serialize};
use url::Url;
use uuid::Uuid;

use crate::error::LocalAgentError;
use crate::llm::{
    ChatMessage, ChatRole, ChatStream, LlmClient, StreamChunk, ToolCall, ToolDef, ToolFunctionCall,
};

const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta/";

#[derive(Debug, Clone)]
pub struct GeminiConfig {
    pub base_url: Url,
    pub api_key: String,
}

impl GeminiConfig {
    pub fn new(api_key: impl Into<String>) -> Result<Self, LocalAgentError> {
        Ok(Self {
            base_url: Url::parse(DEFAULT_BASE_URL).expect("default base URL parses"),
            api_key: api_key.into(),
        })
    }

    pub fn with_base_url(api_key: impl Into<String>, base_url: &str) -> Result<Self, LocalAgentError> {
        // Ensure trailing slash so `base_url.join("models/...")` resolves
        // relative to the API root rather than replacing the last segment.
        let normalized = if base_url.ends_with('/') {
            base_url.to_string()
        } else {
            format!("{base_url}/")
        };
        Ok(Self {
            base_url: Url::parse(&normalized)?,
            api_key: api_key.into(),
        })
    }

    fn list_models_endpoint(&self) -> Result<Url, LocalAgentError> {
        let mut url = self.base_url.join("models")?;
        url.query_pairs_mut().append_pair("key", &self.api_key);
        Ok(url)
    }

    fn stream_generate_endpoint(&self, model: &str) -> Result<Url, LocalAgentError> {
        // Gemini uses `:streamGenerateContent` with method-style colon rather
        // than a traditional path segment.
        let mut url = self
            .base_url
            .join(&format!("models/{model}:streamGenerateContent"))?;
        url.query_pairs_mut()
            .append_pair("alt", "sse")
            .append_pair("key", &self.api_key);
        Ok(url)
    }
}

#[derive(Debug, Clone)]
pub struct GeminiClient {
    config: GeminiConfig,
    http: reqwest::Client,
}

impl GeminiClient {
    pub fn new(config: GeminiConfig) -> Result<Self, LocalAgentError> {
        // Sensible timeouts so a slow / hung Google endpoint doesn't pin the
        // agent stream indefinitely. The streaming connection itself is held
        // open well past `timeout`; we only cap connect + read-of-first-byte.
        let http = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .read_timeout(std::time::Duration::from_secs(60))
            .build()?;
        Ok(Self { config, http })
    }

    /// `GET /models` — returns models exposing `generateContent`. Filters
    /// out embedding / vision-only / experimental endpoints we can't drive
    /// from the chat path.
    pub async fn list_models(&self) -> Result<Vec<GeminiModelInfo>, LocalAgentError> {
        let url = self.config.list_models_endpoint()?;
        let response = self.http.get(url).send().await?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(LocalAgentError::BackendStatus {
                status: status.as_u16(),
                body: text,
            });
        }
        let parsed: ListModelsResponse = response.json().await?;
        let mut filtered: Vec<GeminiModelInfo> = parsed
            .models
            .into_iter()
            .filter(|m| {
                m.supported_generation_methods
                    .iter()
                    .any(|method| method == "generateContent")
            })
            .collect();
        // The wire format is `models/<name>` — strip the prefix so the picker
        // shows e.g. `gemini-1.5-flash` rather than `models/gemini-1.5-flash`.
        for m in &mut filtered {
            if let Some(rest) = m.name.strip_prefix("models/") {
                m.name = rest.to_string();
            }
        }
        Ok(filtered)
    }
}

/// Metadata for one Gemini model. Matches `/models` response entries.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GeminiModelInfo {
    /// e.g. `gemini-1.5-flash` (after stripping the `models/` prefix).
    pub name: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default, rename = "supportedGenerationMethods")]
    pub supported_generation_methods: Vec<String>,
}

#[derive(Deserialize)]
struct ListModelsResponse {
    #[serde(default)]
    models: Vec<GeminiModelInfo>,
}

#[async_trait]
impl LlmClient for GeminiClient {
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
        let url = self.config.stream_generate_endpoint(model)?;
        let body = build_request_body(messages, tools);

        let response = self
            .http
            .post(url)
            .header("content-type", "application/json")
            .json(&body)
            .send()
            .await?;
        let status = response.status();
        if !status.is_success() {
            let text = response.text().await.unwrap_or_default();
            return Err(LocalAgentError::BackendStatus {
                status: status.as_u16(),
                body: text,
            });
        }

        // Gemini SSE: events are `data: <json>\n\n`. We reframe the byte
        // stream into one JSON payload per event, then parse each into a
        // [`StreamChunk`]. Gemini does not always emit an explicit `done`
        // signal — we synthesize one when the upstream closes.
        let byte_stream = response.bytes_stream();
        let stream = sse_stream(byte_stream).filter_map(|result| async move {
            match result {
                SseItem::Done => Some(Ok(StreamChunk {
                    delta: String::new(),
                    tool_calls: Vec::new(),
                    done: true,
                })),
                SseItem::Error(e) => Some(Err(e)),
                SseItem::Data(payload) => match serde_json::from_str::<StreamGenerateResponse>(
                    &payload,
                ) {
                    Err(e) => Some(Err(LocalAgentError::Decode(e))),
                    Ok(parsed) => {
                        let chunk = chunk_from_response(parsed);
                        // Suppress empty non-terminal chunks just like Ollama.
                        if chunk.delta.is_empty() && chunk.tool_calls.is_empty() && !chunk.done {
                            return None;
                        }
                        Some(Ok(chunk))
                    }
                },
            }
        });

        Ok(Box::pin(stream))
    }
}

fn chunk_from_response(resp: StreamGenerateResponse) -> StreamChunk {
    let mut delta = String::new();
    let mut tool_calls = Vec::new();
    let mut done = false;

    for cand in resp.candidates {
        if let Some(content) = cand.content {
            for part in content.parts {
                if let Some(text) = part.text {
                    delta.push_str(&text);
                }
                if let Some(call) = part.function_call {
                    tool_calls.push(ToolCall {
                        id: format!("call_{}", Uuid::new_v4().simple()),
                        function: ToolFunctionCall {
                            name: call.name,
                            arguments: call.args.unwrap_or(serde_json::Value::Null),
                        },
                        // Gemini 2.5+ thinking models attach a signature
                        // to each function-call part. We must echo it back
                        // verbatim when sending the assistant turn into the
                        // next request — see [`build_request_body`].
                        thought_signature: part.thought_signature,
                    });
                }
            }
        }
        if cand.finish_reason.is_some() {
            done = true;
        }
    }

    StreamChunk {
        delta,
        tool_calls,
        done,
    }
}

fn build_request_body(messages: &[ChatMessage], tools: &[ToolDef]) -> serde_json::Value {
    let mut system_text = String::new();
    let mut contents: Vec<serde_json::Value> = Vec::new();

    for msg in messages {
        match msg.role {
            ChatRole::System => {
                if !system_text.is_empty() {
                    system_text.push_str("\n\n");
                }
                system_text.push_str(&msg.content);
            }
            ChatRole::User => {
                let mut parts: Vec<serde_json::Value> = Vec::new();
                if !msg.content.is_empty() {
                    parts.push(serde_json::json!({ "text": msg.content }));
                }
                for img in &msg.images {
                    parts.push(serde_json::json!({
                        "inlineData": {
                            "mimeType": img.mime_type,
                            "data": img.data,
                        }
                    }));
                }
                if !parts.is_empty() {
                    contents.push(serde_json::json!({
                        "role": "user",
                        "parts": parts,
                    }));
                }
            }
            ChatRole::Assistant => {
                let mut parts: Vec<serde_json::Value> = Vec::new();
                if !msg.content.is_empty() {
                    parts.push(serde_json::json!({ "text": msg.content }));
                }
                for tc in &msg.tool_calls {
                    let mut part = serde_json::json!({
                        "functionCall": {
                            "name": tc.function.name,
                            "args": tc.function.arguments,
                        }
                    });
                    // Echo the thoughtSignature back on the part so Gemini
                    // 2.5+ thinking models can resume their reasoning chain.
                    // Without this, follow-up requests after a tool call are
                    // rejected with INVALID_ARGUMENT.
                    if let Some(sig) = &tc.thought_signature {
                        if let Some(obj) = part.as_object_mut() {
                            obj.insert(
                                "thoughtSignature".to_string(),
                                serde_json::Value::String(sig.clone()),
                            );
                        }
                    }
                    parts.push(part);
                }
                if !parts.is_empty() {
                    contents.push(serde_json::json!({
                        "role": "model",
                        "parts": parts,
                    }));
                }
            }
            ChatRole::Tool => {
                // Gemini convention: tool results come back as a "user" turn
                // carrying functionResponse parts. The function name must
                // match what the model called — we stored it on the message.
                let name = msg.name.clone().unwrap_or_default();
                let response_obj = parse_tool_response(&msg.content);
                contents.push(serde_json::json!({
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "name": name,
                            "response": response_obj,
                        }
                    }],
                }));
            }
        }
    }

    let mut body = serde_json::json!({ "contents": contents });
    if !system_text.is_empty() {
        body["systemInstruction"] = serde_json::json!({
            "parts": [{ "text": system_text }],
        });
    }
    if !tools.is_empty() {
        let function_declarations: Vec<serde_json::Value> = tools
            .iter()
            .map(|t| {
                serde_json::json!({
                    "name": t.function.name,
                    "description": t.function.description,
                    "parameters": sanitize_for_gemini(&t.function.parameters),
                })
            })
            .collect();
        body["tools"] = serde_json::json!([{ "functionDeclarations": function_declarations }]);
    }
    body
}

/// Strip JSON Schema fields Gemini's function-declaration subset doesn't
/// accept. MCP servers routinely emit `$schema`, `additionalProperties`,
/// `$defs`, and other meta-fields that cause Gemini to 400 the request with
/// `INVALID_ARGUMENT: Unknown name "..." at 'tools[0].function_declarations'`.
/// Recurses into nested objects and arrays.
fn sanitize_for_gemini(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                if matches!(
                    k.as_str(),
                    "$schema" | "additionalProperties" | "$defs" | "$ref" | "$id" | "definitions"
                ) {
                    continue;
                }
                out.insert(k.clone(), sanitize_for_gemini(v));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(sanitize_for_gemini).collect())
        }
        other => other.clone(),
    }
}

/// Tool result content from the bridge is a stringified payload (often plain
/// text, sometimes JSON). Gemini expects a JSON object inside
/// `functionResponse.response`, so wrap raw text under a `result` key.
fn parse_tool_response(content: &str) -> serde_json::Value {
    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(content) {
        if parsed.is_object() {
            return parsed;
        }
    }
    serde_json::json!({ "result": content })
}

#[derive(Debug, Deserialize)]
struct StreamGenerateResponse {
    #[serde(default)]
    candidates: Vec<Candidate>,
}

#[derive(Debug, Deserialize)]
struct Candidate {
    #[serde(default)]
    content: Option<CandidateContent>,
    #[serde(default, rename = "finishReason")]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CandidateContent {
    #[serde(default)]
    parts: Vec<Part>,
}

#[derive(Debug, Deserialize)]
struct Part {
    #[serde(default)]
    text: Option<String>,
    #[serde(default, rename = "functionCall")]
    function_call: Option<FunctionCall>,
    /// Opaque blob attached to function-call parts on Gemini 2.5+ thinking
    /// models. We round-trip it back unchanged via [`ToolCall::thought_signature`].
    #[serde(default, rename = "thoughtSignature")]
    thought_signature: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FunctionCall {
    name: String,
    #[serde(default)]
    args: Option<serde_json::Value>,
}

enum SseItem {
    Data(String),
    Error(LocalAgentError),
    Done,
}

/// Reframe a byte stream into one [`SseItem`] per `data:` event. Yields a
/// final [`SseItem::Done`] when upstream closes so the caller can synthesize
/// a terminator chunk.
fn sse_stream<S>(input: S) -> impl futures::Stream<Item = SseItem>
where
    S: futures::Stream<Item = reqwest::Result<bytes::Bytes>> + Send + 'static,
{
    use futures::stream::unfold;

    struct State<S> {
        upstream: S,
        buf: Vec<u8>,
        finished: bool,
        emitted_done: bool,
    }

    let state = State {
        upstream: Box::pin(input),
        buf: Vec::new(),
        finished: false,
        emitted_done: false,
    };

    unfold(state, |mut state| async move {
        loop {
            // Try to extract a complete event from the buffer first. SSE
            // event boundary is a blank line — we accept either `\n\n` or
            // `\r\n\r\n` to be tolerant of CRLF servers.
            if let Some((event, rest_start)) = take_event_from_buf(&state.buf) {
                state.buf.drain(..rest_start);
                if let Some(payload) = extract_data_payload(&event) {
                    return Some((SseItem::Data(payload), state));
                }
                // Non-data lines (event:, id:, comments) — keep reading.
                continue;
            }

            if state.finished {
                if state.emitted_done {
                    return None;
                }
                state.emitted_done = true;
                return Some((SseItem::Done, state));
            }

            match state.upstream.next().await {
                Some(Ok(chunk)) => state.buf.extend_from_slice(&chunk),
                Some(Err(e)) => return Some((SseItem::Error(LocalAgentError::Http(e)), state)),
                None => state.finished = true,
            }
        }
    })
}

/// Find the first `\n\n` (or `\r\n\r\n`) and return the bytes up to it as a
/// String along with the index just past the terminator.
fn take_event_from_buf(buf: &[u8]) -> Option<(String, usize)> {
    let crlf = b"\r\n\r\n";
    let lf = b"\n\n";
    let (end, terminator_len) = match find_subslice(buf, crlf) {
        Some(idx) => (idx, crlf.len()),
        None => match find_subslice(buf, lf) {
            Some(idx) => (idx, lf.len()),
            None => return None,
        },
    };
    let event_bytes = &buf[..end];
    let event = std::str::from_utf8(event_bytes).ok()?.to_string();
    Some((event, end + terminator_len))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Concatenate all `data:` lines in an SSE event into one payload string.
/// Per the SSE spec, multiple `data:` lines in one event are joined by `\n`.
fn extract_data_payload(event: &str) -> Option<String> {
    let mut out = String::new();
    let mut had_data = false;
    for line in event.lines() {
        if let Some(rest) = line.strip_prefix("data:") {
            had_data = true;
            // Tolerate optional leading space.
            let trimmed = rest.strip_prefix(' ').unwrap_or(rest);
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(trimmed);
        }
    }
    had_data.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_models_endpoint_appends_key() {
        let cfg = GeminiConfig::new("KEY").unwrap();
        let url = cfg.list_models_endpoint().unwrap();
        assert!(url.as_str().contains("/models"));
        assert!(url.as_str().contains("key=KEY"));
    }

    #[test]
    fn stream_endpoint_appends_method_and_alt() {
        let cfg = GeminiConfig::new("KEY").unwrap();
        let url = cfg.stream_generate_endpoint("gemini-1.5-flash").unwrap();
        assert!(url
            .as_str()
            .contains("models/gemini-1.5-flash:streamGenerateContent"));
        assert!(url.as_str().contains("alt=sse"));
        assert!(url.as_str().contains("key=KEY"));
    }

    #[test]
    fn sse_extract_payload() {
        let event = "event: message\ndata: {\"a\":1}";
        assert_eq!(extract_data_payload(event), Some("{\"a\":1}".to_string()));
    }

    #[test]
    fn sse_extract_payload_multiline() {
        let event = "data: line1\ndata: line2";
        assert_eq!(
            extract_data_payload(event),
            Some("line1\nline2".to_string())
        );
    }

    #[test]
    fn build_request_body_extracts_system_instruction() {
        let msgs = vec![
            ChatMessage::system("be helpful"),
            ChatMessage::user("hello"),
        ];
        let body = build_request_body(&msgs, &[]);
        assert!(body.get("systemInstruction").is_some());
        assert_eq!(body["contents"].as_array().unwrap().len(), 1);
        assert_eq!(body["contents"][0]["role"], "user");
    }

    #[test]
    fn build_request_body_assistant_role_is_model() {
        let msgs = vec![
            ChatMessage::user("hi"),
            ChatMessage::assistant("hello back"),
        ];
        let body = build_request_body(&msgs, &[]);
        let contents = body["contents"].as_array().unwrap();
        assert_eq!(contents[0]["role"], "user");
        assert_eq!(contents[1]["role"], "model");
    }

    #[test]
    fn build_request_body_tool_result_becomes_function_response() {
        let msgs = vec![ChatMessage::tool_result(
            "call_1",
            "search",
            "{\"hits\":[]}",
        )];
        let body = build_request_body(&msgs, &[]);
        let parts = body["contents"][0]["parts"].as_array().unwrap();
        assert!(parts[0].get("functionResponse").is_some());
        assert_eq!(parts[0]["functionResponse"]["name"], "search");
    }

    #[test]
    fn sanitize_strips_unsupported_schema_fields() {
        let input = serde_json::json!({
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "filter": {
                    "type": "object",
                    "additionalProperties": true,
                    "properties": {
                        "name": { "type": "string" }
                    }
                }
            }
        });
        let cleaned = sanitize_for_gemini(&input);
        assert!(cleaned.get("$schema").is_none());
        assert!(cleaned.get("additionalProperties").is_none());
        assert!(cleaned["properties"]["filter"]
            .get("additionalProperties")
            .is_none());
        // Innocent fields survive.
        assert_eq!(cleaned["type"], "object");
        assert_eq!(
            cleaned["properties"]["filter"]["properties"]["name"]["type"],
            "string"
        );
    }

    #[test]
    fn parse_tool_response_wraps_plain_text() {
        let v = parse_tool_response("plain text");
        assert_eq!(v["result"], "plain text");
    }

    #[test]
    fn parse_tool_response_passes_through_object() {
        let v = parse_tool_response("{\"k\":\"v\"}");
        assert_eq!(v["k"], "v");
    }
}
