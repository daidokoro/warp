use std::pin::Pin;

use async_trait::async_trait;
use futures::Stream;
use serde::{Deserialize, Serialize};

use crate::error::LocalAgentError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

/// One image attached to a chat message. Carries the base64-encoded payload
/// and a MIME type so adapters that need explicit type info (e.g. Gemini's
/// `inlineData.mimeType`) can serialize correctly. Ollama only consumes the
/// `data` field.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageAttachment {
    /// Base64-encoded bytes (no `data:` prefix).
    pub data: String,
    /// IANA MIME type, e.g. `image/png`, `image/jpeg`.
    pub mime_type: String,
}

impl ImageAttachment {
    pub fn new(data: impl Into<String>, mime_type: impl Into<String>) -> Self {
        Self {
            data: data.into(),
            mime_type: mime_type.into(),
        }
    }
}

/// One message in a chat conversation as sent to / received from a backend.
///
/// Field shape mirrors the OpenAI / Ollama chat schema so we can round-trip
/// directly without an additional translation layer:
/// - assistant turns may carry `tool_calls`
/// - tool turns must carry `tool_call_id` correlating to a previously-issued
///   call (and conventionally `name` too)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Image attachments. Ollama accepts these on user / assistant messages
    /// for vision-capable models (llama3.2-vision, qwen2.5-vl, etc.); Gemini
    /// emits them as `inlineData` parts. Non-multimodal models silently
    /// ignore the field — sending it is safe.
    ///
    /// Wire format: serialized as a flat `["<base64>"]` array (Ollama's
    /// shape) via [`serialize_images_flat`]. The Gemini adapter inspects
    /// the field structurally, not through serde, so it gets full
    /// mime-type info.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        serialize_with = "serialize_images_flat",
        deserialize_with = "deserialize_images_flexible"
    )]
    pub images: Vec<ImageAttachment>,
}

fn serialize_images_flat<S>(images: &[ImageAttachment], serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    use serde::ser::SerializeSeq;
    let mut seq = serializer.serialize_seq(Some(images.len()))?;
    for img in images {
        seq.serialize_element(&img.data)?;
    }
    seq.end()
}

fn deserialize_images_flexible<'de, D>(deserializer: D) -> Result<Vec<ImageAttachment>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    // Accept either a flat `["base64"]` (legacy / Ollama wire) or a structured
    // `[{data, mime_type}]` (current). Used for restoring conversation state
    // from disk where older snapshots used the flat shape.
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Wire {
        Flat(String),
        Structured(ImageAttachment),
    }
    let wire: Vec<Wire> = Vec::deserialize(deserializer)?;
    Ok(wire
        .into_iter()
        .map(|w| match w {
            Wire::Flat(s) => ImageAttachment::new(s, "image/png"),
            Wire::Structured(a) => a,
        })
        .collect())
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            images: Vec::new(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            images: Vec::new(),
        }
    }

    /// Build a user message attaching base64-encoded PNG images (legacy
    /// helper — preserved for the existing path that pulls images out of the
    /// user's prompt context, where everything is normalized to PNG). New
    /// callers with mixed types should use [`Self::user_with_image_attachments`].
    pub fn user_with_images(content: impl Into<String>, images: Vec<String>) -> Self {
        Self::user_with_image_attachments(
            content,
            images
                .into_iter()
                .map(|d| ImageAttachment::new(d, "image/png"))
                .collect(),
        )
    }

    pub fn user_with_image_attachments(
        content: impl Into<String>,
        images: Vec<ImageAttachment>,
    ) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            images,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            images: Vec::new(),
        }
    }

    /// Build an assistant message that wants to call one or more tools.
    pub fn assistant_tool_calls(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            tool_calls,
            tool_call_id: None,
            name: None,
            images: Vec::new(),
        }
    }

    /// Build a tool-result message. `tool_call_id` must match the id of the
    /// `ToolCall` from the assistant turn that requested this execution.
    pub fn tool_result(
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: ChatRole::Tool,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
            name: Some(name.into()),
            images: Vec::new(),
        }
    }
}

/// A request from the model to invoke a tool.
///
/// `arguments` is JSON object data (not a stringified blob) — Ollama returns
/// it parsed already; we do the same so callers don't have to re-parse.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// Stable identifier the model can use to correlate a tool result back
    /// to this call. Ollama does not always provide an id; if missing on the
    /// wire, the client synthesizes one.
    #[serde(default)]
    pub id: String,
    pub function: ToolFunctionCall,
    /// Opaque blob Gemini 2.5+ thinking models attach to function-call parts.
    /// Must be echoed back unchanged on the assistant turn that contains this
    /// call when the next request is sent, otherwise Gemini rejects the
    /// request with `INVALID_ARGUMENT: Function call is missing a
    /// thought_signature`. Other backends ignore the field — `skip_serializing_if`
    /// keeps it out of their wire payloads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunctionCall {
    pub name: String,
    #[serde(default)]
    pub arguments: serde_json::Value,
}

/// A tool advertisement sent to the model. Schema-shaped per OpenAI's
/// function-calling spec (the same shape Ollama accepts).
#[derive(Debug, Clone, Serialize)]
pub struct ToolDef {
    /// Always `"function"` for now; placeholder for future variants.
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: ToolFunctionDef,
}

impl ToolDef {
    pub fn function(function: ToolFunctionDef) -> Self {
        Self {
            kind: "function",
            function,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolFunctionDef {
    pub name: String,
    pub description: String,
    /// JSON Schema describing the arguments object.
    pub parameters: serde_json::Value,
}

/// One incremental piece of a streaming response.
#[derive(Debug, Clone, Default)]
pub struct StreamChunk {
    /// New text appended to the assistant message in this chunk. Empty on the
    /// final terminator chunk and on chunks that only carry tool calls.
    pub delta: String,
    /// Tool calls the model wants to make. Typically arrive on the terminator
    /// chunk — Ollama emits the full tool_calls list once the assistant turn
    /// resolves into a tool-use decision rather than a text reply.
    pub tool_calls: Vec<ToolCall>,
    /// `true` only on the terminator chunk.
    pub done: bool,
}

pub type StreamItem = Result<StreamChunk, LocalAgentError>;

#[cfg(not(target_family = "wasm"))]
pub type ChatStream = Pin<Box<dyn Stream<Item = StreamItem> + Send + 'static>>;
#[cfg(target_family = "wasm")]
pub type ChatStream = Pin<Box<dyn Stream<Item = StreamItem>>>;

/// A backend that can hold a streaming chat conversation, optionally with
/// tool-use support.
#[async_trait]
pub trait LlmClient: Send + Sync {
    async fn chat(
        &self,
        model: &str,
        messages: &[ChatMessage],
    ) -> Result<ChatStream, LocalAgentError>;

    /// Same as [`Self::chat`] plus a list of tools the model may invoke.
    /// Default implementation ignores tools and falls back to plain chat —
    /// override if the backend supports tool calling.
    async fn chat_with_tools(
        &self,
        model: &str,
        messages: &[ChatMessage],
        tools: &[ToolDef],
    ) -> Result<ChatStream, LocalAgentError> {
        let _ = tools;
        self.chat(model, messages).await
    }
}
