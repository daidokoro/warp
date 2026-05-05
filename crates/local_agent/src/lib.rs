//! A self-contained, fully local agent runtime.
//!
//! Phase 1 scope: a streaming chat client for [Ollama](https://ollama.com),
//! exposed behind a backend-agnostic [`LlmClient`] trait, plus a thin
//! [`LocalAgent`] wrapper that the rest of Warp will eventually drive.
//!
//! There is intentionally no integration with `warp_multi_agent_api` types in
//! this phase — the bridge that translates our internal stream into the proto
//! `ResponseEvent` shape lives in a follow-up phase.

pub mod agent;
pub mod error;
pub mod gemini;
pub mod llm;
pub mod ollama;
pub mod tools;

pub use agent::{LocalAgent, LocalAgentConfig};
pub use error::LocalAgentError;
pub use gemini::{GeminiClient, GeminiConfig, GeminiModelInfo};
pub use llm::{
    ChatMessage, ChatRole, ImageAttachment, LlmClient, StreamChunk, StreamItem, ToolCall, ToolDef,
    ToolFunctionCall, ToolFunctionDef,
};
pub use ollama::{OllamaClient, OllamaConfig, OllamaModelInfo};
pub use tools::{StubToolBroker, ToolBroker, ToolResult};
