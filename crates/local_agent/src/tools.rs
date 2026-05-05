//! Provider-agnostic tool dispatch.
//!
//! The agent loop uses a [`ToolBroker`] to execute tool calls returned by the
//! LLM. Brokers are pluggable so that tests can stub them out and so the
//! actual integration with Warp's `BlocklistAIActionExecutor` can live in the
//! `app` crate (where the UI / model context is available) instead of here.

use async_trait::async_trait;

use crate::error::LocalAgentError;
use crate::llm::ToolCall;

/// Outcome of a tool dispatch.
#[derive(Debug, Clone)]
pub struct ToolResult {
    /// Stringified result fed back to the model as the `content` of a tool
    /// message. May contain stdout, structured output, or an error string.
    pub content: String,
    /// `true` if execution failed (tool errored, was denied, etc.). The
    /// content is still set — it carries the error explanation. The flag
    /// lets callers tag the message accordingly when relaying to the UI.
    pub is_error: bool,
}

impl ToolResult {
    pub fn ok(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
        }
    }

    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
        }
    }
}

/// A backend that can execute tool calls on behalf of the agent loop.
#[async_trait]
pub trait ToolBroker: Send + Sync {
    async fn dispatch(&self, call: ToolCall) -> Result<ToolResult, LocalAgentError>;
}

/// A broker that returns a placeholder result for any call. Used to wire up
/// and verify the loop end-to-end before the real executor integration lands.
pub struct StubToolBroker;

#[async_trait]
impl ToolBroker for StubToolBroker {
    async fn dispatch(&self, call: ToolCall) -> Result<ToolResult, LocalAgentError> {
        Ok(ToolResult::ok(format!(
            "[stub] tool `{}` invoked with arguments: {}",
            call.function.name, call.function.arguments
        )))
    }
}
