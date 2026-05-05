//! [`LocalAgent`]: a thin wrapper over an [`LlmClient`] that owns the
//! conversation history and produces a single streaming reply per turn.
//!
//! Phase 1: text-only. No tools, no skills, no system-prompt assembly,
//! no compaction. Those land in later phases as composed concerns.

use std::sync::Arc;

use crate::error::LocalAgentError;
use crate::llm::{ChatMessage, ChatStream, LlmClient};

#[derive(Debug, Clone)]
pub struct LocalAgentConfig {
    /// Model name passed straight through to the backend (e.g. `"llama3.1"`).
    pub model: String,
    /// Optional system prompt; injected as the first message of every turn.
    pub system_prompt: Option<String>,
}

impl LocalAgentConfig {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            system_prompt: None,
        }
    }

    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(prompt.into());
        self
    }
}

pub struct LocalAgent {
    client: Arc<dyn LlmClient>,
    config: LocalAgentConfig,
    history: Vec<ChatMessage>,
}

impl LocalAgent {
    pub fn new(client: Arc<dyn LlmClient>, config: LocalAgentConfig) -> Self {
        Self {
            client,
            config,
            history: Vec::new(),
        }
    }

    /// Append a user message and start a streaming reply.
    ///
    /// The returned stream yields incremental chunks. Caller is responsible for
    /// accumulating the assistant text and calling [`Self::commit_assistant`]
    /// once the stream completes — we don't auto-append to history here so the
    /// caller can decide what happens on cancel/error.
    pub async fn send(&mut self, user_message: impl Into<String>) -> Result<ChatStream, LocalAgentError> {
        self.history.push(ChatMessage::user(user_message));
        let messages = self.compose_messages();
        self.client.chat(&self.config.model, &messages).await
    }

    /// Persist the full assistant reply to history. Call once the stream
    /// returned by [`Self::send`] has completed and you have the accumulated text.
    pub fn commit_assistant(&mut self, full_reply: String) {
        self.history.push(ChatMessage::assistant(full_reply));
    }

    pub fn history(&self) -> &[ChatMessage] {
        &self.history
    }

    pub fn clear_history(&mut self) {
        self.history.clear();
    }

    fn compose_messages(&self) -> Vec<ChatMessage> {
        let mut out = Vec::with_capacity(self.history.len() + 1);
        if let Some(system) = &self.config.system_prompt {
            out.push(ChatMessage::system(system.clone()));
        }
        out.extend(self.history.iter().cloned());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{ChatRole, StreamChunk, StreamItem};
    use async_trait::async_trait;
    use futures::StreamExt;
    use std::sync::Mutex;

    /// Records the messages it was called with and replays a canned response.
    struct MockClient {
        captured: Mutex<Option<(String, Vec<ChatMessage>)>>,
        canned: Vec<&'static str>,
    }

    #[async_trait]
    impl LlmClient for MockClient {
        async fn chat(
            &self,
            model: &str,
            messages: &[ChatMessage],
        ) -> Result<ChatStream, LocalAgentError> {
            *self.captured.lock().unwrap() = Some((model.to_string(), messages.to_vec()));
            let n = self.canned.len();
            let chunks = self.canned.clone();
            let stream = futures::stream::iter(chunks.into_iter().enumerate().map(move |(i, c)| {
                let done = i + 1 == n;
                Ok(StreamChunk {
                    delta: c.to_string(),
                    done,
                    ..Default::default()
                }) as StreamItem
            }));
            Ok(Box::pin(stream))
        }
    }

    #[tokio::test]
    async fn send_appends_user_message_and_forwards_to_client() {
        let mock = Arc::new(MockClient {
            captured: Mutex::new(None),
            canned: vec!["hello", " world"],
        });
        let mut agent = LocalAgent::new(
            mock.clone(),
            LocalAgentConfig::new("test-model").with_system_prompt("be helpful"),
        );
        let mut stream = agent.send("hi there").await.unwrap();

        let mut accumulated = String::new();
        let mut saw_done = false;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.unwrap();
            accumulated.push_str(&chunk.delta);
            if chunk.done {
                saw_done = true;
            }
        }
        assert_eq!(accumulated, "hello world");
        assert!(saw_done);

        let captured = mock.captured.lock().unwrap().clone().expect("client called");
        assert_eq!(captured.0, "test-model");
        assert_eq!(captured.1.len(), 2, "system + user message");
        assert_eq!(captured.1[0].role, ChatRole::System);
        assert_eq!(captured.1[1].role, ChatRole::User);
        assert_eq!(captured.1[1].content, "hi there");

        agent.commit_assistant(accumulated);
        assert_eq!(agent.history().len(), 2);
        assert_eq!(agent.history()[1].role, ChatRole::Assistant);
    }

    #[tokio::test]
    async fn no_system_prompt_means_no_system_message() {
        let mock = Arc::new(MockClient {
            captured: Mutex::new(None),
            canned: vec!["ok"],
        });
        let mut agent = LocalAgent::new(mock.clone(), LocalAgentConfig::new("m"));
        let mut stream = agent.send("hi").await.unwrap();
        while stream.next().await.is_some() {}

        let captured = mock.captured.lock().unwrap().clone().unwrap();
        assert_eq!(captured.1.len(), 1);
        assert_eq!(captured.1[0].role, ChatRole::User);
    }
}
