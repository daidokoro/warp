//! Settings for the local Ollama agent backend.
//!
//! These settings persist via Warp's main `settings.toml` (under
//! `agents.warp_agent.local_agent.*`). The bridge in
//! `app/src/ai/agent/api/impl.rs` reads them at request time so changes take
//! effect on the next agent call without needing a restart.

use settings::{define_settings_group, RespectUserSyncSetting, SupportedPlatforms, SyncToCloud};

define_settings_group!(LocalAgentSettings, settings: [
    // Master switch for the local agent. When `true`, agent panel
    // requests route to the configured local provider instead of Warp's cloud.
    enabled: LocalAgentEnabled {
        type: bool,
        default: false,
        supported_platforms: SupportedPlatforms::ALL,
        sync_to_cloud: SyncToCloud::Globally(RespectUserSyncSetting::No),
        private: false,
        toml_path: "agents.warp_agent.local_agent.enabled",
        description: "Route agent requests to a local provider instead of Warp's cloud.",
    },
    // Which local backend to use: "ollama" or "gemini". Other values fall
    // back to Ollama with a warning.
    provider: LocalAgentProvider {
        type: String,
        default: String::from("ollama"),
        supported_platforms: SupportedPlatforms::ALL,
        sync_to_cloud: SyncToCloud::Globally(RespectUserSyncSetting::No),
        private: false,
        toml_path: "agents.warp_agent.local_agent.provider",
        description: "Local agent provider: \"ollama\" or \"gemini\".",
    },
    // Model name. Provider-specific: for Ollama, e.g. `llama3.1`,
    // `qwen2.5:14b`; for Gemini, e.g. `gemini-1.5-flash`. Switching providers
    // overwrites this — pick a new model via /model after switching.
    model: LocalAgentModel {
        type: String,
        default: String::from("llama3.1"),
        supported_platforms: SupportedPlatforms::ALL,
        sync_to_cloud: SyncToCloud::Globally(RespectUserSyncSetting::No),
        private: false,
        toml_path: "agents.warp_agent.local_agent.model",
        description: "Model name to use for agent requests.",
    },
    // Base URL override. For Ollama, leave empty to default to
    // http://localhost:11434. For Gemini, leave empty to default to
    // https://generativelanguage.googleapis.com/v1beta/.
    base_url: LocalAgentBaseUrl {
        type: String,
        default: String::new(),
        supported_platforms: SupportedPlatforms::ALL,
        sync_to_cloud: SyncToCloud::Globally(RespectUserSyncSetting::No),
        private: false,
        toml_path: "agents.warp_agent.local_agent.base_url",
        description: "Base URL of the local provider. Empty = provider default.",
    },
    // Gemini API key. Required when provider = "gemini". Stored in plain
    // settings.toml for this offline-first build — treat the file accordingly.
    gemini_api_key: LocalAgentGeminiApiKey {
        type: String,
        default: String::new(),
        supported_platforms: SupportedPlatforms::ALL,
        sync_to_cloud: SyncToCloud::Globally(RespectUserSyncSetting::No),
        private: false,
        toml_path: "agents.warp_agent.local_agent.gemini_api_key",
        description: "Gemini API key (used when provider = \"gemini\").",
    },
    // Active agent definition id (filename stem within
    // `.claude/agents/`, e.g. `coralogix/integrations-devops-engineer`).
    // When set, the bridge prepends the agent's body to the system prompt
    // for fresh conversations. Empty = no agent persona applied.
    active_agent: LocalAgentActiveAgent {
        type: String,
        default: String::new(),
        supported_platforms: SupportedPlatforms::ALL,
        sync_to_cloud: SyncToCloud::Globally(RespectUserSyncSetting::No),
        private: false,
        toml_path: "agents.warp_agent.local_agent.active_agent",
        description: "Active agent definition id (relative path under .claude/agents, without .md).",
    },
]);
