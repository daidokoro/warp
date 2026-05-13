use std::{collections::HashMap, sync::Arc};

use crate::{ai::agent::redaction, terminal::model::session::SessionType};
use futures_util::StreamExt;
use warp_core::features::FeatureFlag;
use warp_multi_agent_api as api;

use crate::server::server_api::ServerApi;

use super::local_bridge::{generate_local_agent_output, LocalAgentBridgeConfig};
use super::{convert_to::convert_input, ConvertToAPITypeError, RequestParams, ResponseStream};

/// Env var the user sets to opt in to the local Ollama backend.
/// When unset, we fall back to the on-disk config file.
const LOCAL_AGENT_MODEL_ENV: &str = "WARP_LOCAL_AGENT_OLLAMA_MODEL";
/// Optional override for the Ollama base URL (default `http://localhost:11434`).
const LOCAL_AGENT_BASE_URL_ENV: &str = "WARP_LOCAL_AGENT_OLLAMA_BASE_URL";

/// File-based config, read from `{warp_data_dir}/local_agent.toml`. Lets users
/// opt in without setting env vars.
///
/// ```toml
/// enabled = true
/// provider = "ollama"   # or "gemini"
/// model = "llama3.1"
/// base_url = "http://localhost:11434"   # optional
/// gemini_api_key = "..."                # required when provider = "gemini"
/// ```
#[derive(Debug, Default, serde::Deserialize)]
struct LocalAgentFileConfig {
    #[serde(default)]
    enabled: bool,
    provider: Option<String>,
    model: Option<String>,
    base_url: Option<String>,
    gemini_api_key: Option<String>,
    active_agent: Option<String>,
}

fn local_agent_config_path() -> std::path::PathBuf {
    warp_core::paths::data_dir().join("local_agent.toml")
}

/// Path to Warp's main `settings.toml` (the same file the "Open settings file"
/// button opens). The local-agent settings group writes here under
/// `agents.warp_agent.local_agent.*`.
fn warp_settings_toml_path() -> std::path::PathBuf {
    warp_core::paths::config_local_dir().join("settings.toml")
}

/// Read the local-agent stanza out of Warp's main settings.toml. Returns
/// None if the file isn't there, can't be parsed, or has no relevant entries.
fn load_from_warp_settings() -> Option<LocalAgentBridgeConfig> {
    let path = warp_settings_toml_path();
    let text = std::fs::read_to_string(&path).ok()?;
    let parsed: toml::Value = match text.parse() {
        Ok(v) => v,
        Err(e) => {
            log::warn!(
                "local_agent: settings.toml at {} failed to parse: {e}",
                path.display()
            );
            return None;
        }
    };
    let stanza = parsed
        .get("agents")?
        .get("warp_agent")?
        .get("local_agent")?
        .as_table()?;
    let enabled = stanza
        .get("enabled")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !enabled {
        return None;
    }
    let model = stanza
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .unwrap_or_default();
    if model.trim().is_empty() {
        log::warn!("local_agent: settings.toml has enabled=true but model is empty");
        return None;
    }
    let base_url = stanza
        .get("base_url")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty());
    let provider = stanza
        .get("provider")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .unwrap_or_else(|| "ollama".to_string());
    let api_key = stanza
        .get("gemini_api_key")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty());
    let active_agent = stanza
        .get("active_agent")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .unwrap_or_default();
    Some(LocalAgentBridgeConfig {
        provider,
        model,
        base_url,
        api_key,
        active_agent,
    })
}

const LOCAL_AGENT_CONFIG_TEMPLATE: &str = "# Local Agent (Ollama) configuration.\n\
# Set `enabled = true` and pick a model to route the Warp agent panel\n\
# through your local Ollama install instead of Warp's cloud.\n\
\n\
enabled = false\n\
\n\
# Any model your Ollama install has pulled. Tool calling works best with\n\
# llama3.1+, qwen2.5+, or mistral. Pull one first: `ollama pull llama3.1`.\n\
model = \"llama3.1\"\n\
\n\
# Optional: where Ollama is listening. Default is http://localhost:11434.\n\
# base_url = \"http://localhost:11434\"\n";

/// Write a default config file (disabled) so users can find and edit it.
/// Only called when the config doesn't already exist. Best-effort — never
/// blocks the agent path on failure.
fn ensure_default_config() {
    let path = local_agent_config_path();
    if path.exists() {
        return;
    }
    if let Some(parent) = path.parent() {
        if let Err(e) = std::fs::create_dir_all(parent) {
            log::warn!(
                "local_agent: failed to create config dir {}: {e}",
                parent.display()
            );
            return;
        }
    }
    if let Err(e) = std::fs::write(&path, LOCAL_AGENT_CONFIG_TEMPLATE) {
        log::warn!(
            "local_agent: failed to write default config {}: {e}",
            path.display()
        );
    } else {
        log::info!(
            "local_agent: wrote default config at {}; edit it to enable the local backend",
            path.display()
        );
    }
}

fn load_local_agent_config() -> Option<LocalAgentBridgeConfig> {
    // Env wins outright when set — easy temporary override during testing.
    if let Ok(model) = std::env::var(LOCAL_AGENT_MODEL_ENV) {
        let model = model.trim();
        if !model.is_empty() {
            let base_url = std::env::var(LOCAL_AGENT_BASE_URL_ENV).ok();
            return Some(LocalAgentBridgeConfig {
                provider: "ollama".to_string(),
                model: model.to_string(),
                base_url,
                api_key: None,
                active_agent: String::new(),
            });
        }
    }

    // Warp's main settings.toml — the source of truth for the in-app UI
    // panel. Wins over the legacy `local_agent.toml` so that toggling in
    // the UI is the canonical way to enable / disable the local backend.
    if let Some(cfg) = load_from_warp_settings() {
        return Some(cfg);
    }

    let path = local_agent_config_path();
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(_) => {
            // No config yet — write a default and return None so we fall
            // through to the cloud path. The user has a file to edit on
            // their next launch.
            ensure_default_config();
            return None;
        }
    };
    let parsed: LocalAgentFileConfig = match toml::from_str(&text) {
        Ok(c) => c,
        Err(e) => {
            log::warn!(
                "local_agent: ignoring malformed config {}: {e}",
                path.display()
            );
            return None;
        }
    };
    if !parsed.enabled {
        return None;
    }
    let model = parsed.model.unwrap_or_default();
    if model.trim().is_empty() {
        log::warn!(
            "local_agent: config at {} is enabled but has no `model = \"...\"`; ignoring",
            path.display()
        );
        return None;
    }
    Some(LocalAgentBridgeConfig {
        provider: parsed.provider.unwrap_or_else(|| "ollama".to_string()),
        model,
        base_url: parsed.base_url,
        api_key: parsed.gemini_api_key.filter(|s| !s.trim().is_empty()),
        active_agent: parsed.active_agent.unwrap_or_default(),
    })
}

pub async fn generate_multi_agent_output(
    server_api: Arc<ServerApi>,
    mut params: RequestParams,
    cancellation_rx: futures::channel::oneshot::Receiver<()>,
) -> Result<ResponseStream, ConvertToAPITypeError> {
    // Opt-in local backend (Ollama). Set WARP_LOCAL_AGENT_OLLAMA_MODEL to route
    // here; otherwise fall through to the existing cloud path.
    if let Some(local_cfg) = load_local_agent_config() {
        let stream = generate_local_agent_output(params, cancellation_rx, local_cfg).await;
        return match stream {
            Ok(s) => Ok(s),
            Err(e) => {
                let (tx, rx) = async_channel::unbounded();
                let _ = tx.send(Err(Arc::new(e))).await;
                Ok(Box::pin(rx))
            }
        };
    }

    let supported_tools = params
        .supported_tools_override
        .take()
        .unwrap_or_else(|| get_supported_tools(&params));
    let supported_cli_agent_tools = get_supported_cli_agent_tools(&params);
    let mut logging_metadata = HashMap::new();
    if let Some(metadata) = params.metadata {
        logging_metadata.insert(
            "is_autodetected_user_query".to_owned(),
            prost_types::Value {
                kind: Some(prost_types::value::Kind::BoolValue(
                    metadata.is_autodetected_user_query,
                )),
            },
        );
        logging_metadata.insert(
            "entrypoint".to_owned(),
            prost_types::Value {
                kind: Some(prost_types::value::Kind::StringValue(
                    metadata.entrypoint.entrypoint(),
                )),
            },
        );
        logging_metadata.insert(
            "is_auto_resume_after_error".to_owned(),
            prost_types::Value {
                kind: Some(prost_types::value::Kind::BoolValue(
                    metadata.is_auto_resume_after_error,
                )),
            },
        );
    }

    if params.should_redact_secrets {
        redaction::redact_inputs(&mut params.input);
    }

    let mut api_keys = params.api_keys;
    if let Some(api_keys) = &mut api_keys {
        api_keys.allow_use_of_warp_credits = params.allow_use_of_warp_credits_with_byok;
    }

    let request = api::Request {
        task_context: Some(api::request::TaskContext {
            tasks: params.tasks,
        }),
        input: Some(convert_input(params.input)?),
        settings: Some(api::request::Settings {
            model_config: Some(api::request::settings::ModelConfig {
                base: params.model.into(),
                cli_agent: params.cli_agent_model.into(),
                computer_use_agent: params.computer_use_model.into(),
                base_model_context_window_limit: if FeatureFlag::ConfigurableContextWindow
                    .is_enabled()
                {
                    params.context_window_limit.unwrap_or(0)
                } else {
                    0
                },
                ..Default::default()
            }),
            rules_enabled: params.is_memory_enabled,
            warp_drive_context_enabled: params.warp_drive_context_enabled,
            web_context_retrieval_enabled: true,
            supports_parallel_tool_calls: true,
            use_anthropic_text_editor_tools: false,
            planning_enabled: params.planning_enabled,
            supports_create_files: true,
            supported_tools: supported_tools.into_iter().map(Into::into).collect(),
            supports_long_running_commands: true,
            should_preserve_file_content_in_history: true,
            supports_todos_ui: true,
            supports_linked_code_blocks: FeatureFlag::LinkedCodeBlocks.is_enabled(),
            supports_started_child_task_message: true,
            supports_suggest_prompt: true,
            supports_read_image_files: FeatureFlag::ReadImageFiles.is_enabled(),
            supports_reasoning_message: true,
            api_keys,
            autonomy_level: params.autonomy_level.into(),
            isolation_level: params.isolation_level.into(),
            web_search_enabled: params.web_search_enabled,
            supported_cli_agent_tools: supported_cli_agent_tools
                .into_iter()
                .map(Into::into)
                .collect(),
            supports_v4a_file_diffs: FeatureFlag::V4AFileDiffs.is_enabled(),
            supports_summarization_via_message_replacement:
                FeatureFlag::SummarizationViaMessageReplacement.is_enabled(),
            supports_bundled_skills: FeatureFlag::BundledSkills.is_enabled(),
            supports_research_agent: params.research_agent_enabled,
            supports_orchestration_v2: FeatureFlag::OrchestrationV2.is_enabled(),
        }),
        metadata: Some(api::request::Metadata {
            logging: logging_metadata,
            conversation_id: params
                .conversation_token
                .as_ref()
                .map(|token| token.as_str().to_string())
                .unwrap_or_default(),
            ambient_agent_task_id: params
                .ambient_agent_task_id
                .map(|id| id.to_string())
                .unwrap_or_default(),
            forked_from_conversation_id: if params.conversation_token.is_none() {
                // We only include this param on our initial request to the server
                // (when the forked conversation has not been assigned a new id yet).
                params
                    .forked_from_conversation_token
                    .map(|token| token.as_str().to_string())
                    .unwrap_or_default()
            } else {
                String::new()
            },
            parent_agent_id: params.parent_agent_id.unwrap_or_default(),
            agent_name: params.agent_name.unwrap_or_default(),
        }),
        existing_suggestions: params
            .existing_suggestions
            .map(|suggestions| suggestions.into()),
        mcp_context: params.mcp_context.map(Into::into),
    };

    let response_stream = server_api.generate_multi_agent_output(&request).await;
    match response_stream {
        Ok(stream) => {
            let output_stream = stream.take_until(cancellation_rx);
            Ok(Box::pin(output_stream))
        }
        Err(e) => {
            let (tx, rx) = async_channel::unbounded();
            let _ = tx.send(Err(e)).await;
            Ok(Box::pin(rx))
        }
    }
}

fn get_supported_tools(params: &RequestParams) -> Vec<api::ToolType> {
    let mut supported_tools = vec![
        api::ToolType::Grep,
        api::ToolType::FileGlob,
        api::ToolType::FileGlobV2,
        api::ToolType::ReadMcpResource,
        api::ToolType::CallMcpTool,
        api::ToolType::InitProject,
        api::ToolType::OpenCodeReview,
        api::ToolType::RunShellCommand,
        api::ToolType::SuggestNewConversation,
        api::ToolType::Subagent,
        api::ToolType::WriteToLongRunningShellCommand,
        api::ToolType::ReadShellCommandOutput,
        api::ToolType::ReadDocuments,
        api::ToolType::CreateDocuments,
        api::ToolType::EditDocuments,
        api::ToolType::SuggestPrompt,
    ];

    if FeatureFlag::ConversationsAsContext.is_enabled() {
        supported_tools.push(api::ToolType::FetchConversation);
    }

    match params.session_context.session_type() {
        None | Some(SessionType::Local) => {
            supported_tools.extend(&[
                api::ToolType::ReadFiles,
                api::ToolType::ApplyFileDiffs,
                api::ToolType::SearchCodebase,
            ]);

            if FeatureFlag::ArtifactCommand.is_enabled() {
                supported_tools.push(api::ToolType::UploadFileArtifact);
            }
        }
        Some(SessionType::WarpifiedRemote { host_id: Some(_) }) => {
            // Remote session with a known host — enable tools that route
            // through RemoteServerClient. The host_id is only populated
            // after a successful connection handshake, so its presence is a
            // sufficient proxy for client availability.
            // SearchCodebase remains disabled (follow-up work).
            supported_tools.extend(&[api::ToolType::ReadFiles, api::ToolType::ApplyFileDiffs]);
        }
        Some(SessionType::WarpifiedRemote { host_id: None }) => {
            // Feature flag off or not yet connected — no remote tools.
        }
    }

    if FeatureFlag::AgentModeComputerUse.is_enabled() && params.computer_use_enabled {
        supported_tools.extend(&[api::ToolType::UseComputer]);
        supported_tools.extend(&[api::ToolType::RequestComputerUse])
    }

    if FeatureFlag::PRCommentsSlashCommand.is_enabled() {
        supported_tools.push(api::ToolType::InsertReviewComments);
    }

    if FeatureFlag::ListSkills.is_enabled() {
        supported_tools.push(api::ToolType::ReadSkill);
    }

    if params.orchestration_enabled {
        // Always advertise the legacy start-agent tool so the server
        // can fall back to it when its own orchestrate flag is off.
        // When RunAgents is also enabled, advertise it alongside.
        supported_tools.push(if FeatureFlag::OrchestrationV2.is_enabled() {
            api::ToolType::StartAgentV2
        } else {
            api::ToolType::StartAgent
        });
        if FeatureFlag::RunAgentsTool.is_enabled() && FeatureFlag::OrchestrationV2.is_enabled() {
            supported_tools.push(api::ToolType::RunAgents);
        }
        supported_tools.push(api::ToolType::SendMessageToAgent);
    }

    if FeatureFlag::AskUserQuestion.is_enabled() && params.ask_user_question_enabled {
        supported_tools.push(api::ToolType::AskUserQuestion);
    }

    supported_tools
}

fn get_supported_cli_agent_tools(params: &RequestParams) -> Vec<api::ToolType> {
    let mut supported_cli_agent_tools = vec![
        api::ToolType::WriteToLongRunningShellCommand,
        api::ToolType::ReadShellCommandOutput,
        api::ToolType::Grep,
        api::ToolType::FileGlob,
        api::ToolType::FileGlobV2,
    ];

    if FeatureFlag::TransferControlTool.is_enabled() {
        supported_cli_agent_tools.push(api::ToolType::TransferShellCommandControlToUser);
    }

    match params.session_context.session_type() {
        None | Some(SessionType::Local) => {
            supported_cli_agent_tools
                .extend(&[api::ToolType::ReadFiles, api::ToolType::SearchCodebase]);
        }
        Some(SessionType::WarpifiedRemote { host_id: Some(_) }) => {
            supported_cli_agent_tools.push(api::ToolType::ReadFiles);
        }
        Some(SessionType::WarpifiedRemote { host_id: None }) => {}
    }

    supported_cli_agent_tools
}

#[cfg(test)]
#[path = "impl_tests.rs"]
mod tests;
