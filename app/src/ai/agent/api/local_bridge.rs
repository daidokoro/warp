//! Bridge from the local Ollama-backed agent to the proto event stream the
//! rest of the app consumes.
//!
//! Phase 3: Warp dispatches tools. The bridge emits `Message::ToolCall`,
//! ends the stream, and Warp's controller drives the tool through the user's
//! pty (with the styled command pill UI and "OK if I run this command?"
//! permission gate). When the action finishes, Warp re-invokes
//! [`generate_local_agent_output`] with the result attached as
//! [`AIAgentInput::ActionResult`] entries in `params.input`. The bridge
//! detects this continuation, feeds the result back to Ollama, and resumes
//! the loop.
//!
//! Per-conversation state (`history`, `task_id`, `pending` tool calls) lives
//! in a process-global `OnceLock<Mutex<HashMap>>`. Quitting the app loses it
//! — disk persistence is a later phase.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use anyhow::anyhow;
use futures::stream::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;
use warp_multi_agent_api as api;

use api::client_action as api_client_action;
use api::response_event as api_response_event;
use api::response_event::stream_finished as stream_finished_event;

use ai::agent::action_result::{AIAgentActionResultType, RequestCommandOutputResult};

use local_agent::{
    ChatMessage, GeminiClient, GeminiConfig, ImageAttachment, LlmClient, OllamaClient,
    OllamaConfig, ToolCall, ToolDef, ToolFunctionDef,
};

use crate::ai::agent::{AIAgentActionResult, AIAgentContext, AIAgentInput, MCPContext};
use crate::server::server_api::AIApiError;

use super::local_skills::{
    discover_skills, find_skill, read_skill_body, render_available_skills, SkillSummary,
};

use super::{Event, RequestParams, ResponseStream};

/// Hard cap on how many sequential Ollama→tool→Ollama cycles we will run
/// inside a single bridge invocation. Re-invocations after Warp dispatches
/// a tool reset this counter, so this only protects against the model
/// chaining synthetic (denylist-refused) tool calls forever in a single
/// stream.
const MAX_INLINE_TURNS: usize = 5;

/// Configuration used to drive a local-agent turn. Built from environment
/// variables in `r#impl::generate_multi_agent_output` when the user has
/// opted in to the local backend.
#[derive(Debug, Clone)]
pub struct LocalAgentBridgeConfig {
    /// Which provider to use: `"ollama"` (default) or `"gemini"`. Unknown
    /// values fall back to Ollama with a logged warning.
    pub provider: String,
    pub model: String,
    pub base_url: Option<String>,
    /// API key for cloud-style providers (currently only Gemini). Ignored
    /// when `provider == "ollama"`.
    pub api_key: Option<String>,
    /// Active agent definition id (filename stem within
    /// `.claude/agents/`). When non-empty, the bridge prepends that
    /// agent's body to the system prompt and honors its `model` override.
    pub active_agent: String,
}

/// Thin wrapper around the two supported local providers. Centralizes the
/// provider-specific bits (client construction, `list_models`) so the
/// streaming chat path stays generic over `LlmClient`.
pub enum LocalAgentClient {
    Ollama(OllamaClient),
    Gemini(GeminiClient),
}

impl LocalAgentClient {
    /// Build the right client variant for `cfg.provider`. Returns a friendly
    /// `AIApiError::Other` if construction fails (bad URL, missing API key).
    pub fn from_config(cfg: &LocalAgentBridgeConfig) -> Result<Self, AIApiError> {
        match cfg.provider.as_str() {
            "" | "ollama" => {
                let ollama_cfg = match cfg.base_url.as_deref() {
                    Some(url) => OllamaConfig::with_base_url(url)
                        .map_err(|e| AIApiError::Other(anyhow!("invalid Ollama base URL: {e}")))?,
                    None => OllamaConfig::default(),
                };
                let client = OllamaClient::new(ollama_cfg)
                    .map_err(|e| AIApiError::Other(anyhow!("Ollama client init failed: {e}")))?;
                Ok(LocalAgentClient::Ollama(client))
            }
            "gemini" => {
                let api_key = cfg
                    .api_key
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        AIApiError::Other(anyhow!(
                            "Gemini API key is required. Set it in settings.toml under \
                             [agents.warp_agent.local_agent].gemini_api_key"
                        ))
                    })?;
                let gem_cfg = match cfg.base_url.as_deref() {
                    Some(url) => GeminiConfig::with_base_url(api_key, url)
                        .map_err(|e| AIApiError::Other(anyhow!("invalid Gemini base URL: {e}")))?,
                    None => GeminiConfig::new(api_key)
                        .map_err(|e| AIApiError::Other(anyhow!("Gemini config error: {e}")))?,
                };
                let client = GeminiClient::new(gem_cfg)
                    .map_err(|e| AIApiError::Other(anyhow!("Gemini client init failed: {e}")))?;
                Ok(LocalAgentClient::Gemini(client))
            }
            other => {
                log::warn!(
                    "local_agent: unknown provider {other:?}, falling back to Ollama"
                );
                let client = OllamaClient::new(OllamaConfig::default())
                    .map_err(|e| AIApiError::Other(anyhow!("Ollama client init failed: {e}")))?;
                Ok(LocalAgentClient::Ollama(client))
            }
        }
    }

    pub async fn chat_with_tools(
        &self,
        model: &str,
        messages: &[ChatMessage],
        tools: &[ToolDef],
    ) -> Result<local_agent::llm::ChatStream, local_agent::LocalAgentError> {
        match self {
            LocalAgentClient::Ollama(c) => c.chat_with_tools(model, messages, tools).await,
            LocalAgentClient::Gemini(c) => c.chat_with_tools(model, messages, tools).await,
        }
    }

    /// Provider-agnostic list of installed model names with optional size
    /// hints. Used by the synthetic `list_local_models` tool. For Gemini,
    /// size is `None` (the API doesn't expose it).
    pub async fn list_model_names(&self) -> Result<Vec<(String, Option<u64>)>, anyhow::Error> {
        match self {
            LocalAgentClient::Ollama(c) => Ok(c
                .list_models()
                .await?
                .into_iter()
                .map(|m| (m.name, Some(m.size)))
                .collect()),
            LocalAgentClient::Gemini(c) => Ok(c
                .list_models()
                .await?
                .into_iter()
                .map(|m| (m.name, None))
                .collect()),
        }
    }

    pub fn provider_label(&self) -> &'static str {
        match self {
            LocalAgentClient::Ollama(_) => "Ollama",
            LocalAgentClient::Gemini(_) => "Gemini",
        }
    }
}

/// One tool call we emitted that's now waiting for Warp's executor to
/// produce a result. Stored in [`ConversationState::pending`] keyed by
/// `tool_call_id` so we can match results to calls when re-invoked.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct PendingToolCall {
    tool_call_id: String,
    tool_name: String,
}

/// Per-conversation state we keep across `generate_local_agent_output`
/// invocations. Warp's cloud agent stores conversation history server-side
/// keyed by `conversation_token`; the local bridge has to do the same
/// client-side, otherwise follow-up questions land with no prior context
/// and tool results land orphaned.
///
/// Also persisted to disk under `{warp_data_dir}/local_agent/{conv_id}.json`
/// so conversations survive app restarts.
#[derive(Clone, Default, Serialize, Deserialize)]
struct ConversationState {
    /// `task_id` we generated on the first turn — reused across follow-ups
    /// so all messages belong to one Task in the UI's tree.
    task_id: String,
    /// Full Ollama conversation history (system + user + assistant + tool).
    history: Vec<ChatMessage>,
    /// Tool calls we emitted but haven't received results for yet.
    #[serde(default)]
    pending: Vec<PendingToolCall>,
    /// `true` once we've emitted a `CreateTask` for this conversation. We
    /// must only emit it once, otherwise the UI duplicates the conversation
    /// tree.
    #[serde(default)]
    task_created: bool,
}

fn conversations() -> &'static Mutex<HashMap<String, ConversationState>> {
    static STORE: OnceLock<Mutex<HashMap<String, ConversationState>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Directory holding per-conversation JSON snapshots.
fn persistence_dir() -> PathBuf {
    warp_core::paths::data_dir().join("local_agent")
}

fn persistence_path(conversation_id: &str) -> PathBuf {
    // conversation_id is a token we generated (UUID) or one Warp passed us;
    // sanitize defensively in case it ever contains path-meaningful chars.
    let safe: String = conversation_id
        .chars()
        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    persistence_dir().join(format!("{safe}.json"))
}

/// Try to load a previously-persisted conversation from disk. Best-effort —
/// log on failure and pretend it didn't exist.
fn load_from_disk(conversation_id: &str) -> Option<ConversationState> {
    let path = persistence_path(conversation_id);
    let bytes = std::fs::read(&path).ok()?;
    match serde_json::from_slice::<ConversationState>(&bytes) {
        Ok(state) => Some(state),
        Err(e) => {
            log::warn!(
                "local_agent: ignoring corrupt conversation file {}: {e}",
                path.display()
            );
            None
        }
    }
}

/// Persist a conversation snapshot to disk. Best-effort.
fn save_to_disk(conversation_id: &str, state: &ConversationState) {
    let dir = persistence_dir();
    if let Err(e) = std::fs::create_dir_all(&dir) {
        log::warn!(
            "local_agent: failed to create persistence dir {}: {e}",
            dir.display()
        );
        return;
    }
    let path = persistence_path(conversation_id);
    let bytes = match serde_json::to_vec_pretty(state) {
        Ok(b) => b,
        Err(e) => {
            log::warn!("local_agent: failed to serialize conversation: {e}");
            return;
        }
    };
    if let Err(e) = std::fs::write(&path, bytes) {
        log::warn!(
            "local_agent: failed to write conversation file {}: {e}",
            path.display()
        );
    }
}

fn save_conversation(conversation_id: &str, state: &ConversationState) {
    if let Ok(mut store) = conversations().lock() {
        store.insert(conversation_id.to_string(), state.clone());
    }
    save_to_disk(conversation_id, state);
}

/// Run the local agent for one turn and return a [`ResponseStream`] shaped
/// like the cloud agent's output.
pub async fn generate_local_agent_output(
    params: RequestParams,
    cancellation_rx: futures::channel::oneshot::Receiver<()>,
    cfg: LocalAgentBridgeConfig,
) -> Result<ResponseStream, AIApiError> {
    // If the user picked an agent and that agent's frontmatter declares a
    // `model`, the agent's choice overrides the user's configured model for
    // any conversation that starts with this agent active. Resolve before
    // building the client so we use the right backend.
    let session_cwd_for_agent = extract_latest_cwd(&params);
    let agents = super::local_agents::discover_agents(
        session_cwd_for_agent.as_deref().map(std::path::Path::new),
    );
    let active_agent = if cfg.active_agent.trim().is_empty() {
        None
    } else {
        super::local_agents::find_agent(&agents, cfg.active_agent.trim())
    };
    let mut cfg = cfg;
    if let Some(agent) = active_agent.as_ref() {
        if let Some(m) = agent.model.as_deref() {
            log::info!(
                "local_agent: agent '{}' overrides model -> {m}",
                agent.id
            );
            cfg.model = m.to_string();
        }
    }

    let client = LocalAgentClient::from_config(&cfg)?;
    log::info!(
        "local_agent: using {} provider with model={}{}",
        client.provider_label(),
        cfg.model,
        active_agent
            .as_ref()
            .map(|a| format!(" agent={}", a.id))
            .unwrap_or_default()
    );

    let conversation_id = params
        .conversation_token
        .as_ref()
        .map(|t| t.as_str().to_string())
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    let request_id = Uuid::new_v4().to_string();
    let session_cwd = extract_latest_cwd(&params);
    log::info!(
        "local_agent: ENTRY conv_id={} input_count={} input_kinds=[{}]",
        conversation_id,
        params.input.len(),
        params
            .input
            .iter()
            .map(input_kind_label)
            .collect::<Vec<_>>()
            .join(",")
    );

    // Discover skills first so the system prompt for a fresh conversation
    // can advertise them. Skill discovery is fast (filesystem reads only).
    let skills = session_cwd
        .as_deref()
        .map(|p| discover_skills(Some(std::path::Path::new(p))))
        .unwrap_or_else(|| discover_skills(None));
    log::info!(
        "local_agent: discovered {} skill(s){}: {}",
        skills.len(),
        session_cwd.as_deref().map(|p| format!(" (cwd={p})")).unwrap_or_default(),
        skills.iter().map(|s| s.name.as_str()).collect::<Vec<_>>().join(", ")
    );

    // Load existing state. Lookup order:
    //   1. In-memory cache (fastest, also what holds within-session updates).
    //   2. Disk snapshot from prior app run.
    //   3. Brand-new state (fresh conversation).
    let mut state = {
        let mut store = conversations().lock().expect("conversation store mutex");
        if let Some(existing) = store.get(&conversation_id).cloned() {
            existing
        } else if let Some(loaded) = load_from_disk(&conversation_id) {
            // Re-hydrate the in-memory cache from disk.
            store.insert(conversation_id.clone(), loaded.clone());
            loaded
        } else {
            let mut state = ConversationState {
                task_id: Uuid::new_v4().to_string(),
                ..Default::default()
            };
            if let Some(prompt) = build_system_prompt(
                session_cwd.as_deref(),
                &skills,
                supports_vision(&cfg.provider, &cfg.model),
                active_agent.as_ref(),
            ) {
                state.history.push(ChatMessage::system(prompt));
            }
            // Stake out the slot so concurrent calls on the same conv id
            // don't both pick the "fresh" branch.
            store.insert(conversation_id.clone(), state.clone());
            state
        }
    };
    let need_create_task = !state.task_created;

    // Append fresh inputs to history. There are three input shapes we care
    // about:
    //   1. ActionResult — Warp re-invoking us with a tool result. Match
    //      against `state.pending` and append a tool message for each.
    //   2. UserQuery / AutoCodeDiffQuery — a fresh user turn.
    //   3. Anything else — ignore (resume, passive, etc. are not driving
    //      the bridge in this build).
    let action_results: Vec<&AIAgentActionResult> = params
        .input
        .iter()
        .filter_map(|input| match input {
            AIAgentInput::ActionResult { result, .. } => Some(result),
            _ => None,
        })
        .collect();
    let is_continuation = !action_results.is_empty();

    if is_continuation {
        for result in &action_results {
            let result_id = result.id.to_string();
            let pending_idx = state.pending.iter().position(|p| p.tool_call_id == result_id);
            let tool_name = pending_idx
                .map(|i| state.pending.remove(i).tool_name)
                .unwrap_or_else(|| "run_shell".to_string());
            let body = action_result_to_text(&result.result);
            state.history.push(ChatMessage::tool_result(result_id, tool_name, body));
        }
    } else if let Some(query) = extract_latest_user_query(&params) {
        // Fresh user turn — drop any stale pending state from a prior aborted
        // run and append the user message (with any attached images).
        state.pending.clear();
        let images = extract_images(&params);
        if images.is_empty() {
            state.history.push(ChatMessage::user(query));
        } else {
            state.history.push(ChatMessage::user_with_images(query, images));
        }
    } else {
        // No actionable input. Emit Init + Finished and bail; saving nothing.
        log::warn!(
            "local_agent: no actionable input — bailing without an Ollama call. \
             Likely an unsupported AIAgentInput variant for this conversation."
        );
        let stream = async_stream::stream! {
            yield Ok(make_init_event(&conversation_id, &request_id));
            yield Ok(make_finished_done_event());
        };
        return Ok(Box::pin(stream.take_until(cancellation_rx)));
    }

    let mcp_context = params.mcp_context.clone();
    let vision_supported = supports_vision(&cfg.provider, &cfg.model);
    let tools = available_tools(mcp_context.as_ref(), &skills, vision_supported);
    let model = cfg.model.clone();

    let stream = async_stream::stream! {
        yield Ok(make_init_event(&conversation_id, &request_id));
        if need_create_task {
            yield Ok(make_create_task_event(&state.task_id));
            state.task_created = true;
        }

        // Emit an agent-active badge as the first chunk of the first
        // assistant message in this stream. Makes it visually obvious which
        // persona + model is responding, especially when the conversation
        // history is long. Only emitted on the first inline turn — subsequent
        // tool-result loops are part of the same logical reply.
        let agent_badge: Option<String> = active_agent.as_ref().map(|agent| {
            format!(
                "_🤖 Agent: **{}** · Model: `{}`_\n\n",
                agent.name,
                cfg.model,
            )
        });
        let mut emitted_badge = false;

        for _ in 0..MAX_INLINE_TURNS {
            // Fresh assistant message for this turn.
            let message_id = Uuid::new_v4().to_string();
            yield Ok(make_empty_assistant_message_event(
                &state.task_id,
                &message_id,
                &request_id,
            ));

            if !emitted_badge {
                if let Some(badge) = agent_badge.as_deref() {
                    yield Ok(make_append_event(
                        &state.task_id,
                        &message_id,
                        &request_id,
                        badge.to_string(),
                    ));
                }
                emitted_badge = true;
            }

            let provider_label = client.provider_label();
            log::info!(
                "local_agent: {} request — model={} messages={} tools={}",
                provider_label,
                model,
                state.history.len(),
                tools.len()
            );
            let chat_stream = match client.chat_with_tools(&model, &state.history, &tools).await {
                Ok(s) => s,
                Err(e) => {
                    log::warn!("local_agent: {} request failed: {e}", provider_label);
                    yield Ok(make_finished_internal_error(format!(
                        "{} request failed: {e}",
                        provider_label
                    )));
                    return;
                }
            };

            let mut turn_text = String::new();
            let mut turn_tool_calls: Vec<ToolCall> = Vec::new();

            futures::pin_mut!(chat_stream);
            while let Some(item) = chat_stream.next().await {
                match item {
                    Ok(chunk) => {
                        if !chunk.delta.is_empty() {
                            turn_text.push_str(&chunk.delta);
                            yield Ok(make_append_event(
                                &state.task_id,
                                &message_id,
                                &request_id,
                                chunk.delta,
                            ));
                        }
                        if !chunk.tool_calls.is_empty() {
                            turn_tool_calls.extend(chunk.tool_calls);
                        }
                        if chunk.done {
                            break;
                        }
                    }
                    Err(e) => {
                        log::warn!("local_agent: Ollama stream error mid-turn: {e}");
                        yield Ok(make_finished_internal_error(format!(
                            "Ollama stream error: {e}"
                        )));
                        return;
                    }
                }
            }

            // No tool calls → conversation step is complete. Persist and finish.
            if turn_tool_calls.is_empty() {
                log::info!(
                    "local_agent: turn complete — assistant_text_bytes={} (saving)",
                    turn_text.len()
                );
                // If the model returned nothing — common with bad model
                // names, transient backend errors, or safety filters —
                // surface a visible placeholder so the user knows the
                // call completed (vs. just hanging silently).
                if turn_text.is_empty() {
                    let placeholder = format!(
                        "_(no response from `{}`. The model returned an empty stream — \
                         check the model name and provider health.)_",
                        cfg.model
                    );
                    yield Ok(make_append_event(
                        &state.task_id,
                        &message_id,
                        &request_id,
                        placeholder.clone(),
                    ));
                    turn_text = placeholder;
                }
                state.history.push(ChatMessage::assistant(turn_text));
                save_conversation(&conversation_id, &state);
                yield Ok(make_finished_done_event());
                return;
            }

            // Save the assistant turn (text + tool_calls) to history first.
            state.history.push(ChatMessage::assistant_tool_calls(
                turn_text,
                turn_tool_calls.clone(),
            ));

            log::info!(
                "local_agent: Ollama turn produced {} tool_call(s): {}",
                turn_tool_calls.len(),
                turn_tool_calls
                    .iter()
                    .map(|c| c.function.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            );

            // Three buckets per tool call:
            //   - Synthetic local tools (e.g. `read_skill`) — resolved
            //     in-process, result appended to history, loop continues
            //     in the same stream invocation.
            //   - Denylisted — synthesize a refusal tool result, loop.
            //   - Everything else — emit Message::ToolCall, end stream,
            //     wait for re-invocation with the executor's result.
            let mut to_emit: Vec<ToolCall> = Vec::new();
            for call in turn_tool_calls {
                if call.function.name == "read_skill" {
                    let body = resolve_read_skill(&call.function.arguments, &skills);
                    log::info!(
                        "local_agent: read_skill resolved — args={} result_bytes={}",
                        call.function.arguments,
                        body.len()
                    );
                    state.history.push(ChatMessage::tool_result(
                        call.id.clone(),
                        call.function.name.clone(),
                        body,
                    ));
                } else if call.function.name == "list_local_models" {
                    let body = resolve_list_local_models(&client).await;
                    log::info!(
                        "local_agent: list_local_models resolved — result_bytes={}",
                        body.len()
                    );
                    state.history.push(ChatMessage::tool_result(
                        call.id.clone(),
                        call.function.name.clone(),
                        body,
                    ));
                } else if call.function.name == "view_image" {
                    let cwd = session_cwd.as_deref().map(std::path::Path::new);
                    let (body, attachments) =
                        resolve_view_image(&call.function.arguments, cwd);
                    log::info!(
                        "local_agent: view_image resolved — attached={} bytes_each={:?}",
                        attachments.len(),
                        attachments.iter().map(|a| a.data.len()).collect::<Vec<_>>()
                    );
                    state.history.push(ChatMessage::tool_result(
                        call.id.clone(),
                        call.function.name.clone(),
                        body,
                    ));
                    // Follow-up synthetic user turn carries the actual binary
                    // payload in the form each adapter knows how to serialize
                    // (Ollama: `images: [base64]`; Gemini: `inlineData` parts).
                    if !attachments.is_empty() {
                        state.history.push(
                            ChatMessage::user_with_image_attachments(
                                "(image content from view_image is attached — you can see them now)",
                                attachments,
                            ),
                        );
                    }
                } else if let Some(reason) = denylist_check(&call.function.name, &call.function.arguments) {
                    let refusal = format!(
                        "REFUSED: this command was BLOCKED by the local agent's safety policy \
                         ({reason}) and DID NOT EXECUTE. Nothing changed. Do not claim it \
                         succeeded — explain to the user that this command is blocked, then ask \
                         what to do instead."
                    );
                    state.history.push(ChatMessage::tool_result(
                        call.id.clone(),
                        call.function.name.clone(),
                        refusal,
                    ));
                } else {
                    to_emit.push(call);
                }
            }

            if !to_emit.is_empty() {
                // Emit `Message::ToolCall` per call. Warp's UI will render
                // the styled command pill + permission prompt and (on Run)
                // dispatch via its executor. We then end this stream and
                // wait for re-invocation with the results.
                for call in &to_emit {
                    if let Some(event) = make_tool_call_event(
                        &state.task_id,
                        &request_id,
                        &call.id,
                        &call.function.name,
                        &call.function.arguments,
                        mcp_context.as_ref(),
                    ) {
                        yield Ok(event);
                    }
                }
                state.pending = to_emit
                    .iter()
                    .map(|c| PendingToolCall {
                        tool_call_id: c.id.clone(),
                        tool_name: c.function.name.clone(),
                    })
                    .collect();
                save_conversation(&conversation_id, &state);
                yield Ok(make_finished_done_event());
                return;
            }

            // All denylisted — tool messages already in history. Loop and
            // let the model react to the refusals in the same stream.
        }

        // Hit the inline-turn cap (only reachable via repeated denylist
        // refusals in one stream). Persist what we have and stop.
        save_conversation(&conversation_id, &state);
        yield Ok(make_finished_internal_error(format!(
            "exceeded {MAX_INLINE_TURNS} inline turns; aborting"
        )));
    };

    Ok(Box::pin(stream.take_until(cancellation_rx)))
}

// -- Input extraction ---------------------------------------------------------

/// Extract the text of the user's latest `UserQuery`. Returns `None` if the
/// request input doesn't contain one (e.g. resume / passive trigger).
fn extract_latest_user_query(params: &RequestParams) -> Option<String> {
    params.input.iter().rev().find_map(|input| match input {
        AIAgentInput::UserQuery { query, .. } => Some(query.clone()),
        AIAgentInput::AutoCodeDiffQuery { query, .. } => Some(query.clone()),
        _ => None,
    })
}

/// One-word label per `AIAgentInput` variant for diagnostic logging.
fn input_kind_label(input: &AIAgentInput) -> &'static str {
    match input {
        AIAgentInput::UserQuery { .. } => "user_query",
        AIAgentInput::AutoCodeDiffQuery { .. } => "auto_code_diff",
        AIAgentInput::ResumeConversation { .. } => "resume",
        AIAgentInput::InitProjectRules { .. } => "init_project_rules",
        AIAgentInput::CreateEnvironment { .. } => "create_environment",
        AIAgentInput::TriggerPassiveSuggestion { .. } => "passive_suggestion",
        AIAgentInput::CreateNewProject { .. } => "create_new_project",
        AIAgentInput::ActionResult { .. } => "action_result",
        _ => "other",
    }
}

/// Pull base64-encoded images from the latest user query's context.
/// Multimodal Ollama models (llama3.2-vision, qwen2.5-vl, etc.) consume
/// these via the `images` field on the user chat message; non-multimodal
/// models silently ignore the field.
fn extract_images(params: &RequestParams) -> Vec<String> {
    params
        .input
        .iter()
        .rev()
        .find_map(|input| match input {
            AIAgentInput::UserQuery { context, .. }
            | AIAgentInput::AutoCodeDiffQuery { context, .. } => Some(context),
            _ => None,
        })
        .map(|ctx| {
            ctx.iter()
                .filter_map(|c| match c {
                    AIAgentContext::Image(img) if !img.data.is_empty() => Some(img.data.clone()),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Pull the user's pwd off the latest input that carries directory context.
fn extract_latest_cwd(params: &RequestParams) -> Option<String> {
    params.input.iter().rev().find_map(|input| {
        let context = match input {
            AIAgentInput::UserQuery { context, .. }
            | AIAgentInput::AutoCodeDiffQuery { context, .. }
            | AIAgentInput::ResumeConversation { context, .. }
            | AIAgentInput::InitProjectRules { context, .. }
            | AIAgentInput::TriggerPassiveSuggestion { context, .. } => Some(context),
            _ => None,
        }?;
        context.iter().find_map(|c| match c {
            AIAgentContext::Directory { pwd: Some(pwd), .. } if !pwd.is_empty() => {
                Some(pwd.clone())
            }
            _ => None,
        })
    })
}

/// Render an `AIAgentActionResultType` as a string suitable for feeding back
/// to Ollama as a tool message body. We rely on the `Display` impl from the
/// `ai` crate which already produces compact human-readable output.
fn action_result_to_text(result: &AIAgentActionResultType) -> String {
    match result {
        AIAgentActionResultType::RequestCommandOutput(r) => match r {
            RequestCommandOutputResult::Completed {
                command,
                output,
                exit_code,
                ..
            } => format!(
                "Command: {command}\nExit code: {ec}\n--- output ---\n{output}",
                ec = exit_code.value()
            ),
            RequestCommandOutputResult::LongRunningCommandSnapshot {
                command,
                grid_contents,
                ..
            } => format!(
                "Command: {command}\nLong-running snapshot — current screen:\n{grid_contents}"
            ),
            RequestCommandOutputResult::CancelledBeforeExecution => {
                "User rejected the command before it ran. Ask what they'd like to do instead."
                    .to_string()
            }
            RequestCommandOutputResult::Denylisted { command } => format!(
                "REFUSED: command `{command}` is on the system denylist and DID NOT execute. \
                 Nothing changed."
            ),
        },
        // For any tool we haven't wired explicit handling for, fall back to
        // the type's Display impl (defined in crates/ai).
        other => format!("{other}"),
    }
}

// -- Denylist -----------------------------------------------------------------

/// Best-effort vision capability check by provider + model name. We don't
/// have a reliable runtime probe for either backend, so this leans on naming
/// conventions. False negatives are safe (model can still be told via the
/// system prompt that it has no vision); false positives waste a round trip
/// when the model returns garbage for an image.
pub fn supports_vision(provider: &str, model: &str) -> bool {
    let lower = model.to_lowercase();
    match provider {
        "gemini" => {
            // All current Gemini chat models (1.5+, 2.0+, 2.5+) are
            // multimodal. Embedding-only models (`text-embedding-*`) and
            // legacy `gemini-pro-1.0` are excluded.
            if lower.contains("embedding") {
                return false;
            }
            if lower.starts_with("gemini-1.0-")
                || lower.starts_with("gemini-pro")
                    && !lower.starts_with("gemini-pro-vision")
                    && !lower.contains("1.5")
                    && !lower.contains("2.0")
                    && !lower.contains("2.5")
            {
                return false;
            }
            lower.starts_with("gemini-")
        }
        // Default: Ollama. Match known vision-model name patterns. Users
        // pulling unrecognized vision models can still call view_image —
        // we just won't advertise it. Worth growing this list as new
        // multimodal models ship.
        _ => {
            const VISION_HINTS: &[&str] = &[
                "vision",
                "llava",
                "bakllava",
                "moondream",
                "minicpm-v",
                "qwen2.5-vl",
                "qwen2-vl",
                "internvl",
                "cogvlm",
                "gemma3", // gemma3 family is multimodal
            ];
            VISION_HINTS.iter().any(|h| lower.contains(h))
        }
    }
}

/// Resolve a `view_image(paths: [...])` tool call locally. Reads each file,
/// validates extension and size, and returns:
///   - a tool-result text body summarizing what was attached / skipped
///   - a list of `ImageAttachment`s the caller appends to history as a
///     follow-up user message so the model sees the binary on the next turn
fn resolve_view_image(
    arguments: &serde_json::Value,
    cwd: Option<&std::path::Path>,
) -> (String, Vec<ImageAttachment>) {
    use base64::Engine;

    const MAX_IMAGES: usize = 8;
    const MAX_BYTES_PER_IMAGE: u64 = 4 * 1024 * 1024;

    let paths: Vec<String> = arguments
        .get("paths")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|p| p.as_str().map(|s| s.to_string()))
                .collect()
        })
        .or_else(|| {
            // Tolerate a single `path` string for models that pluralize awkwardly.
            arguments
                .get("path")
                .and_then(|v| v.as_str())
                .map(|s| vec![s.to_string()])
        })
        .unwrap_or_default();

    if paths.is_empty() {
        return (
            "Error: view_image called without `paths`. Pass an array of image file paths."
                .to_string(),
            Vec::new(),
        );
    }

    let mut attachments: Vec<ImageAttachment> = Vec::new();
    let mut summary_lines: Vec<String> = Vec::new();
    let mut skipped: Vec<String> = Vec::new();

    for path_str in paths.iter().take(MAX_IMAGES) {
        let resolved = resolve_image_path(path_str, cwd);
        let path = std::path::Path::new(&resolved);

        let mime = match guess_image_mime(path) {
            Some(m) => m,
            None => {
                skipped.push(format!("`{path_str}` (unsupported extension)"));
                continue;
            }
        };

        let metadata = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(e) => {
                skipped.push(format!("`{path_str}` (not readable: {e})"));
                continue;
            }
        };
        if metadata.len() > MAX_BYTES_PER_IMAGE {
            skipped.push(format!(
                "`{path_str}` (too large: {} bytes; max {} MB)",
                metadata.len(),
                MAX_BYTES_PER_IMAGE / (1024 * 1024)
            ));
            continue;
        }

        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                skipped.push(format!("`{path_str}` (read failed: {e})"));
                continue;
            }
        };
        let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
        attachments.push(ImageAttachment::new(encoded, mime));
        summary_lines.push(format!(
            "- `{path_str}` ({} bytes)",
            metadata.len()
        ));
    }

    if paths.len() > MAX_IMAGES {
        skipped.push(format!(
            "(extra {} path(s) not attached — limit is {} per call)",
            paths.len() - MAX_IMAGES,
            MAX_IMAGES
        ));
    }

    let mut body = String::new();
    if attachments.is_empty() {
        body.push_str("No images attached.");
    } else {
        body.push_str(&format!(
            "Attached {} image(s) — they are now visible in your next response:\n",
            attachments.len()
        ));
        body.push_str(&summary_lines.join("\n"));
    }
    if !skipped.is_empty() {
        body.push_str("\n\nSkipped:\n");
        body.push_str(&skipped.join("\n"));
    }

    (body, attachments)
}

fn resolve_image_path(input: &str, cwd: Option<&std::path::Path>) -> String {
    let path = std::path::Path::new(input);
    if path.is_absolute() {
        return input.to_string();
    }
    if let Some(cwd) = cwd {
        return cwd.join(path).to_string_lossy().to_string();
    }
    input.to_string()
}

fn guess_image_mime(path: &std::path::Path) -> Option<String> {
    let ext = path.extension()?.to_str()?.to_lowercase();
    Some(match ext.as_str() {
        "png" => "image/png".to_string(),
        "jpg" | "jpeg" => "image/jpeg".to_string(),
        "gif" => "image/gif".to_string(),
        "webp" => "image/webp".to_string(),
        _ => return None,
    })
}

/// Resolve a `list_local_models()` tool call locally. Queries the active
/// provider's model-list endpoint and returns a markdown bullet list. Errors
/// fall through as a model-readable error string.
async fn resolve_list_local_models(client: &LocalAgentClient) -> String {
    let provider = client.provider_label();
    match client.list_model_names().await {
        Ok(models) if models.is_empty() => format!(
            "No {provider} models are available."
        ),
        Ok(models) => {
            let mut out = format!("Available {provider} models:\n");
            for (name, size) in models {
                match size {
                    Some(bytes) => {
                        let mb = bytes as f64 / (1024.0 * 1024.0);
                        if mb >= 1024.0 {
                            out.push_str(&format!("- `{}` ({:.1} GB)\n", name, mb / 1024.0));
                        } else {
                            out.push_str(&format!("- `{}` ({:.0} MB)\n", name, mb));
                        }
                    }
                    None => out.push_str(&format!("- `{}`\n", name)),
                }
            }
            out.push_str(
                "\nSwitch models with /model, or edit settings.toml under \
                 `[agents.warp_agent.local_agent]`.",
            );
            out
        }
        Err(e) => format!("Failed to list {provider} models: {e}"),
    }
}

/// Resolve a `read_skill(name)` tool call locally. Returns the SKILL.md body
/// of the matching skill, or an error message describing what went wrong
/// (skill not found, no `name` argument, etc.) — formatted for the model.
fn resolve_read_skill(arguments: &serde_json::Value, skills: &[SkillSummary]) -> String {
    let name = arguments
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if name.is_empty() {
        return "Error: read_skill called without a `name` argument. Available skills are listed in the system prompt.".to_string();
    }
    let Some(skill) = find_skill(skills, name) else {
        let available: Vec<&str> = skills.iter().map(|s| s.name.as_str()).collect();
        return format!(
            "Error: no skill named `{name}`. Available skills: {}",
            if available.is_empty() {
                "(none in this project)".to_string()
            } else {
                available.join(", ")
            }
        );
    };
    match read_skill_body(&skill) {
        Some(body) => format!("Skill `{}` contents:\n\n{body}", skill.name),
        None => format!(
            "Error: failed to read skill file at {}",
            skill.path.display()
        ),
    }
}

/// Pre-emptive refusal of obviously-destructive shell commands so a
/// well-meaning model can't propose to wreck the user's machine. Allowed
/// commands fall through to Warp's executor and its real permission UI.
fn denylist_check(tool_name: &str, arguments: &serde_json::Value) -> Option<&'static str> {
    if tool_name != "run_shell" {
        return None;
    }
    let cmd = arguments
        .get("command")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();

    const PREFIXES: &[(&str, &str)] = &[
        ("sudo ", "elevated privileges (sudo) are not allowed"),
        ("rm -rf /", "rm -rf on root path is destructive"),
        ("mkfs", "filesystem formatting is destructive"),
        (":(){:|:&};:", "fork bomb pattern"),
    ];
    for (prefix, reason) in PREFIXES {
        if cmd.starts_with(prefix) {
            return Some(reason);
        }
    }
    const NEEDLES: &[(&str, &str)] = &[
        ("dd of=/dev/", "raw write to a block device"),
        ("> /dev/sd", "raw write to a block device"),
        ("chmod -R 777 /", "recursive chmod on root path"),
        ("chown -R", "recursive ownership change"),
    ];
    for (needle, reason) in NEEDLES {
        if cmd.contains(needle) {
            return Some(reason);
        }
    }
    None
}

// -- Tool advertisement -------------------------------------------------------

/// LLM-facing tool name prefix for MCP tools.
/// We namespace `<tool_name>` from server `<server_id>` as
/// `mcp__<server_id>__<tool_name>` so the model can pick a specific MCP tool
/// AND we can recover (server_id, tool_name) on dispatch.
const MCP_TOOL_PREFIX: &str = "mcp__";
const MCP_NAMESPACE_SEPARATOR: &str = "__";

/// Build the LLM-facing namespaced tool name for an MCP tool.
fn mcp_tool_name(server_id: &str, tool_name: &str) -> String {
    let safe_server = sanitize_tool_name_part(server_id);
    let safe_tool = sanitize_tool_name_part(tool_name);
    format!("{MCP_TOOL_PREFIX}{safe_server}{MCP_NAMESPACE_SEPARATOR}{safe_tool}")
}

/// Split a namespaced MCP tool name back into (server_id, tool_name).
/// Returns None if `name` is not an MCP-namespaced name.
fn split_mcp_tool_name(name: &str) -> Option<(&str, &str)> {
    let rest = name.strip_prefix(MCP_TOOL_PREFIX)?;
    rest.split_once(MCP_NAMESPACE_SEPARATOR)
}

/// Sanitize a server id or tool name into characters allowed by OpenAI's
/// function-name spec (`[A-Za-z0-9_-]`). Other characters become `_`.
fn sanitize_tool_name_part(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect()
}

/// Locate the original (server_id, tool_name) inside the MCP context that a
/// namespaced LLM tool name refers to. We use this on dispatch because the
/// proto wants the un-prefixed `name` and the actual `server_id`.
fn lookup_mcp_tool<'a>(
    mcp: Option<&'a MCPContext>,
    namespaced: &str,
) -> Option<(&'a str, &'a str)> {
    let (sani_server, sani_tool) = split_mcp_tool_name(namespaced)?;
    let mcp = mcp?;
    for server in &mcp.servers {
        if sanitize_tool_name_part(&server.id) != sani_server {
            continue;
        }
        for tool in &server.tools {
            if sanitize_tool_name_part(&tool.name) == sani_tool {
                return Some((server.id.as_str(), tool.name.as_ref()));
            }
        }
    }
    None
}

/// Convert a `serde_json::Value::Object` (or wrap a non-object value) into
/// a `prost_types::Struct` suitable for the `args` field of `CallMCPTool`.
fn args_to_struct(value: &serde_json::Value) -> prost_types::Struct {
    match value {
        serde_json::Value::Object(map) => prost_types::Struct {
            fields: map
                .iter()
                .map(|(k, v)| (k.clone(), json_to_proto_value(v)))
                .collect(),
        },
        _ => prost_types::Struct::default(),
    }
}

fn json_to_proto_value(value: &serde_json::Value) -> prost_types::Value {
    use prost_types::value::Kind;
    let kind = match value {
        serde_json::Value::Null => Kind::NullValue(0),
        serde_json::Value::Bool(b) => Kind::BoolValue(*b),
        serde_json::Value::Number(n) => Kind::NumberValue(n.as_f64().unwrap_or(0.0)),
        serde_json::Value::String(s) => Kind::StringValue(s.clone()),
        serde_json::Value::Array(arr) => Kind::ListValue(prost_types::ListValue {
            values: arr.iter().map(json_to_proto_value).collect(),
        }),
        serde_json::Value::Object(_) => Kind::StructValue(args_to_struct(value)),
    };
    prost_types::Value { kind: Some(kind) }
}

/// The set of tools advertised to the model in this build.
fn available_tools(
    mcp: Option<&MCPContext>,
    skills: &[SkillSummary],
    vision_supported: bool,
) -> Vec<ToolDef> {
    let mut tools = vec![
        ToolDef::function(ToolFunctionDef {
            name: "run_shell".to_string(),
            description:
                "Run a shell command in the user's terminal and return stdout/stderr. \
                 The user will be asked to approve each command before it runs. \
                 Use for any action that requires running builds/tests, modifying \
                 files, or general command-line work — but prefer the dedicated \
                 read_files, grep, and file_glob tools for those specific tasks."
                    .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The exact shell command to execute. Must be a single line."
                    }
                },
                "required": ["command"]
            }),
        }),
        ToolDef::function(ToolFunctionDef {
            name: "read_files".to_string(),
            description:
                "Read the contents of one or more files in the user's project. \
                 Use this instead of `cat` / `head` / `tail` for inspecting files."
                    .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Absolute or working-dir-relative paths to read."
                    }
                },
                "required": ["paths"]
            }),
        }),
        ToolDef::function(ToolFunctionDef {
            name: "grep".to_string(),
            description:
                "Search for one or more patterns inside files. Use instead of \
                 `grep` / `rg` for finding code or text matches."
                    .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Patterns to search for. Plain substrings or regex."
                    },
                    "path": {
                        "type": "string",
                        "description": "Directory or file to search in. Defaults to current dir if omitted."
                    }
                },
                "required": ["queries"]
            }),
        }),
        ToolDef::function(ToolFunctionDef {
            name: "file_glob".to_string(),
            description:
                "Find files whose names match glob patterns (?, *, []). Use \
                 instead of `find` / `ls` recursion for locating files."
                    .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "patterns": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Glob patterns to match file names against."
                    },
                    "search_dir": {
                        "type": "string",
                        "description": "Directory to search in. Defaults to current dir if omitted."
                    },
                    "max_matches": {
                        "type": "integer",
                        "description": "Optional cap on matches returned. 0 = unlimited."
                    }
                },
                "required": ["patterns"]
            }),
        }),
    ];

    // Always available: the model can list which Ollama models are pulled.
    // Useful when the user asks "what local models do I have".
    tools.push(ToolDef::function(ToolFunctionDef {
        name: "list_local_models".to_string(),
        description:
            "List the Ollama models installed on the user's machine. Use \
             when the user asks what local/Ollama models are available, \
             which models they can pick, or similar."
                .to_string(),
        parameters: json!({
            "type": "object",
            "properties": {}
        }),
    }));

    // Vision-capable models can attach images via `view_image`. Skipping the
    // ToolDef when the active model doesn't support vision avoids wasting
    // round-trips on attachments the model can't actually consume.
    if vision_supported {
        tools.push(ToolDef::function(ToolFunctionDef {
            name: "view_image".to_string(),
            description:
                "Attach one or more image files (png/jpg/gif/webp) to the conversation \
                 so you can see them in your next response. Use this whenever the user \
                 asks you to analyze, describe, or work with images, screenshots, or \
                 video frames. Up to 8 images per call; each capped at 4 MB."
                    .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Absolute or cwd-relative paths to image files. \
                                        Order is preserved in the attached message."
                    }
                },
                "required": ["paths"]
            }),
        }));
    }

    // `read_skill` is only meaningful when at least one skill exists.
    if !skills.is_empty() {
        tools.push(ToolDef::function(ToolFunctionDef {
            name: "read_skill".to_string(),
            description:
                "Load the full instructions for one of the available skills \
                 listed in the system prompt. Pass the skill's name as it \
                 appears in that listing. Use this when the user's request \
                 closely matches a skill's description."
                    .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "The exact name of the skill from the available skills list."
                    }
                },
                "required": ["name"]
            }),
        }));
    }

    // Append one ToolDef per MCP tool so the model can call any tool exposed
    // by the user's configured MCP servers. Names are namespaced to allow
    // round-trip recovery of (server_id, tool_name) on dispatch.
    if let Some(mcp) = mcp {
        for server in &mcp.servers {
            for tool in &server.tools {
                let parameters = serde_json::Value::Object((*tool.input_schema).clone());
                let description = tool
                    .description
                    .as_deref()
                    .map(|s| s.to_string())
                    .unwrap_or_default();
                // Hint the server name in the description so the model can
                // pick between similar tools across servers.
                let mut full_description = String::new();
                if !server.name.is_empty() {
                    full_description.push_str(&format!("[{}] ", server.name));
                }
                full_description.push_str(&description);

                tools.push(ToolDef::function(ToolFunctionDef {
                    name: mcp_tool_name(&server.id, &tool.name),
                    description: full_description,
                    parameters,
                }));
            }
        }
    }

    tools
}

// -- Proto event builders -----------------------------------------------------

fn make_init_event(conversation_id: &str, request_id: &str) -> api::ResponseEvent {
    api::ResponseEvent {
        r#type: Some(api_response_event::Type::Init(
            api_response_event::StreamInit {
                request_id: request_id.to_string(),
                conversation_id: conversation_id.to_string(),
                run_id: String::new(),
            },
        )),
    }
}

fn make_create_task_event(task_id: &str) -> api::ResponseEvent {
    let task = api::Task {
        id: task_id.to_string(),
        description: String::new(),
        dependencies: None,
        messages: vec![],
        summary: String::new(),
        server_data: String::new(),
    };
    wrap_action(api_client_action::Action::CreateTask(
        api_client_action::CreateTask { task: Some(task) },
    ))
}

fn make_empty_assistant_message_event(
    task_id: &str,
    message_id: &str,
    request_id: &str,
) -> api::ResponseEvent {
    let msg = build_assistant_message(task_id, message_id, request_id, String::new());
    wrap_action(api_client_action::Action::AddMessagesToTask(
        api_client_action::AddMessagesToTask {
            task_id: task_id.to_string(),
            messages: vec![msg],
        },
    ))
}

fn make_append_event(
    task_id: &str,
    message_id: &str,
    request_id: &str,
    delta: String,
) -> api::ResponseEvent {
    let msg = build_assistant_message(task_id, message_id, request_id, delta);
    let mask = prost_types::FieldMask {
        paths: vec!["agent_output.text".to_string()],
    };
    wrap_action(api_client_action::Action::AppendToMessageContent(
        api_client_action::AppendToMessageContent {
            task_id: task_id.to_string(),
            message: Some(msg),
            mask: Some(mask),
        },
    ))
}

fn build_assistant_message(
    task_id: &str,
    message_id: &str,
    request_id: &str,
    text: String,
) -> api::Message {
    api::Message {
        id: message_id.to_string(),
        task_id: task_id.to_string(),
        server_message_data: String::new(),
        citations: vec![],
        message: Some(api::message::Message::AgentOutput(
            api::message::AgentOutput { text },
        )),
        request_id: request_id.to_string(),
        timestamp: None,
    }
}

/// Emit a `Message::ToolCall`. Warp's UI renders the styled command pill and
/// shows the "OK if I run this command?" permission prompt; on Run, Warp's
/// executor dispatches the action through the user's pty.
fn make_tool_call_event(
    task_id: &str,
    request_id: &str,
    tool_call_id: &str,
    tool_name: &str,
    arguments: &serde_json::Value,
    mcp_context: Option<&MCPContext>,
) -> Option<api::ResponseEvent> {
    // MCP tools are namespaced as `mcp__{server}__{tool}`. Pull the original
    // server_id + tool_name from the MCP context (the sanitized form might
    // not round-trip exactly).
    if tool_name.starts_with(MCP_TOOL_PREFIX) {
        let (server_id, real_name) = lookup_mcp_tool(mcp_context, tool_name)?;
        let args = args_to_struct(arguments);
        let tool = api::message::tool_call::Tool::CallMcpTool(api::message::tool_call::CallMcpTool {
            name: real_name.to_string(),
            args: Some(args),
            server_id: server_id.to_string(),
        });
        let msg = api::Message {
            id: Uuid::new_v4().to_string(),
            task_id: task_id.to_string(),
            server_message_data: String::new(),
            citations: vec![],
            message: Some(api::message::Message::ToolCall(api::message::ToolCall {
                tool_call_id: tool_call_id.to_string(),
                tool: Some(tool),
            })),
            request_id: request_id.to_string(),
            timestamp: None,
        };
        return Some(wrap_action(api_client_action::Action::AddMessagesToTask(
            api_client_action::AddMessagesToTask {
                task_id: task_id.to_string(),
                messages: vec![msg],
            },
        )));
    }

    let tool = match tool_name {
        "run_shell" => {
            let command = arguments
                .get("command")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            api::message::tool_call::Tool::RunShellCommand(api::message::tool_call::RunShellCommand {
                command,
                is_read_only: false,
                uses_pager: false,
                citations: vec![],
                is_risky: false,
                wait_until_complete_value: None,
                risk_category: api::RiskCategory::Unspecified.into(),
            })
        }
        "read_files" => {
            let paths = arguments
                .get("paths")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str())
                        .map(|name| api::message::tool_call::read_files::File {
                            name: name.to_string(),
                            line_ranges: vec![],
                        })
                        .collect()
                })
                .unwrap_or_default();
            api::message::tool_call::Tool::ReadFiles(api::message::tool_call::ReadFiles { files: paths })
        }
        "grep" => {
            let queries = arguments
                .get("queries")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str())
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let path = arguments
                .get("path")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            api::message::tool_call::Tool::Grep(api::message::tool_call::Grep { queries, path })
        }
        "file_glob" => {
            let patterns = arguments
                .get("patterns")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str())
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let search_dir = arguments
                .get("search_dir")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let max_matches = arguments
                .get("max_matches")
                .and_then(|v| v.as_i64())
                .unwrap_or(0) as i32;
            api::message::tool_call::Tool::FileGlobV2(api::message::tool_call::FileGlobV2 {
                patterns,
                search_dir,
                max_matches,
                max_depth: 0,
                min_depth: 0,
            })
        }
        _ => return None,
    };
    let msg = api::Message {
        id: Uuid::new_v4().to_string(),
        task_id: task_id.to_string(),
        server_message_data: String::new(),
        citations: vec![],
        message: Some(api::message::Message::ToolCall(api::message::ToolCall {
            tool_call_id: tool_call_id.to_string(),
            tool: Some(tool),
        })),
        request_id: request_id.to_string(),
        timestamp: None,
    };
    Some(wrap_action(api_client_action::Action::AddMessagesToTask(
        api_client_action::AddMessagesToTask {
            task_id: task_id.to_string(),
            messages: vec![msg],
        },
    )))
}

fn make_finished_done_event() -> api::ResponseEvent {
    api::ResponseEvent {
        r#type: Some(api_response_event::Type::Finished(
            api_response_event::StreamFinished {
                reason: Some(stream_finished_event::Reason::Done(
                    stream_finished_event::Done {},
                )),
                conversation_usage_metadata: None,
                token_usage: vec![],
                should_refresh_model_config: false,
                request_cost: None,
            },
        )),
    }
}

fn make_finished_internal_error(message: String) -> api::ResponseEvent {
    api::ResponseEvent {
        r#type: Some(api_response_event::Type::Finished(
            api_response_event::StreamFinished {
                reason: Some(stream_finished_event::Reason::InternalError(
                    stream_finished_event::InternalError { message },
                )),
                conversation_usage_metadata: None,
                token_usage: vec![],
                should_refresh_model_config: false,
                request_cost: None,
            },
        )),
    }
}

fn wrap_action(action: api_client_action::Action) -> api::ResponseEvent {
    api::ResponseEvent {
        r#type: Some(api_response_event::Type::ClientActions(
            api_response_event::ClientActions {
                actions: vec![api::ClientAction {
                    action: Some(action),
                }],
            },
        )),
    }
}

// -- System prompt ------------------------------------------------------------

/// Cap the total size of project context we inject so a deep tree or huge
/// CLAUDE.md doesn't blow out the context window.
const PROJECT_CONTEXT_BUDGET: usize = 4096;

fn build_system_prompt(
    session_cwd: Option<&str>,
    skills: &[SkillSummary],
    vision_supported: bool,
    active_agent: Option<&super::local_agents::AgentDefinition>,
) -> Option<String> {
    let cwd_string = session_cwd
        .map(str::to_string)
        .or_else(|| std::env::current_dir().ok().map(|p| p.display().to_string()))
        .unwrap_or_default();
    let os = std::env::consts::OS;

    let vision_line = if vision_supported {
        "- `view_image` — attach one or more image files (png/jpg/gif/webp) so you can see them in your next response. \
         CALL THIS BEFORE answering any question that requires looking at an image, screenshot, or video frame.\n"
    } else {
        ""
    };

    // Agent persona prefix. The body of the agent's markdown file establishes
    // role / personality / responsibilities; it goes first so it sets the
    // tone before our tool-scaffolding instructions.
    let mut prompt = String::new();
    if let Some(agent) = active_agent {
        let body = super::local_agents::read_agent_body(agent);
        if !body.is_empty() {
            prompt.push_str(&body);
            prompt.push_str("\n\n---\n\n");
        }
    }

    prompt.push_str(&format!(
        "You are Warp's local agent, running offline against a local model. \
         The user is working in a terminal on {os} with current directory `{cwd_string}`.\n\
         \n\
         You have these tools available:\n\
         - `run_shell` — propose a shell command for the user to approve and run.\n\
         - `read_files` — read the contents of one or more files.\n\
         - `grep` — search for patterns inside files.\n\
         - `file_glob` — find files whose names match glob patterns.\n\
         {vision_line}\
         (Plus any MCP tools the user's environment exposes; those are namespaced as `mcp__server__tool`.)\n\
         \n\
         Prefer the dedicated tools (read_files / grep / file_glob) over `run_shell` for those tasks. \
         The user is asked to approve every tool call before it runs.\n\
         \n\
         If the user rejects a command, briefly acknowledge it in one short \
         sentence and ask what they'd like to do instead — do NOT silently \
         stop, do NOT retry the same command, do NOT pretend it succeeded.\n\
         \n\
         If a command is REFUSED by the safety policy (denylist), explain in \
         one sentence why it was blocked and suggest a safer alternative if \
         one exists.\n\
         \n\
         Be concise."
    ));

    // Inject project context if we resolved a real cwd. Best-effort: any
    // failure is silently elided so we don't disrupt the agent path.
    if let Some(cwd) = session_cwd.map(std::path::Path::new) {
        if cwd.is_dir() {
            let context = gather_project_context(cwd, PROJECT_CONTEXT_BUDGET);
            if !context.is_empty() {
                prompt.push_str("\n\n---\nProject context:\n");
                prompt.push_str(&context);
            }
        }
    }

    let skills_block = render_available_skills(skills);
    if !skills_block.is_empty() {
        prompt.push_str("\n\n---");
        prompt.push_str(&skills_block);
    }

    Some(prompt)
}

/// Collect a compact snapshot of the current project for the system prompt:
/// shallow file tree, the first ambient-context markdown file we find, and
/// recent git log. Total output capped at `budget` bytes.
fn gather_project_context(cwd: &std::path::Path, budget: usize) -> String {
    let mut out = String::new();
    let mut remaining = budget;

    // 1. Ambient context markdown — pick the first one that exists.
    const AMBIENT_NAMES: &[&str] = &["CLAUDE.md", "WARP.md", "AGENTS.md"];
    for name in AMBIENT_NAMES {
        let path = cwd.join(name);
        if let Ok(content) = std::fs::read_to_string(&path) {
            let header = format!("\n## {name}\n");
            let snippet = truncate_for_budget(&content, remaining.saturating_sub(header.len()));
            out.push_str(&header);
            out.push_str(&snippet);
            remaining = budget.saturating_sub(out.len());
            break; // only inject one
        }
    }

    // 2. Shallow file listing of cwd (sorted, capped).
    if remaining > 100 {
        if let Ok(entries) = std::fs::read_dir(cwd) {
            let mut names: Vec<String> = entries
                .filter_map(|e| e.ok())
                .filter_map(|e| {
                    let name = e.file_name().to_string_lossy().to_string();
                    // Skip dotfiles except a curated allowlist that's
                    // genuinely useful in agent decisions.
                    if name.starts_with('.')
                        && !matches!(name.as_str(), ".gitignore" | ".env.example")
                    {
                        return None;
                    }
                    let kind = e.file_type().ok()?;
                    Some(if kind.is_dir() { format!("{name}/") } else { name })
                })
                .collect();
            names.sort();
            names.truncate(50); // cap entry count
            let listing = format!("\n## Top-level entries ({} shown)\n{}\n", names.len(), names.join("\n"));
            let listing = truncate_for_budget(&listing, remaining);
            out.push_str(&listing);
            remaining = budget.saturating_sub(out.len());
        }
    }

    // 3. Recent git log if cwd is a repo. We invoke `git` synchronously
    //    here — running during prompt construction is acceptable; the
    //    cost is bounded.
    if remaining > 100 && cwd.join(".git").exists() {
        let output = std::process::Command::new("git")
            .args(["log", "--oneline", "-n", "10", "--no-decorate"])
            .current_dir(cwd)
            .output();
        if let Ok(out_data) = output {
            if out_data.status.success() {
                let text = String::from_utf8_lossy(&out_data.stdout);
                if !text.trim().is_empty() {
                    let header = "\n## Recent commits\n";
                    let body = truncate_for_budget(&text, remaining.saturating_sub(header.len()));
                    out.push_str(header);
                    out.push_str(&body);
                }
            }
        }
    }

    out
}

/// Truncate `s` to fit within `budget` UTF-8 bytes, appending an ellipsis if
/// truncation happened.
fn truncate_for_budget(s: &str, budget: usize) -> String {
    if budget == 0 {
        return String::new();
    }
    if s.len() <= budget {
        return s.to_string();
    }
    let cut = s.char_indices().take_while(|(i, _)| *i + 1 < budget.saturating_sub(20)).last();
    match cut {
        Some((idx, _)) => {
            let mut t = s[..idx].to_string();
            t.push_str("\n... (truncated)\n");
            t
        }
        None => String::new(),
    }
}

// -- Compile-time check that our event helpers produce the right item type ----
const _: fn() = || {
    let _: Event = Ok::<_, std::sync::Arc<AIApiError>>(make_finished_done_event());
};
