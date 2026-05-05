//! Cache of locally-installed model names from the active local provider
//! (Ollama or Gemini), used to populate Warp's `/model` picker when the local
//! agent backend is active.
//!
//! The picker reads `cached_models()` synchronously. We refresh the cache off
//! the main thread via `refresh_in_background()`, kicked at app startup and
//! whenever the picker opens. If the upstream is slow or unreachable, the
//! picker falls back to whatever was last cached (possibly empty on first
//! launch).
//!
//! Despite the file name (kept for git-history clarity), the cache is
//! provider-agnostic at the picker layer — entries are normalized to a
//! `(name, provider)` pair.

use std::sync::Mutex;
use std::sync::OnceLock;

use local_agent::{GeminiClient, GeminiConfig, OllamaClient, OllamaConfig};

const ENV_BASE_URL: &str = "WARP_LOCAL_AGENT_OLLAMA_BASE_URL";

/// Which provider the cached entry came from. Mirrors
/// [`crate::ai::llms::LLMProvider::Ollama` | `crate::ai::llms::LLMProvider::Gemini`]
/// for the picker rendering layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachedProvider {
    Ollama,
    Gemini,
}

#[derive(Debug, Clone)]
pub struct CachedModel {
    pub name: String,
    pub provider: CachedProvider,
}

fn cache() -> &'static Mutex<Vec<CachedModel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedModel>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

/// Returns the most recently fetched model list. Returns an empty vector if
/// the cache hasn't been populated yet or the daemon was unreachable.
pub fn cached_models() -> Vec<CachedModel> {
    cache().lock().map(|g| g.clone()).unwrap_or_default()
}

/// Spawns a background task that queries the active provider and updates the
/// cache. Best-effort — failures are logged at debug level.
///
/// Callable from any context: prefers the current Tokio runtime when one is
/// available, otherwise falls back to a worker thread with its own one-shot
/// runtime (init-time call sites like `LLMPreferences::new` fire before the
/// main runtime is on the calling thread).
pub fn refresh_in_background() {
    let cfg = match resolve_provider_config() {
        Some(cfg) => cfg,
        None => {
            // Local agent disabled or misconfigured — clear stale entries so
            // the picker doesn't show old models from a different provider.
            if let Ok(mut guard) = cache().lock() {
                guard.clear();
            }
            return;
        }
    };
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move { run_refresh(cfg).await });
    } else {
        std::thread::spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(e) => {
                    log::debug!("local_agent: failed to build tokio rt for model refresh: {e}");
                    return;
                }
            };
            rt.block_on(run_refresh(cfg));
        });
    }
}

async fn run_refresh(cfg: ResolvedProviderConfig) {
    let result: Result<Vec<CachedModel>, anyhow::Error> = match cfg {
        ResolvedProviderConfig::Ollama { base_url } => fetch_ollama(&base_url).await,
        ResolvedProviderConfig::Gemini { api_key, base_url } => {
            fetch_gemini(&api_key, base_url.as_deref()).await
        }
    };
    match result {
        Ok(models) => {
            if let Ok(mut guard) = cache().lock() {
                *guard = models;
            }
        }
        Err(e) => {
            log::debug!("local_agent: model refresh failed: {e}");
        }
    }
}

async fn fetch_ollama(base_url: &str) -> Result<Vec<CachedModel>, anyhow::Error> {
    let cfg = OllamaConfig::with_base_url(base_url)?;
    let client = OllamaClient::new(cfg)?;
    Ok(client
        .list_models()
        .await?
        .into_iter()
        .map(|m| CachedModel {
            name: m.name,
            provider: CachedProvider::Ollama,
        })
        .collect())
}

async fn fetch_gemini(
    api_key: &str,
    base_url: Option<&str>,
) -> Result<Vec<CachedModel>, anyhow::Error> {
    let cfg = match base_url {
        Some(url) => GeminiConfig::with_base_url(api_key, url)?,
        None => GeminiConfig::new(api_key)?,
    };
    let client = GeminiClient::new(cfg)?;
    Ok(client
        .list_models()
        .await?
        .into_iter()
        .map(|m| CachedModel {
            name: m.name,
            provider: CachedProvider::Gemini,
        })
        .collect())
}

enum ResolvedProviderConfig {
    Ollama {
        base_url: String,
    },
    Gemini {
        api_key: String,
        base_url: Option<String>,
    },
}

/// Read the provider + creds out of the same precedence the bridge uses:
/// env var (Ollama-only) > settings.toml > legacy local_agent.toml. Returns
/// `None` if the local agent isn't enabled or the active provider is missing
/// required config (e.g. Gemini without an API key).
fn resolve_provider_config() -> Option<ResolvedProviderConfig> {
    if let Ok(_model) = std::env::var("WARP_LOCAL_AGENT_OLLAMA_MODEL") {
        if !_model.trim().is_empty() {
            let base_url = std::env::var(ENV_BASE_URL)
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "http://localhost:11434".to_string());
            return Some(ResolvedProviderConfig::Ollama { base_url });
        }
    }

    if let Some(cfg) = read_from_settings_toml() {
        return Some(cfg);
    }

    if let Some(cfg) = read_from_legacy_toml() {
        return Some(cfg);
    }

    None
}

fn read_from_settings_toml() -> Option<ResolvedProviderConfig> {
    let path = warp_core::paths::config_local_dir().join("settings.toml");
    let text = std::fs::read_to_string(&path).ok()?;
    let parsed: toml::Value = text.parse().ok()?;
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
    let provider = stanza
        .get("provider")
        .and_then(|v| v.as_str())
        .unwrap_or("ollama");
    let base_url = stanza
        .get("base_url")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty());
    match provider {
        "gemini" => {
            let api_key = stanza
                .get("gemini_api_key")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .filter(|s| !s.trim().is_empty())?;
            Some(ResolvedProviderConfig::Gemini { api_key, base_url })
        }
        _ => Some(ResolvedProviderConfig::Ollama {
            base_url: base_url.unwrap_or_else(|| "http://localhost:11434".to_string()),
        }),
    }
}

fn read_from_legacy_toml() -> Option<ResolvedProviderConfig> {
    let path = warp_core::paths::data_dir().join("local_agent.toml");
    let text = std::fs::read_to_string(&path).ok()?;
    let parsed: toml::Value = text.parse().ok()?;
    let enabled = parsed
        .get("enabled")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !enabled {
        return None;
    }
    let provider = parsed
        .get("provider")
        .and_then(|v| v.as_str())
        .unwrap_or("ollama");
    let base_url = parsed
        .get("base_url")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty());
    match provider {
        "gemini" => {
            let api_key = parsed
                .get("gemini_api_key")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .filter(|s| !s.trim().is_empty())?;
            Some(ResolvedProviderConfig::Gemini { api_key, base_url })
        }
        _ => Some(ResolvedProviderConfig::Ollama {
            base_url: base_url.unwrap_or_else(|| "http://localhost:11434".to_string()),
        }),
    }
}
