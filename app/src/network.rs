use std::future::Future;
use std::sync::OnceLock;

use warpui::{Entity, ModelContext, SingletonEntity};

use crate::util::sync::Condition;

/// Returns `true` if the local-Ollama agent backend is configured. Cached on
/// first call. We use this to short-circuit `NetworkStatus::is_online` so AI
/// surfaces stay enabled when the real network is down — the local agent
/// doesn't care, and gating the UI offline turns the agent panel useless.
fn local_agent_active() -> bool {
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| {
        // Env var: any non-empty value opts in.
        if let Ok(v) = std::env::var("WARP_LOCAL_AGENT_OLLAMA_MODEL") {
            if !v.trim().is_empty() {
                return true;
            }
        }
        // TOML config: same path the agent api uses. Cheap to read once.
        let path = warp_core::paths::data_dir().join("local_agent.toml");
        if let Ok(text) = std::fs::read_to_string(&path) {
            return text.lines().any(|l| {
                let t = l.trim();
                t == "enabled = true" || t == "enabled=true"
            });
        }
        false
    })
}

/// Represents whether the client is connected to the network.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum NetworkStatusKind {
    /// The client is successfully connected to the network.
    /// When the app starts, we assume the client is connected to the network.
    /// If they actually weren't, we'd emit a network changed event immediately.
    /// If they were indeed connected, we _wouldn't_ emit an event (because there isn't a new status).
    #[default]
    Online,

    /// The client is not connected to the network.
    Offline,
}

/// Model that tracks the client's network connectivity status.
///
/// This model emits `NetworkStatusEvent::NetworkStatusChanged` when the network status changes.
/// It also provides `wait_until_online()` to asynchronously wait for network connectivity.
pub struct NetworkStatus {
    status: NetworkStatusKind,
    /// A condition that resolves when the client regains connectivity.
    /// This is `Some` when offline, and `None` when online.
    pending_reconnect: Option<Condition>,
}

impl NetworkStatus {
    pub fn new() -> Self {
        Self {
            status: NetworkStatusKind::Online,
            pending_reconnect: None,
        }
    }

    /// Returns the current network status.
    pub fn status(&self) -> NetworkStatusKind {
        self.status
    }

    /// Returns true if the client is currently online.
    ///
    /// In a local-only build with the Ollama agent enabled we short-circuit
    /// to `true` regardless of the real network — AI surfaces don't need
    /// internet, and gating them offline makes the agent panel useless. Other
    /// network-dependent features (cloud sync, telemetry, autoupdate) are
    /// already auth-gated and won't fire for this build.
    pub fn is_online(&self) -> bool {
        if local_agent_active() {
            return true;
        }
        self.status == NetworkStatusKind::Online
    }

    pub fn reachability_changed(&mut self, reachable: bool, ctx: &mut ModelContext<Self>) {
        let old_status = self.status;
        let new_status = if reachable {
            NetworkStatusKind::Online
        } else {
            NetworkStatusKind::Offline
        };

        if old_status != new_status {
            self.status = new_status;

            match new_status {
                NetworkStatusKind::Online => {
                    // Wake up anyone waiting for reconnection.
                    if let Some(condition) = self.pending_reconnect.take() {
                        condition.set();
                    }
                }
                NetworkStatusKind::Offline => {
                    // Create a fresh condition for the next reconnect.
                    self.pending_reconnect = Some(Condition::new());
                }
            }

            ctx.emit(NetworkStatusEvent::NetworkStatusChanged { new_status });
        }
    }

    /// Returns a future that resolves immediately if online, or waits until the next online
    /// transition if currently offline.
    pub fn wait_until_online(&self) -> impl Future<Output = ()> {
        let condition = self.pending_reconnect.clone();
        async move {
            if let Some(cond) = condition {
                cond.wait().await;
            }
            // If None, we're already online — return immediately.
        }
    }
}

impl Default for NetworkStatus {
    fn default() -> Self {
        Self::new()
    }
}

pub enum NetworkStatusEvent {
    NetworkStatusChanged { new_status: NetworkStatusKind },
}

impl Entity for NetworkStatus {
    type Event = NetworkStatusEvent;
}

impl SingletonEntity for NetworkStatus {}
