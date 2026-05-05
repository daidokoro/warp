// On Windows, we don't want to display a console window when the application is running in release
// builds. See https://doc.rust-lang.org/reference/runtime.html#the-windows_subsystem-attribute.
#![cfg_attr(feature = "release_bundle", windows_subsystem = "windows")]

use anyhow::Result;
use warp_core::{
    channel::{Channel, ChannelConfig, ChannelState, OzConfig, WarpServerConfig},
    AppId,
};

/// Feature flags we want lit up in the OSS build for the offline-agent
/// workflow.
///
/// - `HOANotifications` powers the CLI agent notification mailbox, session
///   status tracking, and the toast stack.
/// - `OpenCodeNotifications` / `CodexNotifications` / `GeminiNotifications`
///   surface the install-chip UI for those agents' Warp plugins.
/// - `AgentManagementView` enables the dedicated agent-management workspace
///   (sessions list, filters, jump-to-pane).
/// - `AgentManagementDetailsView` adds the per-session details panel that
///   opens when you click a session card.
/// - `VerticalTabs` switches the tab bar to a vertical left rail — fits the
///   multi-agent management workflow where each agent lives in its own tab.
/// - `VerticalTabsSummaryMode` adds the agent-aware summary metadata
///   (status / last activity) to each tab.
///
/// Adding these here mirrors what dogfood/preview channels get by default —
/// without pulling in the rest of `DOGFOOD_FLAGS`, which includes a lot of
/// unrelated things.
const OSS_EXTRA_FEATURES: &[warp_core::features::FeatureFlag] = &[
    warp_core::features::FeatureFlag::HOANotifications,
    warp_core::features::FeatureFlag::OpenCodeNotifications,
    warp_core::features::FeatureFlag::CodexNotifications,
    warp_core::features::FeatureFlag::GeminiNotifications,
    warp_core::features::FeatureFlag::AgentManagementView,
    warp_core::features::FeatureFlag::AgentManagementDetailsView,
    warp_core::features::FeatureFlag::VerticalTabs,
    warp_core::features::FeatureFlag::VerticalTabsSummaryMode,
];

// Simple wrapper around warp::run() for Warp OSS builds.
fn main() -> Result<()> {
    let mut state = ChannelState::new(
        Channel::Oss,
        ChannelConfig {
            app_id: AppId::new("dev", "warp", "WarpOss"),
            logfile_name: "warp-oss.log".into(),
            server_config: WarpServerConfig::production(),
            oz_config: OzConfig::production(),
            telemetry_config: None,
            crash_reporting_config: None,
            autoupdate_config: None,
            mcp_static_config: None,
        },
    );
    state = state.with_additional_features(OSS_EXTRA_FEATURES);
    if cfg!(debug_assertions) {
        state = state.with_additional_features(warp_core::features::DEBUG_FLAGS);
    }
    ChannelState::set(state);

    warp::run()
}

// If we're not using an external plist, embed the following as the Info.plist.
#[cfg(all(not(feature = "extern_plist"), target_os = "macos"))]
embed_plist::embed_info_plist_bytes!(r#"
    <?xml version="1.0" encoding="UTF-8"?>
    <!DOCTYPE plist PUBLIC "-//Apple Computer//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
    <plist version="1.0">
    <dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>English</string>
    <key>CFBundleDisplayName</key>
    <string>WarpOss</string>
    <key>CFBundleExecutable</key>
    <string>warp-oss</string>
    <key>CFBundleIdentifier</key>
    <string>dev.warp.WarpOss</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>WarpOss</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>0.1.0</string>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.developer-tools</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>UIDesignRequiresCompatibility</key>
    <true/>
    <key>CFBundleURLTypes</key>
    <array><dict><key>CFBundleURLName</key><string>Custom App</string><key>CFBundleURLSchemes</key><array><string>warposs</string></array></dict></array>
    <key>NSHumanReadableCopyright</key>
    <string>© 2026, Denver Technologies, Inc</string>
    </dict>
    </plist>
"#.as_bytes());
