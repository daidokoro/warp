---
name: bundle-app
description: Build a runnable, ad-hoc-signed Warp `.app` bundle locally on macOS via `script/macos/bundle`. Use when the user wants a `.app` they can drag into `/Applications` (not just `cargo run`), wants to reproduce the bundling pipeline locally, or hits errors from the bundle script (missing `cargo-bundle` / `cargo-about` / `create-dmg`, codesign failures, Metal toolchain issues).
---

# bundle-app

`cargo run` produces a bare binary. `script/macos/bundle` produces an actual `WarpOss.app` (or `WarpDev.app`, `WarpLocal.app`, …) with all resources, plist updates, rpaths, settings schema, third-party licenses, dock-tile plugin, and codesigning applied. Use this skill when the user wants the real artifact.

This skill covers macOS only. For Linux see `script/linux/bundle*`; for Windows see `script/windows/bundle.ps1`.

## Quick start (local dev bundle)

```bash
./script/macos/bundle --selfsign --nouniversal --debug -c oss
```

That gives you:
- `--selfsign` — local Apple Development cert if present, else ad-hoc. Avoids the default `CODESIGN=true` path which pulls Warp's signing cert from GCP Secret Manager.
- `--nouniversal` — only your host arch (saves ~half the build).
- `--debug` — `dev` cargo profile (much faster than the default LTO release).
- `-c oss` — build the open-source channel; produces `WarpOss.app`.

Output: `target/<arch>-apple-darwin/<profile>/bundle/osx/<App>.app`. For a debug arm64 oss build that is `target/aarch64-apple-darwin/debug/bundle/osx/WarpOss.app`. Note the path uses the cargo *target dir* (`target/aarch64-apple-darwin/...`) — **not** `target/debug/bundle/...`.

To run or install:
```bash
open target/aarch64-apple-darwin/debug/bundle/osx/WarpOss.app
# or
cp -R target/aarch64-apple-darwin/debug/bundle/osx/WarpOss.app /Applications/
```

## Prerequisites

`./script/bootstrap` does **not** install everything the bundle script needs. Run these once, in addition:

```bash
# protoc — needed by warp_multi_agent_api build script
brew install protobuf

# cargo-bundle — the cargo subcommand the script invokes to assemble the .app
cargo install cargo-bundle

# cargo-about — generates THIRD_PARTY_LICENSES.txt during bundling
cargo install cargo-about --features=cli

# (optional) create-dmg — only needed if you want the final .dmg
brew install create-dmg
```

The Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`) is part of `./script/bootstrap` via `script/macos/install_build_deps`. If `xcrun metal --version` reports "missing Metal Toolchain", re-run that command — it sometimes fails fetching the asset catalog and just needs a retry.

## Useful flags (`script/macos/bundle`)

| Flag | What it does |
| --- | --- |
| `-c, --channel <name>` | Channel to build: `local`, `dev` (default), `preview`, `stable`, `oss`. Channel determines binary name, bundle id, app name, scheme, and feature set. |
| `--debug` | `dev` cargo profile. Without this you get `release-lto-debug_assertions` (dev/local) or `release-lto` (other channels). |
| `--nouniversal` | Build only the host arch instead of a universal binary. |
| `--arch <x86_64\|aarch64>` | Build a specific arch (implies `--nouniversal`). |
| `--selfsign` | Sign with a local Apple Development cert, falling back to ad-hoc. Use this for any local build — the default tries to fetch Warp's prod signing cert from GCP. |
| `--nosign` | Skip codesigning entirely. The .app may not launch on recent macOS without at least ad-hoc signing. |
| `--skip-build` | Don't recompile the binary; reuse what's in `target/`. Critical when the bundle script fails late and you want to resume without redoing the multi-minute compile. |
| `--check-only` | `cargo check` instead of producing a bundle. |
| `--features <list>` | Comma-separated extra cargo features appended to the default bundle feature set. |
| `--release-tag <tag>` | Set `GIT_RELEASE_TAG` for version stamping. |
| `--read-passwords-from-env` | Read `WARP_NOTARIZATION_PASSWORD`, `WARP_DEVELOPER_ID_CERT_PASSWORD`, `WARP_CODESIGN_KEYCHAIN_PASSWORD` from env instead of GCP Secret Manager. Only relevant when not using `--selfsign`. |
| `--dmg-name-suffix <s>` | Custom suffix on the produced `.dmg`. |
| `-o, --open` | Open the bundle's parent directory after success. |
| `--artifact <app\|cli>` | Bundle the desktop app (default) or just the CLI. |

Channels produce different artifacts:

| Channel | Bundle id | App name |
| --- | --- | --- |
| `local` | `dev.warp.Warp-Local` | `WarpLocal.app` |
| `dev` | `dev.warp.Warp-Dev` | `WarpDev.app` |
| `preview` | `dev.warp.WarpPreview` | `WarpPreview.app` |
| `stable` | `dev.warp.Warp` | `Warp.app` |
| `oss` | `dev.warp.WarpOss` | `WarpOss.app` |

## Common errors

The script uses `set -e` but the visible exit code can be masked when piped to `tee`. Always check the actual exit code and the very last lines of the log when something looks "done".

### `Could not find protoc`
Build script for `warp_multi_agent_api` needs `protoc` on PATH. Fix:
```bash
brew install protobuf
```

### `error: no such command: bundle`
`cargo-bundle` not installed. Fix:
```bash
cargo install cargo-bundle
./script/macos/bundle ... --skip-build   # resume without recompiling
```

### `error: no such command: about`
`cargo-about` not installed (required to generate `THIRD_PARTY_LICENSES.txt`). Fix:
```bash
cargo install cargo-about --features=cli   # the cli feature is required
./script/macos/bundle ... --skip-build
```

### `create-dmg: command not found`
The `.app` itself is already built and signed at this point — only the `.dmg` packaging step failed. For local install you can ignore it. To finish the script:
```bash
brew install create-dmg
./script/macos/bundle ... --skip-build
```

### `Skipping code-signing because passwords are not available in environment`
You ran without `--selfsign` or `--read-passwords-from-env` and don't have GCP secret access. The script falls back to ad-hoc when `--selfsign` is set; without it the bundle may end up unsigned. Re-run with `--selfsign`.

### `No Apple Development cert found, falling back to ad-hoc signing`
Informational with `--selfsign`. Ad-hoc is fine for local use; the .app will run on your machine but Gatekeeper will warn other users.

### `error: cannot execute tool 'metal' due to missing Metal Toolchain`
```bash
xcodebuild -downloadComponent MetalToolchain
```
If that errors with `Failed fetching catalog for assetType (com.apple.MobileAsset.MetalToolchain)`, retry — it's often transient on Apple's CDN.

## Resuming a failed run

The expensive step is the cargo build (multiple minutes from cold cache). Everything after — bundling, plist edits, license generation, signing, DMG — is fast. If the script fails after the build finished, **always re-run with `--skip-build`** so you don't recompile.

```bash
./script/macos/bundle --selfsign --nouniversal --debug -c oss --skip-build
```

## Verifying the result

```bash
APP=target/aarch64-apple-darwin/debug/bundle/osx/WarpOss.app
ls -la "$APP/Contents/MacOS/"          # binary present?
codesign -dv "$APP" 2>&1                # signature info
du -sh "$APP"                           # bundle size (debug builds are large; ~900MB)
open "$APP"                             # launch
```
