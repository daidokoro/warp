//! Discovery and parsing for Claude-Code-style agent definitions.
//!
//! An "agent" is a markdown file with YAML frontmatter that bundles a
//! persona + system prompt + optional model preference. Stored at:
//!   - `<cwd>/.claude/agents/**/*.md` (project-scoped)
//!   - `~/.claude/agents/**/*.md` (user-global)
//!
//! Frontmatter fields we honor:
//!   - `name` (optional; falls back to filename stem)
//!   - `description` (optional; one-liner shown in picker)
//!   - `emoji` (optional; rendered as a leading glyph in the picker)
//!   - `model` (optional; overrides the configured local model for that conversation)
//!
//! The body of the file (everything after the closing `---`) becomes the
//! system prompt prefix the bridge prepends to its existing scaffolding.

use std::path::{Path, PathBuf};

use serde::Deserialize;

/// A discovered agent definition.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct AgentDefinition {
    /// Stable identifier we persist in settings — relative path from the
    /// agents root (e.g. `coralogix/integrations-devops-engineer`), without
    /// the `.md` extension. This is what `LocalAgentSettings.active_agent`
    /// stores.
    pub id: String,
    /// Display name from frontmatter, or the filename stem if absent.
    pub name: String,
    /// One-line description from frontmatter.
    pub description: String,
    /// Optional emoji from frontmatter for picker rendering.
    pub emoji: Option<String>,
    /// Optional model override from frontmatter. Takes precedence over the
    /// user's configured `LocalAgentSettings.model` for any conversation
    /// that starts with this agent active.
    pub model: Option<String>,
    /// On-disk path to the agent file (for reading the body on demand).
    pub path: PathBuf,
}

#[derive(Debug, Default, Deserialize)]
struct Frontmatter {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    emoji: Option<String>,
    #[serde(default)]
    model: Option<String>,
}

/// Walk the agent roots and return every discovered definition. Project-local
/// agents shadow user-global agents of the same id.
pub fn discover_agents(cwd: Option<&Path>) -> Vec<AgentDefinition> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(cwd) = cwd {
        roots.push(cwd.join(".claude/agents"));
    }
    if let Some(home) = dirs_home() {
        roots.push(home.join(".claude/agents"));
    }

    let mut out: Vec<AgentDefinition> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();

    for root in roots {
        if !root.is_dir() {
            continue;
        }
        walk_dir(&root, &root, &mut out, &mut seen);
    }

    out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    out
}

/// Recursively walk `dir`, parsing every `.md` file as an agent. `root` is the
/// agents-directory root that ids are computed relative to.
fn walk_dir(
    root: &Path,
    dir: &Path,
    out: &mut Vec<AgentDefinition>,
    seen: &mut std::collections::HashSet<String>,
) {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk_dir(root, &path, out, seen);
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) != Some("md") {
            continue;
        }
        if let Some(agent) = parse_agent(root, &path) {
            if seen.insert(agent.id.clone()) {
                out.push(agent);
            }
        }
    }
}

fn parse_agent(root: &Path, path: &Path) -> Option<AgentDefinition> {
    let content = std::fs::read_to_string(path).ok()?;
    let fm = parse_frontmatter(&content);

    let rel = path.strip_prefix(root).ok()?;
    // Strip the `.md` extension and use forward slashes regardless of OS so
    // the id is stable across machines.
    let mut id_parts: Vec<String> = rel
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(str::to_string))
        .collect();
    if let Some(last) = id_parts.last_mut() {
        if let Some(stripped) = last.strip_suffix(".md") {
            *last = stripped.to_string();
        }
    }
    let id = id_parts.join("/");

    let filename_stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let name = fm.name.unwrap_or(filename_stem);
    let description = fm
        .description
        .unwrap_or_default()
        .lines()
        .next()
        .unwrap_or("")
        .to_string();
    let emoji = fm.emoji.map(|e| e.trim().to_string()).filter(|e| !e.is_empty());
    let model = fm.model.map(|m| m.trim().to_string()).filter(|m| !m.is_empty());

    Some(AgentDefinition {
        id,
        name,
        description,
        emoji,
        model,
        path: path.to_path_buf(),
    })
}

/// Return the agent body — everything after the closing `---` of the
/// frontmatter block. If the file has no frontmatter, the whole content is
/// returned. Empty string on I/O failure.
pub fn read_agent_body(agent: &AgentDefinition) -> String {
    let content = match std::fs::read_to_string(&agent.path) {
        Ok(c) => c,
        Err(_) => return String::new(),
    };
    strip_frontmatter(&content).trim().to_string()
}

/// Look up an agent by id (case-sensitive — ids are filesystem paths and
/// users picked the casing on disk).
pub fn find_agent(agents: &[AgentDefinition], id: &str) -> Option<AgentDefinition> {
    agents.iter().find(|a| a.id == id).cloned()
}

fn dirs_home() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

fn parse_frontmatter(content: &str) -> Frontmatter {
    let mut lines = content.lines();
    let first = match lines.next() {
        Some(l) => l.trim(),
        None => return Frontmatter::default(),
    };
    if first != "---" {
        return Frontmatter::default();
    }
    let mut yaml = String::new();
    for line in lines.by_ref() {
        if line.trim() == "---" {
            return serde_yaml::from_str(&yaml).unwrap_or_default();
        }
        yaml.push_str(line);
        yaml.push('\n');
    }
    Frontmatter::default()
}

fn strip_frontmatter(content: &str) -> &str {
    let mut chars = content.char_indices();
    // Skip leading whitespace.
    while let Some((_, c)) = chars.clone().next() {
        if c.is_whitespace() {
            chars.next();
        } else {
            break;
        }
    }
    let rest = chars.as_str();
    let trimmed = rest.trim_start();
    if !trimmed.starts_with("---") {
        return content;
    }
    // Find the closing `---` line.
    let after_first = &trimmed[3..];
    // Skip to the end of the line containing the opening fence.
    let body_start_after_open = match after_first.find('\n') {
        Some(idx) => &after_first[idx + 1..],
        None => return content,
    };
    // Find a line that is exactly `---` (optionally with trailing whitespace).
    for (i, line) in body_start_after_open.split_inclusive('\n').enumerate() {
        let line_trim = line.trim_end_matches('\n').trim();
        if line_trim == "---" {
            // Compute byte offset after this line.
            let mut offset = 0usize;
            for (j, ln) in body_start_after_open.split_inclusive('\n').enumerate() {
                if j <= i {
                    offset += ln.len();
                } else {
                    break;
                }
            }
            return &body_start_after_open[offset..];
        }
    }
    content
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_frontmatter_basic() {
        let s = "---\nname: foo\n---\nbody text\nmore";
        assert_eq!(strip_frontmatter(s), "body text\nmore");
    }

    #[test]
    fn strip_frontmatter_no_fences_passes_through() {
        let s = "no frontmatter here";
        assert_eq!(strip_frontmatter(s), s);
    }

    #[test]
    fn strip_frontmatter_unterminated_passes_through() {
        let s = "---\nname: foo\nstill in yaml";
        assert_eq!(strip_frontmatter(s), s);
    }
}
