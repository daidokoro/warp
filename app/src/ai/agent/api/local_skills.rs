//! Discovery and rendering for SKILL.md skills used by the local agent.
//!
//! A "skill" is a markdown file at `<root>/.claude/skills/<name>/SKILL.md`
//! (or `.agents/skills/<name>/SKILL.md`) with YAML frontmatter that supplies
//! a short description of when the skill should be used. The first time the
//! local bridge talks to the model in a fresh conversation it advertises the
//! discovered skills in the system prompt; the model can then call
//! `read_skill(name)` to pull a skill's full body for inline use.
//!
//! Sub-agent forking (claude-code's "run a skill in a subagent") is NOT
//! implemented — skills are inline-prompt-only here.

use std::path::{Path, PathBuf};

use serde::Deserialize;

/// A discovered skill, indexed by `name` (the directory name).
#[derive(Debug, Clone)]
pub struct SkillSummary {
    pub name: String,
    /// Short one-line description from the frontmatter `description` field.
    /// Used in the "available skills" listing in the system prompt.
    pub description: String,
    pub path: PathBuf,
}

/// Parsed YAML frontmatter we care about. Extra fields are ignored.
#[derive(Debug, Default, Deserialize)]
struct Frontmatter {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
}

/// Discover skills under the given working directory plus the user's home.
/// Order: cwd-local skills first (project), then user-global skills, with
/// duplicates de-duplicated by `name` (project wins).
pub fn discover_skills(cwd: Option<&Path>) -> Vec<SkillSummary> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(cwd) = cwd {
        roots.push(cwd.join(".agents/skills"));
        roots.push(cwd.join(".claude/skills"));
    }
    if let Some(home) = dirs_home() {
        roots.push(home.join(".claude/skills"));
    }

    let mut out: Vec<SkillSummary> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();

    for root in roots {
        if !root.is_dir() {
            continue;
        }
        let entries = match std::fs::read_dir(&root) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            let dir = entry.path();
            if !dir.is_dir() {
                continue;
            }
            let skill_md = dir.join("SKILL.md");
            if !skill_md.is_file() {
                continue;
            }
            let dir_name = match dir.file_name().and_then(|n| n.to_str()) {
                Some(n) => n.to_string(),
                None => continue,
            };
            if seen.contains(&dir_name) {
                continue; // project-local already won
            }
            let content = match std::fs::read_to_string(&skill_md) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let fm = parse_frontmatter(&content);
            let description = fm
                .description
                .unwrap_or_default()
                .lines()
                .next()
                .unwrap_or("")
                .to_string();
            let name = fm.name.unwrap_or_else(|| dir_name.clone());
            seen.insert(dir_name);
            out.push(SkillSummary {
                name,
                description,
                path: skill_md,
            });
        }
    }

    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Find a discovered skill by name (case-insensitive, since models sometimes
/// pluralize or capitalize differently from directory casing).
pub fn find_skill(skills: &[SkillSummary], name: &str) -> Option<SkillSummary> {
    let needle = name.trim().to_ascii_lowercase();
    skills
        .iter()
        .find(|s| s.name.to_ascii_lowercase() == needle)
        .cloned()
}

/// Read the full SKILL.md content (frontmatter included) for a discovered
/// skill. Returns None on I/O failure.
pub fn read_skill_body(skill: &SkillSummary) -> Option<String> {
    std::fs::read_to_string(&skill.path).ok()
}

/// Render the available skills as lines suitable for inclusion in the
/// system prompt. Empty string when no skills are discovered.
pub fn render_available_skills(skills: &[SkillSummary]) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "\n## Available skills\n\
         The skills below are predefined recipes — each loads detailed \
         step-by-step instructions for a specific task.\n\
         \n\
         **When to call `read_skill`:**\n\
         - The user explicitly mentions a skill name (e.g. \"use the X skill\", \
         \"run /X\", \"apply X\"). In that case, call `read_skill(name=\"X\")` \
         FIRST as your very first tool call, before doing anything else.\n\
         - The user's request closely matches a skill's description.\n\
         \n\
         After loading a skill, FOLLOW its instructions to actually do the \
         work. Loading is just step 1; you must then proceed with the steps \
         the skill describes (which usually means calling `run_shell`, \
         `read_files`, etc.).\n\
         \n\
         Skill list:\n",
    );
    for s in skills {
        if s.description.is_empty() {
            out.push_str(&format!("- `{}`\n", s.name));
        } else {
            out.push_str(&format!("- `{}` — {}\n", s.name, s.description));
        }
    }
    out
}

/// Best-effort home-dir lookup without dragging in the `dirs` crate.
fn dirs_home() -> Option<PathBuf> {
    if let Some(h) = std::env::var_os("HOME") {
        return Some(PathBuf::from(h));
    }
    None
}

/// Parse YAML frontmatter delimited by `---` lines at the top of the file.
/// Tolerant of missing / malformed frontmatter; returns defaults in that case.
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
