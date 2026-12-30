//! One-click MCP client auto-registration with backup, atomic writes, and redacted status paths.

use serde::Serialize;
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};

const DEFAULT_SERVER_KEY: &str = "dataforge";
const RESEARCH_SERVER_KEY_JSON: &str = "dataforge-paper2exec";
const RESEARCH_SERVER_KEY_TOML: &str = "dataforge_paper2exec";

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct McpClientStatus {
    pub id: String,
    pub label: String,
    pub detected: bool,
    pub configured: bool,
    pub paper2exec_configured: bool,
    pub auto_launch: bool,
    pub config_display_path: String,
    pub format: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct McpSetupStatus {
    pub executable_available: bool,
    pub clients: Vec<McpClientStatus>,
    pub manual_snippet_default: String,
    pub manual_snippet_paper2exec: String,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct McpInstallItemResult {
    pub id: String,
    pub label: String,
    pub status: String,
    pub backup_created: bool,
    pub message: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct McpInstallReport {
    pub results: Vec<McpInstallItemResult>,
    pub status: McpSetupStatus,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConfigFormat {
    JsonMcpServers,
    JsonVsCodeServers,
    CodexToml,
}

impl ConfigFormat {
    fn as_str(self) -> &'static str {
        match self {
            Self::JsonMcpServers | Self::JsonVsCodeServers => "json",
            Self::CodexToml => "toml",
        }
    }

    fn json_root_key(self) -> Option<&'static str> {
        match self {
            Self::JsonMcpServers => Some("mcpServers"),
            Self::JsonVsCodeServers => Some("servers"),
            Self::CodexToml => None,
        }
    }
}

struct ClientTarget {
    id: &'static str,
    label: &'static str,
    format: ConfigFormat,
    path: PathBuf,
    display_path: String,
    detected: bool,
}

fn default_home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("USERPROFILE")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty())
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("HOME")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty())
    }
}

fn app_support_dir(home: &Path, use_env_override: bool) -> (PathBuf, &'static str) {
    #[cfg(target_os = "macos")]
    {
        let _ = use_env_override;
        (
            home.join("Library").join("Application Support"),
            "~/Library/Application Support",
        )
    }
    #[cfg(windows)]
    {
        if use_env_override {
            if let Some(appdata) = std::env::var_os("APPDATA").filter(|v| !v.is_empty()) {
                return (PathBuf::from(appdata), "%APPDATA%");
            }
        }
        (home.join("AppData").join("Roaming"), "%APPDATA%")
    }
    #[cfg(all(not(target_os = "macos"), not(windows)))]
    {
        if use_env_override {
            if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
                return (PathBuf::from(xdg), "$XDG_CONFIG_HOME");
            }
        }
        (home.join(".config"), "~/.config")
    }
}

fn client_targets(home: &Path, use_env_override: bool) -> Vec<ClientTarget> {
    let (support_dir, support_display) = app_support_dir(home, use_env_override);

    let agy_config_dir = home.join(".gemini").join("config");
    let agy_legacy_dir = home.join(".gemini").join("antigravity");
    let (agy_path, agy_display, agy_detected) =
        if agy_config_dir.is_dir() || agy_config_dir.join("mcp_config.json").is_file() {
            (
                agy_config_dir.join("mcp_config.json"),
                "~/.gemini/config/mcp_config.json".to_owned(),
                true,
            )
        } else if agy_legacy_dir.is_dir() || agy_legacy_dir.join("mcp_config.json").is_file() {
            (
                agy_legacy_dir.join("mcp_config.json"),
                "~/.gemini/antigravity/mcp_config.json".to_owned(),
                true,
            )
        } else {
            (
                agy_config_dir.join("mcp_config.json"),
                "~/.gemini/config/mcp_config.json".to_owned(),
                false,
            )
        };

    let claude_code_path = home.join(".claude.json");
    let claude_code_detected = claude_code_path.is_file() || home.join(".claude").is_dir();

    let claude_desktop_dir = support_dir.join("Claude");
    let claude_desktop_path = claude_desktop_dir.join("claude_desktop_config.json");
    let claude_desktop_detected = claude_desktop_path.is_file() || claude_desktop_dir.is_dir();

    let cursor_dir = home.join(".cursor");
    let cursor_path = cursor_dir.join("mcp.json");
    let cursor_detected = cursor_path.is_file() || cursor_dir.is_dir();

    let codex_dir = home.join(".codex");
    let codex_path = codex_dir.join("config.toml");
    let codex_detected = codex_path.is_file() || codex_dir.is_dir();

    let vscode_dir = support_dir.join("Code").join("User");
    let vscode_path = vscode_dir.join("mcp.json");
    let vscode_detected = vscode_path.is_file() || vscode_dir.is_dir();

    vec![
        ClientTarget {
            id: "antigravity",
            label: "Antigravity",
            format: ConfigFormat::JsonMcpServers,
            path: agy_path,
            display_path: agy_display,
            detected: agy_detected,
        },
        ClientTarget {
            id: "claude_code",
            label: "Claude Code",
            format: ConfigFormat::JsonMcpServers,
            path: claude_code_path,
            display_path: "~/.claude.json".to_owned(),
            detected: claude_code_detected,
        },
        ClientTarget {
            id: "claude_desktop",
            label: "Claude Desktop",
            format: ConfigFormat::JsonMcpServers,
            path: claude_desktop_path,
            display_path: format!("{support_display}/Claude/claude_desktop_config.json"),
            detected: claude_desktop_detected,
        },
        ClientTarget {
            id: "cursor",
            label: "Cursor",
            format: ConfigFormat::JsonMcpServers,
            path: cursor_path,
            display_path: "~/.cursor/mcp.json".to_owned(),
            detected: cursor_detected,
        },
        ClientTarget {
            id: "codex",
            label: "Codex CLI",
            format: ConfigFormat::CodexToml,
            path: codex_path,
            display_path: "~/.codex/config.toml".to_owned(),
            detected: codex_detected,
        },
        ClientTarget {
            id: "vscode",
            label: "VS Code",
            format: ConfigFormat::JsonVsCodeServers,
            path: vscode_path,
            display_path: format!("{support_display}/Code/User/mcp.json"),
            detected: vscode_detected,
        },
    ]
}

fn normalize_install_target(raw: &str) -> Result<String, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "all" => Ok("all".to_owned()),
        "antigravity" | "agy" => Ok("antigravity".to_owned()),
        "claude_code" | "claude-code" | "claude" => Ok("claude_code".to_owned()),
        "claude_desktop" | "claude-desktop" => Ok("claude_desktop".to_owned()),
        "cursor" => Ok("cursor".to_owned()),
        "codex" => Ok("codex".to_owned()),
        "vscode" | "vs-code" | "vs_code" => Ok("vscode".to_owned()),
        other => Err(format!(
            "unsupported MCP install target '{other}' (expected all|antigravity|claude_code|claude_desktop|cursor|codex|vscode)"
        )),
    }
}

fn args_has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn args_has_paper2exec_profile(args: &[String]) -> bool {
    args.windows(2)
        .any(|pair| pair[0] == "--profile" && pair[1] == crate::mcp_research::RESEARCH_PROFILE)
        || args
            .iter()
            .any(|a| a == "--profile=paper2exec")
}

fn json_entry_args(entry: Option<&Value>) -> Option<Vec<String>> {
    let arr = entry?.as_object()?.get("args")?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_str()?.to_owned());
    }
    Some(out)
}

fn build_json_entry(format: ConfigFormat, command: &str, args: &[String]) -> Value {
    match format {
        ConfigFormat::JsonVsCodeServers => json!({
            "type": "stdio",
            "command": command,
            "args": args,
        }),
        _ => json!({
            "command": command,
            "args": args,
        }),
    }
}

fn inspect_toml_section(content: &str, table_name: &str) -> Option<(Option<String>, Vec<String>)> {
    let header = format!("[{table_name}]");
    let mut in_section = false;
    let mut command: Option<String> = None;
    let mut args: Option<Vec<String>> = None;

    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if in_section {
                break;
            }
            if trimmed == header {
                in_section = true;
            }
            continue;
        }
        if !in_section || trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((key, value)) = trimmed.split_once('=') {
            let key = key.trim();
            let value = value.trim();
            if key == "command" {
                if let Ok(parsed) = serde_json::from_str::<String>(value) {
                    command = Some(parsed);
                }
            } else if key == "args" {
                if let Ok(parsed) = serde_json::from_str::<Vec<String>>(value) {
                    args = Some(parsed);
                }
            }
        }
    }

    if !in_section {
        return None;
    }
    Some((command, args.unwrap_or_default()))
}

fn upsert_toml_section(content: &str, table_name: &str, command: &str, args: &[String]) -> Result<String, String> {
    let header = format!("[{table_name}]");
    let quoted_cmd = serde_json::to_string(command).map_err(|e| e.to_string())?;
    let quoted_args = serde_json::to_string(args).map_err(|e| e.to_string())?;
    let new_block = vec![
        header.clone(),
        format!("command = {quoted_cmd}"),
        format!("args = {quoted_args}"),
    ];

    let had_trailing_newline = content.ends_with('\n');
    let lines: Vec<&str> = if content.is_empty() {
        Vec::new()
    } else {
        content.lines().collect()
    };

    let mut start_idx: Option<usize> = None;
    let mut end_idx: usize = lines.len();
    for (idx, raw_line) in lines.iter().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if start_idx.is_some() {
                end_idx = idx;
                break;
            }
            if trimmed == header {
                start_idx = Some(idx);
            }
        }
    }

    let mut out_lines: Vec<String> = Vec::with_capacity(lines.len() + 4);
    if let Some(start) = start_idx {
        out_lines.extend(lines[..start].iter().map(|s| (*s).to_owned()));
        out_lines.extend(new_block);
        if end_idx < lines.len() {
            if out_lines.last().is_some_and(|l| !l.trim().is_empty()) {
                out_lines.push(String::new());
            }
            out_lines.extend(lines[end_idx..].iter().map(|s| (*s).to_owned()));
        }
    } else {
        out_lines.extend(lines.iter().map(|s| (*s).to_owned()));
        if !out_lines.is_empty() && out_lines.last().is_some_and(|l| !l.trim().is_empty()) {
            out_lines.push(String::new());
        }
        out_lines.extend(new_block);
    }

    let mut joined = out_lines.join("\n");
    if had_trailing_newline || !joined.is_empty() {
        joined.push('\n');
    }
    Ok(joined)
}

fn inspect_client(target: &ClientTarget) -> McpClientStatus {
    let mut configured = false;
    let mut paper2exec_configured = false;
    let mut auto_launch = false;

    if target.path.is_file() {
        if let Ok(raw) = fs::read_to_string(&target.path) {
            match target.format {
                ConfigFormat::JsonMcpServers | ConfigFormat::JsonVsCodeServers => {
                    if let (Some(root_key), Ok(parsed)) = (
                        target.format.json_root_key(),
                        serde_json::from_str::<Value>(&raw),
                    ) {
                        if let Some(servers) = parsed.get(root_key).and_then(Value::as_object) {
                            let def_args = json_entry_args(servers.get(DEFAULT_SERVER_KEY));
                            let res_args = json_entry_args(servers.get(RESEARCH_SERVER_KEY_JSON));
                            if let Some(ref da) = def_args {
                                configured = true;
                                auto_launch = args_has_flag(da, "--launch");
                            }
                            if let Some(ref ra) = res_args {
                                paper2exec_configured = args_has_paper2exec_profile(ra);
                                auto_launch = auto_launch && args_has_flag(ra, "--launch");
                            }
                        }
                    }
                }
                ConfigFormat::CodexToml => {
                    let def_sec = inspect_toml_section(&raw, &format!("mcp_servers.{DEFAULT_SERVER_KEY}"));
                    let res_sec = inspect_toml_section(&raw, &format!("mcp_servers.{RESEARCH_SERVER_KEY_TOML}"));
                    if let Some((_, ref da)) = def_sec {
                        configured = true;
                        auto_launch = args_has_flag(da, "--launch");
                    }
                    if let Some((_, ref ra)) = res_sec {
                        paper2exec_configured = args_has_paper2exec_profile(ra);
                        auto_launch = auto_launch && args_has_flag(ra, "--launch");
                    }
                }
            }
        }
    }

    McpClientStatus {
        id: target.id.to_owned(),
        label: target.label.to_owned(),
        detected: target.detected,
        configured,
        paper2exec_configured,
        auto_launch,
        config_display_path: target.display_path.clone(),
        format: target.format.as_str().to_owned(),
    }
}

fn write_atomic_with_backup(path: &Path, content: &str) -> Result<bool, String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create config directory: {e}"))?;
    }

    let mut backup_created = false;
    if path.is_file() {
        let mut backup_name = path
            .file_name()
            .map(|n| n.to_os_string())
            .unwrap_or_default();
        backup_name.push(".dataforge.bak");
        let backup_path = path.with_file_name(backup_name);
        fs::copy(path, &backup_path).map_err(|e| format!("failed to create backup: {e}"))?;
        backup_created = true;
    }

    let mut tmp_name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    tmp_name.push(format!(".dataforge.tmp.{}", std::process::id()));
    let tmp_path = path.with_file_name(tmp_name);
    fs::write(&tmp_path, content).map_err(|e| format!("failed to write temp config: {e}"))?;
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("failed to replace config atomically: {err}"));
    }
    Ok(backup_created)
}

fn install_single_client(
    target: &ClientTarget,
    command: &str,
    default_args: &[String],
    paper2exec_args: &[String],
) -> McpInstallItemResult {
    let existing = if target.path.is_file() {
        match fs::read_to_string(&target.path) {
            Ok(raw) => Some(raw),
            Err(err) => {
                return McpInstallItemResult {
                    id: target.id.to_owned(),
                    label: target.label.to_owned(),
                    status: "error".to_owned(),
                    backup_created: false,
                    message: format!("Could not read config: {err}"),
                };
            }
        }
    } else {
        None
    };

    let updated = match target.format {
        ConfigFormat::JsonMcpServers | ConfigFormat::JsonVsCodeServers => {
            let root_key = target.format.json_root_key().unwrap_or("mcpServers");
            let mut root: Value = match existing.as_deref() {
                None => json!({}),
                Some(raw) if raw.trim().is_empty() => json!({}),
                Some(raw) => match serde_json::from_str::<Value>(raw) {
                    Ok(v) => v,
                    Err(err) => {
                        return McpInstallItemResult {
                            id: target.id.to_owned(),
                            label: target.label.to_owned(),
                            status: "error".to_owned(),
                            backup_created: false,
                            message: format!("Malformed JSON; refusing to overwrite: {err}"),
                        };
                    }
                },
            };

            let Some(root_obj) = root.as_object_mut() else {
                return McpInstallItemResult {
                    id: target.id.to_owned(),
                    label: target.label.to_owned(),
                    status: "error".to_owned(),
                    backup_created: false,
                    message: "Config root is not a JSON object; refusing to overwrite.".to_owned(),
                };
            };

            let servers_val = root_obj
                .entry(root_key.to_owned())
                .or_insert_with(|| Value::Object(Map::new()));
            let Some(servers_obj) = servers_val.as_object_mut() else {
                return McpInstallItemResult {
                    id: target.id.to_owned(),
                    label: target.label.to_owned(),
                    status: "error".to_owned(),
                    backup_created: false,
                    message: format!("'{root_key}' is not a JSON object; refusing to overwrite."),
                };
            };

            let desired_default = build_json_entry(target.format, command, default_args);
            let desired_research = build_json_entry(target.format, command, paper2exec_args);
            if servers_obj.get(DEFAULT_SERVER_KEY) == Some(&desired_default)
                && servers_obj.get(RESEARCH_SERVER_KEY_JSON) == Some(&desired_research)
            {
                return McpInstallItemResult {
                    id: target.id.to_owned(),
                    label: target.label.to_owned(),
                    status: "already_configured".to_owned(),
                    backup_created: false,
                    message: format!("Already configured ({})", target.display_path),
                };
            }

            servers_obj.insert(DEFAULT_SERVER_KEY.to_owned(), desired_default);
            servers_obj.insert(RESEARCH_SERVER_KEY_JSON.to_owned(), desired_research);

            match serde_json::to_string_pretty(&root) {
                Ok(mut s) => {
                    s.push('\n');
                    s
                }
                Err(err) => {
                    return McpInstallItemResult {
                        id: target.id.to_owned(),
                        label: target.label.to_owned(),
                        status: "error".to_owned(),
                        backup_created: false,
                        message: format!("Failed to serialize JSON: {err}"),
                    };
                }
            }
        }
        ConfigFormat::CodexToml => {
            let base = existing.as_deref().unwrap_or("");
            let step1 = match upsert_toml_section(
                base,
                &format!("mcp_servers.{DEFAULT_SERVER_KEY}"),
                command,
                default_args,
            ) {
                Ok(s) => s,
                Err(err) => {
                    return McpInstallItemResult {
                        id: target.id.to_owned(),
                        label: target.label.to_owned(),
                        status: "error".to_owned(),
                        backup_created: false,
                        message: format!("TOML update failed: {err}"),
                    };
                }
            };
            let step2 = match upsert_toml_section(
                &step1,
                &format!("mcp_servers.{RESEARCH_SERVER_KEY_TOML}"),
                command,
                paper2exec_args,
            ) {
                Ok(s) => s,
                Err(err) => {
                    return McpInstallItemResult {
                        id: target.id.to_owned(),
                        label: target.label.to_owned(),
                        status: "error".to_owned(),
                        backup_created: false,
                        message: format!("TOML update failed: {err}"),
                    };
                }
            };
            if existing.as_deref() == Some(step2.as_str()) {
                return McpInstallItemResult {
                    id: target.id.to_owned(),
                    label: target.label.to_owned(),
                    status: "already_configured".to_owned(),
                    backup_created: false,
                    message: format!("Already configured ({})", target.display_path),
                };
            }
            step2
        }
    };

    match write_atomic_with_backup(&target.path, &updated) {
        Ok(backup_created) => McpInstallItemResult {
            id: target.id.to_owned(),
            label: target.label.to_owned(),
            status: "installed".to_owned(),
            backup_created,
            message: if backup_created {
                format!("Installed with backup ({})", target.display_path)
            } else {
                format!("Installed ({})", target.display_path)
            },
        },
        Err(err) => McpInstallItemResult {
            id: target.id.to_owned(),
            label: target.label.to_owned(),
            status: "error".to_owned(),
            backup_created: false,
            message: err,
        },
    }
}

fn manual_snippets(command: &str, default_args: &[String], paper2exec_args: &[String]) -> (String, String) {
    let default_json = json!({
        "mcpServers": {
            DEFAULT_SERVER_KEY: {
                "command": command,
                "args": default_args,
            }
        }
    });
    let research_json = json!({
        "mcpServers": {
            RESEARCH_SERVER_KEY_JSON: {
                "command": command,
                "args": paper2exec_args,
            }
        }
    });
    (
        serde_json::to_string_pretty(&default_json).unwrap_or_default(),
        serde_json::to_string_pretty(&research_json).unwrap_or_default(),
    )
}

pub(crate) fn compute_mcp_setup_status(home_override: Option<&Path>) -> Result<McpSetupStatus, String> {
    let owned_home;
    let (home, use_env_override) = match home_override {
        Some(p) => (p, false),
        None => {
            owned_home = default_home_dir().ok_or_else(|| "HOME directory unavailable".to_owned())?;
            (owned_home.as_path(), true)
        }
    };
    let (command, default_args, paper2exec_args) = crate::mcp::mcp_launch_entries();
    let executable_available = Path::new(&command).is_file() || command == "dforge";
    let (manual_snippet_default, manual_snippet_paper2exec) =
        manual_snippets(&command, &default_args, &paper2exec_args);
    let clients = client_targets(home, use_env_override)
        .iter()
        .map(inspect_client)
        .collect();
    Ok(McpSetupStatus {
        executable_available,
        clients,
        manual_snippet_default,
        manual_snippet_paper2exec,
    })
}

pub(crate) fn install_mcp_clients(
    client: Option<&str>,
    home_override: Option<&Path>,
) -> Result<McpInstallReport, String> {
    let target_filter = normalize_install_target(client.unwrap_or("all"))?;
    let owned_home;
    let (home, use_env_override) = match home_override {
        Some(p) => (p, false),
        None => {
            owned_home = default_home_dir().ok_or_else(|| "HOME directory unavailable".to_owned())?;
            (owned_home.as_path(), true)
        }
    };
    let (command, default_args, paper2exec_args) = crate::mcp::mcp_launch_entries();
    let targets = client_targets(home, use_env_override);
    let mut results = Vec::new();
    for target in &targets {
        if target_filter == "all" {
            if !target.detected {
                results.push(McpInstallItemResult {
                    id: target.id.to_owned(),
                    label: target.label.to_owned(),
                    status: "skipped".to_owned(),
                    backup_created: false,
                    message: format!("Not detected ({})", target.display_path),
                });
                continue;
            }
            results.push(install_single_client(
                target,
                &command,
                &default_args,
                &paper2exec_args,
            ));
        } else if target.id == target_filter {
            results.push(install_single_client(
                target,
                &command,
                &default_args,
                &paper2exec_args,
            ));
        }
    }
    let status = compute_mcp_setup_status(home_override)?;
    Ok(McpInstallReport { results, status })
}

#[tauri::command]
pub fn mcp_setup_status() -> Result<McpSetupStatus, String> {
    compute_mcp_setup_status(None)
}

#[tauri::command]
pub fn mcp_setup_install(client: Option<String>) -> Result<McpInstallReport, String> {
    install_mcp_clients(client.as_deref(), None)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempHome(PathBuf);
    impl TempHome {
        fn new(label: &str) -> Self {
            let p = std::env::temp_dir().join(format!("df-mcp-setup-{label}-{}", uuid::Uuid::new_v4()));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempHome {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn installs_all_six_formats_preserves_existing_creates_backup_and_is_idempotent() {
        let tmp = TempHome::new("six-formats");
        let h = &tmp.0;

        // Seed existing configs for all 6 clients (using Antigravity config path + macOS/Linux/Windows layouts)
        let agy = h.join(".gemini").join("config").join("mcp_config.json");
        fs::create_dir_all(agy.parent().unwrap()).unwrap();
        fs::write(&agy, r#"{"mcpServers":{"other":{"command":"echo","args":["hi"]}}}"#).unwrap();

        let cc = h.join(".claude.json");
        fs::write(&cc, r#"{"theme":"dark","mcpServers":{"keep":{"command":"keep-bin"}}}"#).unwrap();

        let (support_dir, _) = app_support_dir(h, false);
        let cd = support_dir.join("Claude").join("claude_desktop_config.json");
        fs::create_dir_all(cd.parent().unwrap()).unwrap();
        fs::write(&cd, "{}").unwrap();

        let cursor = h.join(".cursor").join("mcp.json");
        fs::create_dir_all(cursor.parent().unwrap()).unwrap();
        fs::write(&cursor, r#"{"mcpServers":{}}"#).unwrap();

        let codex = h.join(".codex").join("config.toml");
        fs::create_dir_all(codex.parent().unwrap()).unwrap();
        fs::write(
            &codex,
            "model = \"o3\"\n\n[mcp_servers.other]\ncommand = \"other-bin\"\nargs = [\"--flag\"]\n\n[mcp_servers.dataforge]\ncommand = \"old-df\"\nargs = [\"mcp\"]\n\n[features]\nfast = true\n",
        )
        .unwrap();

        let vscode = support_dir.join("Code").join("User").join("mcp.json");
        fs::create_dir_all(vscode.parent().unwrap()).unwrap();
        fs::write(&vscode, r#"{"servers":{"existing":{"type":"stdio","command":"x"}}}"#).unwrap();

        let first = install_mcp_clients(Some("all"), Some(h)).unwrap();
        assert_eq!(first.results.len(), 6);
        for item in &first.results {
            assert_eq!(item.status, "installed", "client {} failed: {:?}", item.id, item);
            assert!(item.backup_created, "backup missing for {}", item.id);
        }

        // Verify display paths never contain temp directory raw path
        for c in &first.status.clients {
            assert!(c.detected && c.configured && c.paper2exec_configured && c.auto_launch, "status mismatch: {c:?}");
            assert!(!c.config_display_path.contains(&h.display().to_string()), "raw path leaked: {}", c.config_display_path);
        }

        // Verify existing entries preserved
        let cc_json: Value = serde_json::from_str(&fs::read_to_string(&cc).unwrap()).unwrap();
        assert_eq!(cc_json["theme"], "dark");
        assert_eq!(cc_json["mcpServers"]["keep"]["command"], "keep-bin");
        assert!(cc_json["mcpServers"]["dataforge"]["args"].as_array().unwrap().iter().any(|v| v == "--launch"));
        assert!(cc_json["mcpServers"]["dataforge-paper2exec"]["args"].as_array().unwrap().iter().any(|v| v == "paper2exec"));
        assert!(cc.with_file_name(".claude.json.dataforge.bak").is_file());

        // Verify VS Code uses "servers" + "type": "stdio"
        let vs_json: Value = serde_json::from_str(&fs::read_to_string(&vscode).unwrap()).unwrap();
        assert_eq!(vs_json["servers"]["existing"]["command"], "x");
        assert_eq!(vs_json["servers"]["dataforge"]["type"], "stdio");
        assert_eq!(vs_json["servers"]["dataforge-paper2exec"]["type"], "stdio");

        // Verify Codex TOML kept other tables and replaced old [mcp_servers.dataforge]
        let codex_text = fs::read_to_string(&codex).unwrap();
        assert!(codex_text.contains("model = \"o3\""));
        assert!(codex_text.contains("[mcp_servers.other]"));
        assert!(codex_text.contains("[features]\nfast = true"));
        assert!(!codex_text.contains("old-df"));
        assert!(codex_text.contains("[mcp_servers.dataforge]"));
        assert!(codex_text.contains("[mcp_servers.dataforge_paper2exec]"));

        // Verify idempotency on second run
        let second = install_mcp_clients(Some("all"), Some(h)).unwrap();
        for item in &second.results {
            assert_eq!(item.status, "already_configured", "client {} not idempotent: {:?}", item.id, item);
            assert!(!item.backup_created);
        }
    }

    #[test]
    fn malformed_json_fails_closed_without_overwriting() {
        let tmp = TempHome::new("bad-json");
        let cc = tmp.0.join(".claude.json");
        let broken = "{not valid json";
        fs::write(&cc, broken).unwrap();

        let report = install_mcp_clients(Some("claude_code"), Some(&tmp.0)).unwrap();
        assert_eq!(report.results.len(), 1);
        assert_eq!(report.results[0].status, "error");
        assert!(!report.results[0].backup_created);
        assert_eq!(fs::read_to_string(&cc).unwrap(), broken);
    }

    #[test]
    fn single_client_creates_missing_parent_dir_and_skips_undetected_on_all() {
        let tmp = TempHome::new("missing-dirs");
        let report_all = install_mcp_clients(Some("all"), Some(&tmp.0)).unwrap();
        assert!(report_all.results.iter().all(|r| r.status == "skipped"));

        let report_one = install_mcp_clients(Some("cursor"), Some(&tmp.0)).unwrap();
        assert_eq!(report_one.results.len(), 1);
        assert_eq!(report_one.results[0].status, "installed");
        assert!(!report_one.results[0].backup_created);
        assert!(tmp.0.join(".cursor").join("mcp.json").is_file());
    }

    #[test]
    fn antigravity_falls_back_to_legacy_dir_when_config_dir_absent() {
        let tmp = TempHome::new("agy-legacy");
        fs::create_dir_all(tmp.0.join(".gemini").join("antigravity")).unwrap();
        let status = compute_mcp_setup_status(Some(&tmp.0)).unwrap();
        let agy = status.clients.iter().find(|c| c.id == "antigravity").unwrap();
        assert!(agy.detected);
        assert_eq!(agy.config_display_path, "~/.gemini/antigravity/mcp_config.json");
    }
}
