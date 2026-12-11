use super::impact_commands::{validate_cli_value, workbench_cli_args, workbench_cli_request};
use super::{DesktopDiagnostic, WorkspacePreference};
use serde_json::Value;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tauri::State;

type Preferences<'a> = State<'a, Arc<Mutex<WorkspacePreference>>>;

fn validate_repo_id(repo_id: &str) -> Result<(), DesktopDiagnostic> {
    validate_cli_value(repo_id)?;
    let mut segments = repo_id.split('/');
    let valid_segment = |segment: &str| {
        segment.starts_with(|c: char| c.is_ascii_alphanumeric())
            && !segment.contains("..")
            && segment
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
    };
    if repo_id.len() > 128
        || !segments.next().is_some_and(valid_segment)
        || segments
            .next()
            .is_some_and(|segment| !valid_segment(segment))
        || segments.next().is_some()
    {
        return Err(DesktopDiagnostic::new("DF618"));
    }
    Ok(())
}

fn validate_hex(value: &str, size: usize) -> Result<(), DesktopDiagnostic> {
    if value.len() == size
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        Ok(())
    } else {
        Err(DesktopDiagnostic::new("DF618"))
    }
}

enum HfCommand {
    Tree {
        repo_id: String,
        revision: String,
        kind: Option<String>,
        vram_mb: Option<u32>,
        ram_mb: Option<u32>,
        unified: Option<bool>,
    },
    Downloads,
    Cancel {
        download_id: String,
        cleanup_partial: Option<bool>,
    },
}

impl HfCommand {
    fn args(self, workspace: &Path) -> Result<Vec<String>, DesktopDiagnostic> {
        match self {
            Self::Tree {
                repo_id,
                revision,
                kind,
                vram_mb,
                ram_mb,
                unified,
            } => {
                validate_repo_id(&repo_id)?;
                validate_hex(&revision, 40)?;
                if !matches!(kind.as_deref(), None | Some("model" | "dataset")) {
                    return Err(DesktopDiagnostic::new("DF618"));
                }
                workbench_cli_args(
                    "hf",
                    "tree",
                    workspace,
                    [repo_id],
                    [
                        ("--revision", Some(revision)),
                        ("--kind", kind),
                        ("--vram-mb", vram_mb.map(|value| value.to_string())),
                        ("--ram-mb", ram_mb.map(|value| value.to_string())),
                    ],
                    &[("--unified", unified)],
                )
            }
            Self::Downloads => workbench_cli_args("hf", "downloads", workspace, [], [], &[]),
            Self::Cancel {
                download_id,
                cleanup_partial,
            } => {
                validate_hex(&download_id, 64)?;
                workbench_cli_args(
                    "hf",
                    "cancel",
                    workspace,
                    [download_id],
                    [],
                    &[("--cleanup-partial", cleanup_partial)],
                )
            }
        }
    }
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn hf_model_tree(
    app: tauri::AppHandle,
    preferences: Preferences<'_>,
    repo_id: String,
    revision: String,
    kind: Option<String>,
    vram_mb: Option<u32>,
    ram_mb: Option<u32>,
    unified: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    let command = HfCommand::Tree {
        repo_id,
        revision,
        kind,
        vram_mb,
        ram_mb,
        unified,
    };
    workbench_cli_request(app, preferences, move |workspace| command.args(workspace)).await
}

#[tauri::command]
pub(super) async fn hf_downloads_list(
    app: tauri::AppHandle,
    preferences: Preferences<'_>,
) -> Result<Value, DesktopDiagnostic> {
    workbench_cli_request(app, preferences, move |workspace| {
        HfCommand::Downloads.args(workspace)
    })
    .await
}

#[tauri::command]
pub(super) async fn hf_download_cancel(
    app: tauri::AppHandle,
    preferences: Preferences<'_>,
    download_id: String,
    cleanup_partial: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    let command = HfCommand::Cancel {
        download_id,
        cleanup_partial,
    };
    workbench_cli_request(app, preferences, move |workspace| command.args(workspace)).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(repo: &str, revision: &str, kind: &str) -> HfCommand {
        HfCommand::Tree {
            repo_id: repo.into(),
            revision: revision.into(),
            kind: Some(kind.into()),
            vram_mb: Some(8192),
            ram_mb: None,
            unified: Some(true),
        }
    }

    #[test]
    fn validates_repo_id_revision_kind_and_download_id() {
        let workspace = std::env::temp_dir();
        let sha = "a".repeat(40);
        for (repo, revision, kind) in [
            ("../owner", sha.as_str(), "model"),
            ("a/b/c", sha.as_str(), "model"),
            ("owner/--x", sha.as_str(), "model"),
            ("owner/model", "main", "model"),
            ("owner/model", &"A".repeat(40), "model"),
            ("owner/model", sha.as_str(), "spaces"),
        ] {
            assert_eq!(
                tree(repo, revision, kind)
                    .args(&workspace)
                    .unwrap_err()
                    .code,
                "DF618"
            );
        }
        for download_id in ["../other", "--workspace", &"A".repeat(64), &sha] {
            let command = HfCommand::Cancel {
                download_id: download_id.into(),
                cleanup_partial: None,
            };
            assert_eq!(command.args(&workspace).unwrap_err().code, "DF618");
        }
    }

    #[test]
    fn uses_only_fixed_hf_commands_with_workspace_and_json() {
        let workspace = std::env::temp_dir();
        let path = workspace.to_str().unwrap();
        let sha = "a".repeat(40);
        let id = "b".repeat(64);
        assert_eq!(
            tree("owner/model-GGUF", &sha, "model")
                .args(&workspace)
                .unwrap(),
            [
                "hf",
                "tree",
                "owner/model-GGUF",
                "--workspace",
                path,
                "--json",
                "--revision",
                &sha,
                "--kind",
                "model",
                "--vram-mb",
                "8192",
                "--unified"
            ]
        );
        assert_eq!(
            HfCommand::Downloads.args(&workspace).unwrap(),
            ["hf", "downloads", "--workspace", path, "--json"]
        );
        assert_eq!(
            HfCommand::Cancel {
                download_id: id.clone(),
                cleanup_partial: Some(true)
            }
            .args(&workspace)
            .unwrap(),
            [
                "hf",
                "cancel",
                &id,
                "--workspace",
                path,
                "--json",
                "--cleanup-partial"
            ]
        );
    }
}
