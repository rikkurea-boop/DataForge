use serde_json::Value;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use crate::cli_fast::CliCommandRunResult;
use crate::{SIDE_CAR_DIR, SIDE_CAR_EXECUTABLE};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SidecarCliTarget {
    Binary(PathBuf),
    Python {
        executable: PathBuf,
        pythonpath: Option<PathBuf>,
        module: &'static str,
    },
}

fn venv_python_path(repo_root: &Path) -> PathBuf {
    if cfg!(windows) {
        repo_root.join(".venv").join("Scripts").join("python.exe")
    } else {
        repo_root.join(".venv").join("bin").join("python")
    }
}

fn detect_python_sidecar_module(src_dir: Option<&Path>) -> &'static str {
    if let Some(src) = src_dir {
        if src.join("dataforge_workbench").join("desktop_sidecar.py").is_file() {
            return "dataforge_workbench.desktop_sidecar";
        }
    }
    "dataforge_workbench.desktop"
}

fn manifest_sidecar_binary(manifest_dir: &Path) -> Option<PathBuf> {
    let candidate = manifest_dir
        .join("sidecar")
        .join("dist")
        .join(SIDE_CAR_DIR)
        .join(SIDE_CAR_EXECUTABLE);
    candidate.is_file().then_some(candidate)
}

pub(crate) fn resolve_sidecar_target() -> Option<SidecarCliTarget> {
    if let Some(override_bin) = env::var_os("DATAFORGE_SIDECAR_BIN") {
        let p = PathBuf::from(override_bin);
        if p.is_file() {
            return Some(SidecarCliTarget::Binary(p));
        }
    }

    let current_exe = env::current_exe()
        .ok()
        .and_then(|p| fs::canonicalize(&p).ok());

    if let Some(ref exe) = current_exe {
        if let Some(exe_dir) = exe.parent() {
            let mut candidates: Vec<PathBuf> = vec![
                exe_dir.join(SIDE_CAR_EXECUTABLE),
                exe_dir
                    .join(SIDE_CAR_DIR)
                    .join("dist")
                    .join(SIDE_CAR_DIR)
                    .join(SIDE_CAR_EXECUTABLE),
                exe_dir
                    .join("sidecar")
                    .join("dist")
                    .join(SIDE_CAR_DIR)
                    .join(SIDE_CAR_EXECUTABLE),
            ];
            if let Some(contents_dir) = exe_dir.parent() {
                candidates.push(contents_dir.join("MacOS").join(SIDE_CAR_EXECUTABLE));
                candidates.push(
                    contents_dir
                        .join("Resources")
                        .join(SIDE_CAR_DIR)
                        .join("dist")
                        .join(SIDE_CAR_DIR)
                        .join(SIDE_CAR_EXECUTABLE),
                );
            }
            for ancestor in exe_dir.ancestors().take(6) {
                candidates.push(
                    ancestor
                        .join("sidecar")
                        .join("dist")
                        .join(SIDE_CAR_DIR)
                        .join(SIDE_CAR_EXECUTABLE),
                );
                candidates.push(
                    ancestor
                        .join("apps")
                        .join("desktop")
                        .join("src-tauri")
                        .join("sidecar")
                        .join("dist")
                        .join(SIDE_CAR_DIR)
                        .join(SIDE_CAR_EXECUTABLE),
                );
            }
            for candidate in candidates {
                if candidate.is_file() && Some(&candidate) != current_exe.as_ref() {
                    return Some(SidecarCliTarget::Binary(candidate));
                }
            }
        }
    }

    #[cfg(debug_assertions)]
    {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        if let Some(repo_root) = manifest_dir.join("../../..").canonicalize().ok() {
            let python = venv_python_path(&repo_root);
            let src_dir = repo_root.join("src");
            if python.is_file() && src_dir.is_dir() {
                let module = detect_python_sidecar_module(Some(&src_dir));
                return Some(SidecarCliTarget::Python {
                    executable: python,
                    pythonpath: Some(src_dir),
                    module,
                });
            }
        }
        if let Some(bin) = manifest_sidecar_binary(manifest_dir) {
            return Some(SidecarCliTarget::Binary(bin));
        }
    }

    if let Some(ref exe) = current_exe {
        if let Some(exe_dir) = exe.parent() {
            for ancestor in exe_dir.ancestors().take(6) {
                let python = venv_python_path(ancestor);
                let src_dir = ancestor.join("src");
                if python.is_file() && src_dir.join("dataforge_workbench").is_dir() {
                    let module = detect_python_sidecar_module(Some(&src_dir));
                    return Some(SidecarCliTarget::Python {
                        executable: python,
                        pythonpath: Some(src_dir),
                        module,
                    });
                }
            }
        }
    }

    let path_var = env::var_os("PATH").unwrap_or_default();
    let path_dirs: Vec<PathBuf> = env::split_paths(&path_var)
        .filter(|dir| dir.is_absolute())
        .collect();

    for dir in &path_dirs {
        let candidate = dir.join(SIDE_CAR_EXECUTABLE);
        if candidate
            .canonicalize()
            .is_ok_and(|resolved| resolved.is_file() && Some(&resolved) != current_exe.as_ref())
        {
            return Some(SidecarCliTarget::Binary(candidate));
        }
    }

    let python_names: &[&str] = if cfg!(windows) {
        &["python3.exe", "python.exe"]
    } else {
        &["python3", "python"]
    };
    for name in python_names {
        if let Some(python) = path_dirs
            .iter()
            .map(|dir| dir.join(name))
            .find(|path| path.is_file())
        {
            return Some(SidecarCliTarget::Python {
                executable: python,
                pythonpath: None,
                module: "dataforge_workbench.desktop",
            });
        }
    }

    None
}

pub(crate) fn build_sidecar_cli_command(target: &SidecarCliTarget, args: &[String]) -> Command {
    let mut command = match target {
        SidecarCliTarget::Binary(bin) => {
            let mut cmd = Command::new(bin);
            cmd.arg("--cli");
            cmd
        }
        SidecarCliTarget::Python {
            executable,
            pythonpath,
            module,
        } => {
            let mut cmd = Command::new(executable);
            cmd.args(["-m", module, "--cli"]);
            if let Some(src_dir) = pythonpath {
                cmd.env("PYTHONPATH", src_dir);
            }
            cmd.env("PYTHONSAFEPATH", "1")
                .env("PYTHONUTF8", "1")
                .env("PYTHONNOUSERSITE", "1");
            cmd
        }
    };
    command.args(args);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}

pub(crate) fn execute_sidecar_cli(args: &[String]) -> i32 {
    let Some(target) = resolve_sidecar_target() else {
        eprintln!(
            "DF620: dataforge-sidecar executable not found (set DATAFORGE_SIDECAR_BIN or run from installed DataForge.app)"
        );
        return 1;
    };
    let mut command = build_sidecar_cli_command(&target, args);
    command
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    match command.status() {
        Ok(status) => status.code().unwrap_or(1),
        Err(err) => {
            eprintln!("DF621: failed launching dataforge-sidecar CLI: {err}");
            1
        }
    }
}

pub(crate) fn execute_sidecar_cli_captured(
    args: &[String],
    start: Instant,
    raw_cmd: &str,
) -> CliCommandRunResult {
    let method = args.first().cloned().unwrap_or_else(|| "sidecar-cli".to_owned());
    let Some(target) = resolve_sidecar_target() else {
        return CliCommandRunResult {
            ok: false,
            command: raw_cmd.to_owned(),
            exit_code: 1,
            mode: "single".to_owned(),
            method,
            duration_ms: start.elapsed().as_millis() as u64,
            output: "DF620: dataforge-sidecar executable not found".to_owned(),
            data: Value::Null,
        };
    };
    let mut command = build_sidecar_cli_command(&target, args);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    match command.output() {
        Ok(out) => {
            let exit_code = out.status.code().unwrap_or(1);
            let stdout = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            let data = serde_json::from_str::<Value>(&stdout).unwrap_or(Value::Null);
            let output = if !stdout.is_empty() {
                stdout
            } else {
                stderr
            };
            CliCommandRunResult {
                ok: exit_code == 0,
                command: raw_cmd.to_owned(),
                exit_code,
                mode: "single".to_owned(),
                method,
                duration_ms: start.elapsed().as_millis() as u64,
                output,
                data,
            }
        }
        Err(err) => CliCommandRunResult {
            ok: false,
            command: raw_cmd.to_owned(),
            exit_code: 1,
            mode: "single".to_owned(),
            method,
            duration_ms: start.elapsed().as_millis() as u64,
            output: format!("DF621: failed launching dataforge-sidecar CLI: {err}"),
            data: Value::Null,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_sidecar_binary_finds_dist_executable() {
        let root = env::temp_dir().join(format!(
            "dataforge-manifest-sidecar-test-{}",
            std::process::id()
        ));
        let bin_dir = root.join("sidecar").join("dist").join(SIDE_CAR_DIR);
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&bin_dir).unwrap();
        let exe = bin_dir.join(SIDE_CAR_EXECUTABLE);
        fs::write(&exe, b"bin").unwrap();
        assert_eq!(manifest_sidecar_binary(&root), Some(exe));
        let _ = fs::remove_dir_all(&root);
        assert_eq!(manifest_sidecar_binary(&root), None);
    }

    #[test]
    fn python_sidecar_cli_uses_safe_path_env_instead_of_py311_flag() {
        let target = SidecarCliTarget::Python {
            executable: PathBuf::from("python3"),
            pythonpath: Some(PathBuf::from("src")),
            module: "dataforge_workbench.desktop_sidecar",
        };
        let cmd = build_sidecar_cli_command(&target, &["research-map".into(), "list-projects".into()]);
        let argv: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(!argv.iter().any(|a| a == "-P"));
        assert_eq!(
            argv,
            vec!["-m", "dataforge_workbench.desktop_sidecar", "--cli", "research-map", "list-projects"]
        );
        let safe_path = cmd
            .get_envs()
            .find(|(k, _)| *k == "PYTHONSAFEPATH")
            .and_then(|(_, v)| v)
            .and_then(|v| v.to_str());
        assert_eq!(safe_path, Some("1"));
    }
}
