use serde::Deserialize;
use serde_json::Value;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};

const MAX_OUTPUT_BYTES: usize = 8 * 1024 * 1024; // 8 MiB bounded stdout/stderr cap

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConvertInspectRequest {
    pub source_path: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConvertPreflightRequest {
    pub source_path: String,
    pub preset_id: String,
    pub output_path: Option<String>,
    pub base_model_path: Option<String>,
    pub recipe_id: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConvertRunRequest {
    pub source_path: String,
    pub preset_id: String,
    pub output_path: String,
    pub base_model_path: Option<String>,
    #[serde(default)]
    pub dry_run: bool,
    pub imatrix_path: Option<String>,
    pub experts: Option<u32>,
    pub top_k: Option<u32>,
    pub recipe_id: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConvertVerifyRequest {
    pub output_path: String,
}

fn resolve_python_cli() -> (String, Vec<String>) {
    if let Ok(explicit) = std::env::var("DATAFORGE_PYTHON") {
        if !explicit.trim().is_empty() {
            return (
                explicit,
                vec!["-m".into(), "dataforge_workbench.cli".into()],
            );
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let candidates = [
            cwd.join(".venv/bin/python"),
            cwd.join("../../.venv/bin/python"),
            cwd.join(".venv/Scripts/python.exe"),
            cwd.join("../../.venv/Scripts/python.exe"),
        ];
        for cand in candidates {
            if cand.is_file() {
                return (
                    cand.to_string_lossy().into_owned(),
                    vec!["-m".into(), "dataforge_workbench.cli".into()],
                );
            }
        }
    }
    #[cfg(target_os = "windows")]
    let default_python = "python";
    #[cfg(not(target_os = "windows"))]
    let default_python = "python3";
    (
        default_python.into(),
        vec!["-m".into(), "dataforge_workbench.cli".into()],
    )
}

fn read_bounded<R: Read>(reader: &mut R, limit: usize) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let mut handle = reader.take((limit + 1) as u64);
    handle
        .read_to_end(&mut buf)
        .map_err(|e| format!("Failed reading CLI output: {e}"))?;
    if buf.len() > limit {
        return Err(format!("CLI output exceeded {} bytes safety cap", limit));
    }
    Ok(buf)
}

async fn invoke_convert_cli(sub_args: Vec<String>) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let (program, mut base_args) = resolve_python_cli();
        base_args.push("convert".into());
        base_args.extend(sub_args);
        base_args.push("--json".into());

        let mut child = Command::new(&program)
            .args(&base_args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to spawn DataForge convert CLI ({program}): {e}"))?;

        let mut stdout_pipe = child
            .stdout
            .take()
            .ok_or_else(|| "Missing stdout pipe".to_string())?;
        let mut stderr_pipe = child
            .stderr
            .take()
            .ok_or_else(|| "Missing stderr pipe".to_string())?;

        // Drain stdout and stderr concurrently to avoid OS pipe buffer deadlocks.
        let stdout_handle =
            std::thread::spawn(move || read_bounded(&mut stdout_pipe, MAX_OUTPUT_BYTES));
        let stderr_handle =
            std::thread::spawn(move || read_bounded(&mut stderr_pipe, MAX_OUTPUT_BYTES));

        let stdout_res = stdout_handle
            .join()
            .map_err(|_| "Failed to join stdout reader thread".to_string())?;
        let stderr_res = stderr_handle
            .join()
            .map_err(|_| "Failed to join stderr reader thread".to_string())?;
        if stdout_res.is_err() || stderr_res.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let stdout_bytes = stdout_res?;
        let stderr_bytes = stderr_res?;
        let status = child
            .wait()
            .map_err(|e| format!("Failed waiting for convert CLI: {e}"))?;

        let stdout_str = String::from_utf8_lossy(&stdout_bytes).trim().to_string();
        let stderr_str = String::from_utf8_lossy(&stderr_bytes).trim().to_string();

        if !stdout_str.is_empty() {
            if let Ok(parsed) = serde_json::from_str::<Value>(&stdout_str) {
                if status.success() || matches!(status.code(), Some(1) | Some(2)) {
                    return Ok(parsed);
                }
                return Err(parsed.to_string());
            }
        }

        if !status.success() {
            return Err(if !stderr_str.is_empty() {
                stderr_str
            } else {
                format!("Convert CLI failed with status: {status}")
            });
        }

        let preview: String = stdout_str.chars().take(400).collect();
        Err(format!(
            "Convert CLI returned non-JSON output: {preview}"
        ))
    })
    .await
    .map_err(|e| format!("Convert worker join error: {e}"))?
}

fn validate_non_empty(label: &str, value: &str) -> Result<String, String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(format!("{label} cannot be empty"));
    }
    if trimmed.starts_with('-') {
        return Err(format!("{label} cannot start with '-'"));
    }
    let _ = PathBuf::from(trimmed);
    Ok(trimmed.to_string())
}

#[tauri::command]
pub async fn convert_list_presets() -> Result<Value, String> {
    invoke_convert_cli(vec!["presets".into(), "--all".into()]).await
}

#[tauri::command]
pub async fn convert_check_toolchains() -> Result<Value, String> {
    invoke_convert_cli(vec!["toolchains".into()]).await
}

#[tauri::command]
pub async fn convert_inspect_model(req: ConvertInspectRequest) -> Result<Value, String> {
    let source = validate_non_empty("source_path", &req.source_path)?;
    invoke_convert_cli(vec!["inspect".into(), source]).await
}

#[tauri::command]
pub async fn convert_recipes() -> Result<Value, String> {
    invoke_convert_cli(vec!["recipes".into()]).await
}

#[tauri::command]
pub async fn convert_learn_recipe(
    source_path: String,
    recipe_id: Option<String>,
    name: Option<String>,
) -> Result<Value, String> {
    let source = validate_non_empty("source_path", &source_path)?;
    let mut args = vec!["learn-recipe".into(), "--source".into(), source];
    if let Some(id) = recipe_id.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--id".into());
        args.push(validate_non_empty("recipe_id", id)?);
    }
    if let Some(n) = name.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--name".into());
        args.push(validate_non_empty("name", n)?);
    }
    invoke_convert_cli(args).await
}

#[tauri::command]
pub async fn convert_preflight(req: ConvertPreflightRequest) -> Result<Value, String> {
    let source = validate_non_empty("source_path", &req.source_path)?;
    let preset = validate_non_empty("preset_id", &req.preset_id)?;
    let mut args = vec!["plan".into(), source, "--preset".into(), preset];
    if let Some(out) = req.output_path.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--output".into());
        args.push(validate_non_empty("output_path", out)?);
    }
    if let Some(base) = req.base_model_path.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--base-model".into());
        args.push(validate_non_empty("base_model_path", base)?);
    }
    if let Some(recipe) = req.recipe_id.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--recipe".into());
        args.push(validate_non_empty("recipe_id", recipe)?);
    }
    invoke_convert_cli(args).await
}

#[tauri::command]
pub async fn convert_run_model(req: ConvertRunRequest) -> Result<Value, String> {
    let source = validate_non_empty("source_path", &req.source_path)?;
    let preset = validate_non_empty("preset_id", &req.preset_id)?;
    let output = validate_non_empty("output_path", &req.output_path)?;
    let mut args = vec![
        "run".into(),
        source,
        "--preset".into(),
        preset,
        "--output".into(),
        output,
    ];
    if let Some(base) = req.base_model_path.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--base-model".into());
        args.push(validate_non_empty("base_model_path", base)?);
    }
    if req.dry_run {
        args.push("--dry-run".into());
    }
    if let Some(imatrix) = req.imatrix_path.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--imatrix".into());
        args.push(validate_non_empty("imatrix_path", imatrix)?);
    }
    if let Some(experts) = req.experts {
        args.push("--experts".into());
        args.push(experts.to_string());
    }
    if let Some(top_k) = req.top_k {
        args.push("--top-k".into());
        args.push(top_k.to_string());
    }
    if let Some(recipe) = req.recipe_id.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--recipe".into());
        args.push(validate_non_empty("recipe_id", recipe)?);
    }
    invoke_convert_cli(args).await
}

#[tauri::command]
pub async fn convert_verify_model(req: ConvertVerifyRequest) -> Result<Value, String> {
    let output = validate_non_empty("output_path", &req.output_path)?;
    invoke_convert_cli(vec!["verify".into(), output]).await
}

#[tauri::command]
pub async fn convert_format_schema() -> Result<Value, String> {
    invoke_convert_cli(vec!["format-schema".into()]).await
}

#[tauri::command]
pub async fn convert_format_validate(spec: String) -> Result<Value, String> {
    if spec.trim().is_empty() {
        return Err("spec must not be empty".into());
    }
    invoke_convert_cli(vec!["format-validate".into(), "--spec".into(), spec]).await
}

#[tauri::command]
pub async fn convert_format_plan(
    source_path: String,
    format_ref: Option<String>,
    spec: Option<String>,
    allow_lossy: Option<bool>,
) -> Result<Value, String> {
    let source = validate_non_empty("source_path", &source_path)?;
    let mut args = vec!["format-plan".into(), source];
    if let Some(fr) = format_ref.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--format-ref".into());
        args.push(validate_non_empty("format_ref", fr)?);
    }
    if let Some(sp) = spec.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--spec".into());
        args.push(sp.to_string());
    }
    if allow_lossy.unwrap_or(false) {
        args.push("--allow-lossy".into());
    }
    invoke_convert_cli(args).await
}

#[tauri::command]
pub async fn convert_format_run(
    source_path: String,
    output_path: String,
    format_ref: Option<String>,
    spec: Option<String>,
    expected_digest: Option<String>,
    overwrite: Option<bool>,
    allow_lossy: Option<bool>,
) -> Result<Value, String> {
    let source = validate_non_empty("source_path", &source_path)?;
    let output = validate_non_empty("output_path", &output_path)?;
    let mut args = vec!["format-run".into(), source, "--output".into(), output];
    if let Some(fr) = format_ref.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--format-ref".into());
        args.push(validate_non_empty("format_ref", fr)?);
    }
    if let Some(sp) = spec.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--spec".into());
        args.push(sp.to_string());
    }
    if let Some(dg) = expected_digest.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--expected-digest".into());
        args.push(validate_non_empty("expected_digest", dg)?);
    }
    if overwrite.unwrap_or(false) {
        args.push("--overwrite".into());
    }
    if allow_lossy.unwrap_or(false) {
        args.push("--allow-lossy".into());
    }
    invoke_convert_cli(args).await
}

#[tauri::command]
pub async fn convert_format_verify(
    output_path: String,
    source_path: Option<String>,
) -> Result<Value, String> {
    let output = validate_non_empty("output_path", &output_path)?;
    let mut args = vec!["format-verify".into(), output];
    if let Some(src) = source_path.as_deref().filter(|s| !s.trim().is_empty()) {
        args.push("--source".into());
        args.push(validate_non_empty("source_path", src)?);
    }
    invoke_convert_cli(args).await
}

#[tauri::command]
pub async fn convert_format_inspect(path: String) -> Result<Value, String> {
    let target = validate_non_empty("path", &path)?;
    invoke_convert_cli(vec!["format-inspect".into(), target]).await
}
