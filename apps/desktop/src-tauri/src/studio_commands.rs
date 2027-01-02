use super::{
    call_sidecar_async, call_sidecar_with_timeout_async, call_sidecar_with_timeout, checked_workspace_path, require_workspace_identity,
    spawn_ipc, validate_checkpoint_or_file_with_exts, validate_regular_file_with_exts,
    workspace_check_for, workspace_data_request_async, workspace_identity, workspace_long_request_async,
    workspace_request_with_timeout, workspace_request_with_timeout_async, Bridge, DesktopDiagnostic,
    WorkspacePreference, EXPORT_TIMEOUT, HF_PULL_TIMEOUT, URL_INSPECT_TIMEOUT, WEIGHTS_OP_TIMEOUT,
};
use serde_json::{Map, Value};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{Emitter, State};
use tauri_plugin_dialog::DialogExt;

#[tauri::command]
pub(super) async fn studio_overview(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.overview",
        serde_json::json!({}),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_colab_status(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.colab.status",
        serde_json::json!({}),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_colab_configure(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    client_id: String,
    default_spec: String,
    execution_mode: String,
    allow_gpu_fallback: Option<bool>,
    local_python: Option<String>,
    local_device: Option<String>,
    idle_timeout_minutes: Option<i64>,
    colab_gpu_fallback_order: Option<Vec<String>>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::json!({
        "client_id": client_id,
        "default_spec": default_spec,
        "execution_mode": execution_mode,
    });
    if let Some(enabled) = allow_gpu_fallback {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert(
                "allow_gpu_fallback".to_string(),
                Value::String(if enabled { "true" } else { "false" }.to_string()),
            );
        }
    }
    if let Some(py) = local_python {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("local_python".to_string(), Value::String(py));
        }
    }
    if let Some(dev) = local_device {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("local_device".to_string(), Value::String(dev));
        }
    }
    if let Some(idle_min) = idle_timeout_minutes {
        if !(0..=240).contains(&idle_min) {
            return Err(DesktopDiagnostic {
                code: "DF618".to_string(),
                severity: "ERROR".to_string(),
                summary: "idle_timeout_minutes must be between 0 and 240".to_string(),
                plugin_invocation: None,
            });
        }
        if let Some(obj) = payload.as_object_mut() {
            obj.insert(
                "idle_timeout_minutes".to_string(),
                Value::String(idle_min.to_string()),
            );
        }
    }
    if let Some(order) = colab_gpu_fallback_order {
        payload["colab_gpu_fallback_order"] = Value::String(serde_json::json!(order).to_string());
    }
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.colab.configure",
        payload,
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_local_probe(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    python_executable: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(py) = python_executable.filter(|s| !s.trim().is_empty()) {
        payload.insert("python_executable".to_owned(), Value::String(py));
    }
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.local.probe",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_colab_login(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    client_id: String,
    pick_client_file: bool,
) -> Result<Option<Value>, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    let workspace = checked_workspace_path(&prefs)?;
    let selection = if pick_client_file {
        let (sender, mut receiver) = tauri::async_runtime::channel(1);
        app.dialog()
            .file()
            .set_title("Select Google Desktop OAuth JSON")
            .add_filter("Google OAuth JSON", &["json"])
            .pick_file(move |picked| {
                let _ = sender.blocking_send(picked);
            });
        match receiver
            .recv()
            .await
            .ok_or_else(|| DesktopDiagnostic::new("DF103"))?
        {
            Some(path) => Some(path),
            None => return Ok(None),
        }
    } else {
        None
    };
    spawn_ipc(move || {
        let client_id_file = if let Some(path) = selection {
            let picked = path
                .into_path()
                .map_err(|_| DesktopDiagnostic::new("DF103"))?;
            validate_regular_file_with_exts(&picked, &[".json"])?
        } else {
            String::new()
        };
        let payload = serde_json::json!({
            "workspace": workspace,
            "client_id": client_id,
            "client_id_file": client_id_file,
        });
        let res = call_sidecar_with_timeout(
            &app,
            &bridge,
            "studio.colab.login",
            payload,
            Duration::from_secs(240),
        )?;
        Ok(Some(res))
    })
    .await
}

#[tauri::command]
pub(super) async fn studio_colab_specs(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Value, DesktopDiagnostic> {
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.colab.specs",
        serde_json::json!({}),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_import_pairs_file(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Option<Value>, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    let app_check = app.clone();
    let bridge_check = Arc::clone(&bridge);
    let prefs_check = Arc::clone(&prefs);
    let identity = spawn_ipc(move || {
        let identity = workspace_identity(
            &*prefs_check
                .lock()
                .map_err(|_| DesktopDiagnostic::new("DF629"))?,
        )?;
        let workspace_state = workspace_check_for(&app_check, &bridge_check, &prefs_check)?;
        if workspace_state.state != "valid" {
            return Err(DesktopDiagnostic::new("DF003"));
        }
        Ok(identity)
    })
    .await?;
    let (sender, mut receiver) = tauri::async_runtime::channel(1);
    app.dialog()
        .file()
        .set_title("Choose SFT pairs file (.jsonl, .csv, .tsv)")
        .add_filter("SFT training pairs", &["jsonl", "csv", "tsv"])
        .pick_file(move |picked| {
            let _ = sender.blocking_send(picked);
        });
    let selection = receiver
        .recv()
        .await
        .ok_or_else(|| DesktopDiagnostic::new("DF103"))?;
    spawn_ipc(move || {
        let picked = match selection {
            Some(path) => path
                .into_path()
                .map_err(|_| DesktopDiagnostic::new("DF103"))?,
            None => return Ok(None),
        };
        require_workspace_identity(
            &*prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?,
            &identity,
        )?;
        let source = validate_regular_file_with_exts(&picked, &[".jsonl", ".csv", ".tsv"])?;
        let res = call_sidecar_with_timeout(
            &app,
            &bridge,
            "studio.dataset.import_pairs",
            serde_json::json!({
                "workspace": identity.path,
                "source": source,
                "display_name": "",
            }),
            EXPORT_TIMEOUT,
        )?;
        Ok(Some(res))
    })
    .await
}


#[tauri::command]
pub(super) async fn studio_pairs_list(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    trait_name: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.pairs.list",
        serde_json::json!({ "trait": trait_name }),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_pairs_add(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    trait_name: String,
    prompt: String,
    positive_response: String,
    negative_response: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.pairs.add",
        serde_json::json!({
            "trait": trait_name,
            "prompt": prompt,
            "positive_response": positive_response,
            "negative_response": negative_response,
        }),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_pairs_delete(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    pair_id: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.pairs.delete",
        serde_json::json!({ "pair_id": pair_id }),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_pairs_from_dataset(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    manifest_artifact_id: String,
    trait_name: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.pairs.from_dataset",
        serde_json::json!({
            "manifest_artifact_id": manifest_artifact_id,
            "trait": trait_name,
        }),
    )
    .await
}

pub(super) fn studio_optional_payload<const N: usize>(
    fields: [(&str, Option<String>); N],
) -> serde_json::Map<String, Value> {
    fields
        .into_iter()
        .filter_map(|(key, value)| Some((key.to_owned(), Value::String(value?))))
        .collect()
}

pub(super) fn insert_pro_training_config(
    payload: &mut Map<String, Value>,
    pro_config: Option<Value>,
) -> Result<(), DesktopDiagnostic> {
    if let Some(config) = pro_config {
        if !config.is_object() {
            return Err(DesktopDiagnostic::new("DF618"));
        }
        payload.insert("pro_config".to_owned(), config);
    }
    Ok(())
}

// Option<String> maps both a missing key and JSON null to None. Only
// omission is the legacy SFT request, so inspect this field before dispatch.
fn estimate_objective_arg(body: &Value) -> Result<Option<String>, DesktopDiagnostic> {
    let fields = body.as_object().ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
    match fields.get("objective") {
        None => Ok(None),
        Some(Value::String(s)) if matches!(s.as_str(), "sft" | "dpo" | "orpo") => Ok(Some(s.clone())),
        _ => Err(DesktopDiagnostic::new("DF618")),
    }
}

#[cfg(test)]
mod estimate_objective_tests {
    use super::estimate_objective_arg;
    use serde_json::json;

    #[test]
    fn omission_is_legacy_and_explicit_objectives_are_preserved() {
        assert_eq!(estimate_objective_arg(&json!({"baseModel":"m"})).unwrap(), None);
        for name in ["sft", "dpo", "orpo"] {
            let body = json!({"baseModel":"m","objective":name});
            assert_eq!(estimate_objective_arg(&body).unwrap().as_deref(), Some(name));
        }
    }

    #[test]
    fn explicit_null_or_invalid_objective_never_becomes_sft() {
        for value in [json!(null), json!(""), json!("DPO"), json!(" dpo"), json!("other"),
                      json!(false), json!(true), json!(0), json!([]), json!({})] {
            let body = json!({"baseModel":"m","objective":value});
            assert_eq!(estimate_objective_arg(&body).unwrap_err().code, "DF618");
        }
        assert_eq!(estimate_objective_arg(&json!(null)).unwrap_err().code, "DF618");
    }
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn studio_estimate_vram(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    base_model: String,
    target_family: Option<String>,
    request: tauri::ipc::Request<'_>,
    quantization_mode: Option<String>,
    gradient_checkpointing: Option<String>,
    batch_size: Option<u64>,
    max_seq_length: Option<u64>,
    lora_r: Option<u64>,
    max_pixels: Option<u64>,
    available_vram_gb: Option<f64>,
    known_model_params_b: Option<f64>,
    pro_config: Option<Value>,
) -> Result<Value, DesktopDiagnostic> {
    let tauri::ipc::InvokeBody::Json(body) = request.body() else {
        return Err(DesktopDiagnostic::new("DF618"));
    };
    let objective = estimate_objective_arg(body)?;
    let mut payload = studio_optional_payload([
        ("base_model", Some(base_model)),
        ("target_family", target_family),
        ("objective", objective),
        ("quantization_mode", quantization_mode),
        ("gradient_checkpointing", gradient_checkpointing),
        ("batch_size", batch_size.map(|value| value.to_string())),
        ("max_seq_length", max_seq_length.map(|value| value.to_string())),
        ("lora_r", lora_r.map(|value| value.to_string())),
        ("max_pixels", max_pixels.map(|value| value.to_string())),
        ("available_vram_gb", available_vram_gb.map(|value| value.to_string())),
        ("known_model_params_b", known_model_params_b.map(|value| value.to_string())),
    ]);
    insert_pro_training_config(&mut payload, pro_config)?;
    call_sidecar_async(
        app,
        Arc::clone(state.inner()),
        "studio.estimate_vram",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_export_training_preset(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    pro_config: Option<Value>,
    name: Option<String>,
    target_family: Option<String>,
    notes: Option<String>,
    hyperparameters: Option<Map<String, Value>>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = studio_optional_payload([
        ("name", name),
        ("target_family", target_family),
        ("notes", notes),
    ]);
    insert_pro_training_config(&mut payload, pro_config)?;
    if let Some(hyperparameters) = hyperparameters {
        payload.insert("hyperparameters".to_owned(), Value::Object(hyperparameters));
    }
    call_sidecar_async(
        app,
        Arc::clone(state.inner()),
        "studio.export_training_preset",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_import_training_preset(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preset_json: Value,
) -> Result<Value, DesktopDiagnostic> {
    call_sidecar_async(
        app,
        Arc::clone(state.inner()),
        "studio.import_training_preset",
        serde_json::json!({ "preset_json": preset_json }),
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn studio_whisper_finetune_launch(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    bundle_id: String,
    base_model: String,
    output_name: Option<String>,
    epochs: Option<u64>,
    lora_r: Option<u64>,
    lora_alpha: Option<u64>,
    learning_rate: Option<f64>,
    batch_size: Option<u64>,
    language: Option<String>,
    task: Option<String>,
    max_duration_ms: Option<u64>,
    load_in_4bit: Option<bool>,
    model_revision: Option<String>,
    execution_mode: Option<String>,
    runtime_spec: Option<String>,
    async_mode: Option<bool>,
    pro_config: Option<Value>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = studio_optional_payload([
        ("bundle_id", Some(bundle_id)),
        ("base_model", Some(base_model)),
        ("output_name", output_name),
        ("epochs", epochs.map(|value| value.to_string())),
        ("lora_r", lora_r.map(|value| value.to_string())),
        ("lora_alpha", lora_alpha.map(|value| value.to_string())),
        ("learning_rate", learning_rate.map(|value| value.to_string())),
        ("batch_size", batch_size.map(|value| value.to_string())),
        ("language", language),
        ("task", task),
        ("max_duration_ms", max_duration_ms.map(|value| value.to_string())),
        ("load_in_4bit", load_in_4bit.map(|value| value.to_string())),
        ("model_revision", model_revision),
        ("execution_mode", execution_mode),
        ("runtime_spec", runtime_spec),
        ("async_mode", async_mode.map(|value| value.to_string())),
    ]);
    insert_pro_training_config(&mut payload, pro_config)?;
    let result = workspace_long_request_async(
        app.clone(),
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.whisper.finetune.launch",
        Value::Object(payload),
    )
    .await?;
    let _ = app.emit(
        "dataforge:studio-runs-changed",
        serde_json::json!({ "kind": "launch" }),
    );
    Ok(result)
}

#[tauri::command]
pub(super) async fn studio_pairs_export_preference(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    trait_name: Option<String>,
    output_name: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.pairs.export_preference",
        Value::Object(studio_optional_payload([("trait", trait_name), ("output_name", output_name)])),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_eval_diff_runs(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    run_ids: Vec<String>,
    metrics: Option<Vec<String>>,
) -> Result<Value, DesktopDiagnostic> {
    let payload = studio_optional_payload([
        ("run_ids", Some(serde_json::json!(run_ids).to_string())),
        ("metrics", metrics.map(|items| serde_json::json!(items).to_string())),
    ]);
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.eval.diff_runs",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn studio_eval_run_rubric(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    rubric: serde_json::Map<String, Value>,
    suite_name: Option<String>,
    run_id: Option<String>,
    adapter_path: Option<String>,
    samples: Option<Vec<serde_json::Map<String, Value>>>,
    execution_mode: Option<String>,
    runtime_spec: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let payload = studio_optional_payload([
        ("rubric", Some(Value::Object(rubric).to_string())),
        ("suite_name", suite_name),
        ("run_id", run_id),
        ("adapter_path", adapter_path),
        ("samples", samples.map(|items| serde_json::json!(items).to_string())),
        ("execution_mode", execution_mode),
        ("runtime_spec", runtime_spec),
    ]);
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.eval.run_rubric",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_eval_results_list(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    limit: Option<i64>,
    run_id: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let payload = studio_optional_payload([
        ("limit", limit.map(|value| value.to_string())),
        ("run_id", run_id),
    ]);
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.eval.results.list",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn studio_finetune_launch(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    base_model: String,
    manifest_artifact_id: String,
    epochs: String,
    lora_r: String,
    learning_rate: String,
    runtime_spec: String,
    execution_mode: String,
    vaccine_vector_id: String,
    lisa_layers: Option<String>,
    training_objective: Option<String>,
    beta: Option<f64>,
    preference_source: Option<String>,
    pair_trait_filter: Option<String>,
    model_revision: Option<String>,
    resume_from_checkpoint: Option<String>,
    colab_gpu_fallback_order: Option<Vec<String>>,
    pro_config: Option<Value>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    insert_pro_training_config(&mut payload, pro_config)?;
    payload.insert("base_model".to_owned(), Value::String(base_model));
    payload.insert(
        "manifest_artifact_id".to_owned(),
        Value::String(manifest_artifact_id),
    );
    payload.insert("epochs".to_owned(), Value::String(epochs));
    payload.insert("lora_r".to_owned(), Value::String(lora_r));
    payload.insert("learning_rate".to_owned(), Value::String(learning_rate));
    payload.insert("runtime_spec".to_owned(), Value::String(runtime_spec));
    payload.insert("execution_mode".to_owned(), Value::String(execution_mode));
    payload.insert("vaccine_vector_id".to_owned(), Value::String(vaccine_vector_id));
    if let Some(lisa) = lisa_layers.filter(|s| !s.trim().is_empty()) {
        payload.insert("lisa_layers".to_owned(), Value::String(lisa));
    }
    payload.extend(studio_optional_payload([
        ("training_objective", training_objective),
        ("beta", beta.map(|value| value.to_string())),
        ("preference_source", preference_source),
        ("pair_trait_filter", pair_trait_filter),
        ("model_revision", model_revision),
        ("resume_from_checkpoint", resume_from_checkpoint),
        ("colab_gpu_fallback_order", colab_gpu_fallback_order.map(|order| serde_json::json!(order).to_string())),
    ]));
    let result = workspace_long_request_async(
        app.clone(),
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.finetune.launch",
        Value::Object(payload),
    )
    .await?;
    let _ = app.emit(
        "dataforge:studio-runs-changed",
        serde_json::json!({ "kind": "launch" }),
    );
    Ok(result)
}

#[tauri::command]
pub(super) async fn studio_steering_extract(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    base_model: String,
    trait_name: String,
    layer_fraction: String,
    runtime_spec: String,
    execution_mode: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.steering.extract",
        serde_json::json!({
            "base_model": base_model,
            "trait": trait_name,
            "layer_fraction": layer_fraction,
            "runtime_spec": runtime_spec,
            "execution_mode": execution_mode,
        }),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_steering_compare(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    vector_id: String,
    prompt: String,
    prompts: Option<String>,
    alpha: String,
    bake_mode: String,
    execution_mode: String,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("vector_id".to_owned(), Value::String(vector_id));
    payload.insert("prompt".to_owned(), Value::String(prompt));
    if let Some(batch) = prompts.filter(|s| !s.trim().is_empty()) {
        payload.insert("prompts".to_owned(), Value::String(batch));
    }
    payload.insert("alpha".to_owned(), Value::String(alpha));
    payload.insert("bake_mode".to_owned(), Value::String(bake_mode));
    payload.insert("execution_mode".to_owned(), Value::String(execution_mode));
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.steering.compare",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_adapter_compare(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    run_id: String,
    prompt: String,
    prompts: Option<String>,
    runtime_spec: String,
    execution_mode: String,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("run_id".to_owned(), Value::String(run_id));
    payload.insert("prompt".to_owned(), Value::String(prompt));
    if let Some(batch) = prompts.filter(|s| !s.trim().is_empty()) {
        payload.insert("prompts".to_owned(), Value::String(batch));
    }
    payload.insert("runtime_spec".to_owned(), Value::String(runtime_spec));
    payload.insert("execution_mode".to_owned(), Value::String(execution_mode));
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.adapter.compare",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn studio_model_export(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    run_id: Option<String>,
    vector_id: Option<String>,
    export_format: String,
    bake_mode: String,
    alpha: String,
    output_name: Option<String>,
    runtime_spec: String,
    execution_mode: String,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(id) = run_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("run_id".to_owned(), Value::String(id));
    }
    if let Some(vid) = vector_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("vector_id".to_owned(), Value::String(vid));
    }
    if let Some(name) = output_name.filter(|s| !s.trim().is_empty()) {
        payload.insert("output_name".to_owned(), Value::String(name));
    }
    payload.insert("export_format".to_owned(), Value::String(export_format));
    payload.insert("bake_mode".to_owned(), Value::String(bake_mode));
    payload.insert("alpha".to_owned(), Value::String(alpha));
    payload.insert("runtime_spec".to_owned(), Value::String(runtime_spec));
    payload.insert("execution_mode".to_owned(), Value::String(execution_mode));
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.model.export",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_weights_inspect(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    run_id: Option<String>,
    path: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let mut payload = serde_json::Map::new();
        if let Some(id) = run_id.filter(|s| !s.trim().is_empty()) {
            payload.insert("run_id".to_owned(), Value::String(id));
        }
        if let Some(raw_path) = path.filter(|s| !s.trim().is_empty()) {
            let valid_path =
                validate_checkpoint_or_file_with_exts(Path::new(&raw_path), &[".safetensors", ".zip"])?;
            payload.insert("path".to_owned(), Value::String(valid_path));
        }
        workspace_request_with_timeout(
            &app,
            &bridge,
            &prefs,
            "studio.weights.inspect",
            Value::Object(payload),
            WEIGHTS_OP_TIMEOUT,
        )
    })
    .await
}

#[tauri::command]
pub(super) async fn studio_weights_edit(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    run_id: Option<String>,
    path: Option<String>,
    output_name: String,
    global_scale: String,
    layer_scales: Option<String>,
    zero_modules: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let mut payload = serde_json::Map::new();
        if let Some(id) = run_id.filter(|s| !s.trim().is_empty()) {
            payload.insert("run_id".to_owned(), Value::String(id));
        }
        if let Some(raw_path) = path.filter(|s| !s.trim().is_empty()) {
            let valid_path =
                validate_regular_file_with_exts(Path::new(&raw_path), &[".safetensors", ".zip"])?;
            payload.insert("path".to_owned(), Value::String(valid_path));
        }
        payload.insert("output_name".to_owned(), Value::String(output_name));
        payload.insert("global_scale".to_owned(), Value::String(global_scale));
        if let Some(ls) = layer_scales.filter(|s| !s.trim().is_empty()) {
            payload.insert("layer_scales".to_owned(), Value::String(ls));
        }
        if let Some(zm) = zero_modules.filter(|s| !s.trim().is_empty()) {
            payload.insert("zero_modules".to_owned(), Value::String(zm));
        }
        workspace_request_with_timeout(
            &app,
            &bridge,
            &prefs,
            "studio.weights.edit",
            Value::Object(payload),
            WEIGHTS_OP_TIMEOUT,
        )
    })
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn studio_weights_stream_bake(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    source_path: String,
    mode: String,
    vector_id: Option<String>,
    output_name: Option<String>,
    alpha: Option<String>,
    layer_indices: Option<String>,
    target_submodules: Option<String>,
    layer_scale: Option<String>,
    preserve_norm: Option<bool>,
    head_surgery: Option<String>,
    subspace_directions: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let bridge = Arc::clone(state.inner());
    let prefs = Arc::clone(preferences.inner());
    spawn_ipc(move || {
        let valid_src = validate_checkpoint_or_file_with_exts(
            Path::new(source_path.trim()),
            &[".safetensors"],
        )?;
        let mut payload = serde_json::Map::new();
        payload.insert("source_path".to_owned(), Value::String(valid_src));
        payload.insert("mode".to_owned(), Value::String(mode));
        if let Some(vid) = vector_id.filter(|s| !s.trim().is_empty()) {
            payload.insert("vector_id".to_owned(), Value::String(vid));
        }
        if let Some(out) = output_name.filter(|s| !s.trim().is_empty()) {
            payload.insert("output_name".to_owned(), Value::String(out));
        }
        if let Some(a) = alpha.filter(|s| !s.trim().is_empty()) {
            payload.insert("alpha".to_owned(), Value::String(a));
        }
        if let Some(layers) = layer_indices.filter(|s| !s.trim().is_empty()) {
            payload.insert("layer_indices".to_owned(), Value::String(layers));
        }
        if let Some(subs) = target_submodules.filter(|s| !s.trim().is_empty()) {
            payload.insert("target_submodules".to_owned(), Value::String(subs));
        }
        if let Some(scale) = layer_scale.filter(|s| !s.trim().is_empty()) {
            payload.insert("layer_scale".to_owned(), Value::String(scale));
        }
        if let Some(value) = preserve_norm {
            payload.insert("preserve_norm".to_owned(), Value::String(value.to_string()));
        }
        for (key, value) in [
            ("head_surgery", head_surgery),
            ("subspace_directions", subspace_directions),
        ] {
            if let Some(raw) = value.filter(|s| !s.trim().is_empty()) {
                payload.insert(key.to_owned(), Value::String(raw));
            }
        }
        workspace_request_with_timeout(
            &app,
            &bridge,
            &prefs,
            "studio.weights.stream_bake",
            Value::Object(payload),
            EXPORT_TIMEOUT,
        )
    })
    .await
}

#[tauri::command]
pub(super) async fn studio_vector_inspect(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    vector_id: String,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.vector.inspect",
        serde_json::json!({ "vector_id": vector_id }),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_vector_edit(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    vector_id: String,
    new_trait_name: Option<String>,
    scale: String,
    clamp_abs: Option<String>,
    zero_neuron_indices: Option<String>,
    keep_top_k: Option<String>,
    normalize: bool,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("vector_id".to_owned(), Value::String(vector_id));
    payload.insert("scale".to_owned(), Value::String(scale));
    payload.insert(
        "normalize".to_owned(),
        Value::String(if normalize { "true" } else { "false" }.to_owned()),
    );
    if let Some(name) = new_trait_name.filter(|s| !s.trim().is_empty()) {
        payload.insert("new_trait_name".to_owned(), Value::String(name));
    }
    if let Some(clamp) = clamp_abs.filter(|s| !s.trim().is_empty()) {
        payload.insert("clamp_abs".to_owned(), Value::String(clamp));
    }
    if let Some(indices) = zero_neuron_indices.filter(|s| !s.trim().is_empty()) {
        payload.insert("zero_neuron_indices".to_owned(), Value::String(indices));
    }
    if let Some(top_k) = keep_top_k.filter(|s| !s.trim().is_empty()) {
        payload.insert("keep_top_k".to_owned(), Value::String(top_k));
    }
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.vector.edit",
        Value::Object(payload),
    )
    .await
}

#[derive(serde::Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum ForkRequest {
    Serve {
        project_id: String,
        workspace_generation: u64,
        checkpoint_id: String,
        fencing_token: u64,
        confirmed: bool,
    },
    History,
    Capture {
        project_id: String,
        workspace_generation: u64,
        run_id: String,
        fencing_token: u64,
    },
    Train {
        project_id: String,
        workspace_generation: u64,
        checkpoint_id: String,
        fencing_token: u64,
        confirmed: bool,
    },
    Branch {
        project_id: String,
        workspace_generation: u64,
        checkpoint_id: String,
        new_branch_name: String,
        fencing_token: u64,
    },
}

fn fork_args(
    request: ForkRequest,
    workspace: &Path,
    pid: &str,
    generation: u64,
) -> Result<Vec<String>, DesktopDiagnostic> {
    use super::impact_commands::workbench_cli_args;
    match request {
        ForkRequest::Serve { .. } => Err(DesktopDiagnostic::new("DF618")),
        ForkRequest::History => workbench_cli_args(
            "studio",
            "fork-history",
            workspace,
            [],
            [("--project-id", Some(pid.to_owned()))],
            &[],
        ),
        ForkRequest::Capture { project_id, workspace_generation, run_id, fencing_token } => {
            if project_id != pid || workspace_generation != generation {
                return Err(DesktopDiagnostic::new("DF618"));
            }
            workbench_cli_args(
                "studio", "fork-capture", workspace, [],
                [
                    ("--project-id", Some(project_id)),
                    ("--run-id", Some(run_id)),
                    ("--fencing-token", Some(fencing_token.to_string())),
                ], &[],
            )
        }
        ForkRequest::Train { project_id, workspace_generation, checkpoint_id, fencing_token, confirmed } => {
            if !confirmed || project_id != pid || workspace_generation != generation {
                return Err(DesktopDiagnostic::new("DF618"));
            }
            workbench_cli_args(
                "studio", "fork-train", workspace, [],
                [
                    ("--project-id", Some(project_id)),
                    ("--checkpoint-id", Some(checkpoint_id)),
                    ("--fencing-token", Some(fencing_token.to_string())),
                ],
                &[("--confirm-training", Some(true))],
            )
        }
        ForkRequest::Branch {
            project_id,
            workspace_generation,
            checkpoint_id,
            new_branch_name,
            fencing_token,
        } => {
            if project_id != pid || workspace_generation != generation {
                return Err(DesktopDiagnostic::new("DF618"));
            }
            workbench_cli_args(
                "studio",
                "fork-branch",
                workspace,
                [],
                [
                    ("--project-id", Some(project_id)),
                    ("--checkpoint-id", Some(checkpoint_id)),
                    ("--new-branch-name", Some(new_branch_name)),
                    ("--fencing-token", Some(fencing_token.to_string())),
                ],
                &[],
            )
        }
    }
}

#[test]
fn fork_rejects_cross_project_or_stale_branch_requests() {
    let branch = || {
        serde_json::from_value::<ForkRequest>(serde_json::json!({
            "action": "branch", "project_id": "project-a", "workspace_generation": 4,
            "checkpoint_id": "M2", "new_branch_name": "exp/from-m2", "fencing_token": 7
        }))
        .unwrap()
    };
    let ws = Path::new("workspace");
    assert!(fork_args(branch(), ws, "project-b", 4).is_err());
    assert!(fork_args(branch(), ws, "project-a", 6).is_err());
    let args = fork_args(branch(), ws, "project-a", 4).unwrap();
    assert_eq!(args[1], "fork-branch");
    assert_eq!(&args[args.len() - 2..], ["--fencing-token", "7"]);
}

#[tauri::command]
pub(super) async fn studio_fork(
    app: tauri::AppHandle,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    serving: State<'_, Arc<super::local_serve_owner::LocalServeController>>,
    request: ForkRequest,
) -> Result<Value, DesktopDiagnostic> {
    use super::impact_commands::run_workbench_cli;

    let controller = Arc::clone(serving.inner());
    let prefs = Arc::clone(preferences.inner());
    let sidecar = super::resource_sidecar_path(&app).ok();
    spawn_ipc(move || {
        let identity =
            workspace_identity(&*prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?)?;
        let pid = identity
            .project_id
            .as_ref()
            .ok_or_else(|| DesktopDiagnostic::new("DF618"))?;
        if let ForkRequest::Serve { project_id, workspace_generation, checkpoint_id, fencing_token, confirmed } = request {
            if !confirmed || &project_id != pid || workspace_generation != identity.generation() {
                return Err(DesktopDiagnostic::new("DF618"));
            }
            return controller.promote_fork(&app, &prefs, &identity, checkpoint_id.clone(), |active| {
                let args = super::impact_commands::workbench_cli_args(
                    "studio", "fork-serve-check", &identity.path, [],
                    [("--project-id", Some(project_id.clone())), ("--checkpoint-id", Some(checkpoint_id.clone())),
                     ("--fencing-token", Some(fencing_token.to_string())), ("--active-sha256", Some(active.into()))],
                    &[("--confirmed", Some(true))],
                )?;
                let mut report = run_workbench_cli(args, sidecar.as_deref())?;
                if report["ok"] != true {
                    return Err(DesktopDiagnostic::new("DF618"));
                }
                Ok(report["data"].take())
            });
        }
        let args = fork_args(request, &identity.path, pid, identity.generation())?;
        let mut report = run_workbench_cli(args, sidecar.as_deref())?;
        require_workspace_identity(
            &*prefs.lock().map_err(|_| DesktopDiagnostic::new("DF629"))?,
            &identity,
        )?;
        if report["ok"] != true || report["data"]["project_id"].as_str() != Some(pid.as_str()) {
            return Err(DesktopDiagnostic::new("DF627"));
        }
        let mut data = report["data"].take();
        if let Some(rows) = data["milestones"].as_array_mut() {
            let current = controller.fork_origin(pid);
            for row in rows {
                row["is_serving"] = (current.is_some() && current.as_deref() == row["checkpoint_id"].as_str()).into();
            }
            data["serving_checkpoint_id"] = current.into();
        }
        data["workspace_generation"] = identity.generation().into();
        Ok(data)
    })
    .await
}

#[tauri::command]
pub(super) async fn studio_runs_list(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.runs.list",
        serde_json::json!({}),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_run_cancel(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    run_id: String,
) -> Result<Value, DesktopDiagnostic> {
    let result = workspace_data_request_async(
        app.clone(),
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.runs.cancel",
        serde_json::json!({ "run_id": run_id }),
    )
    .await?;
    let _ = app.emit(
        "dataforge:studio-runs-changed",
        serde_json::json!({ "kind": "cancel" }),
    );
    Ok(result)
}

#[tauri::command]
pub(super) async fn studio_colab_exec_cell(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    code: String,
    execution_mode: Option<String>,
    runtime_spec: Option<String>,
    timeout_s: Option<u32>,
    reset_runtime: Option<bool>,
    allow_create: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("code".to_owned(), Value::String(code));
    if let Some(mode) = execution_mode.filter(|s| !s.trim().is_empty()) {
        payload.insert("execution_mode".to_owned(), Value::String(mode));
    }
    if let Some(spec) = runtime_spec.filter(|s| !s.trim().is_empty()) {
        payload.insert("runtime_spec".to_owned(), Value::String(spec));
    }
    if let Some(timeout) = timeout_s {
        payload.insert("timeout_s".to_owned(), Value::String(timeout.to_string()));
    }
    if let Some(reset) = reset_runtime {
        payload.insert(
            "reset_runtime".to_owned(),
            Value::String(if reset { "true" } else { "false" }.to_owned()),
        );
    }
    if let Some(allow) = allow_create {
        payload.insert(
            "allow_create".to_owned(),
            Value::String(if allow { "true" } else { "false" }.to_owned()),
        );
    }
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.colab.exec_cell",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_colab_disconnect(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    suppress_errors: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(suppress) = suppress_errors {
        payload.insert(
            "suppress_errors".to_owned(),
            Value::String(if suppress { "true" } else { "false" }.to_owned()),
        );
    }
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.colab.disconnect",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_notebook_export(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    base_model: String,
    manifest_artifact_id: Option<String>,
    epochs: Option<String>,
    lora_r: Option<String>,
    learning_rate: Option<String>,
    runtime_spec: Option<String>,
    vaccine_vector_id: Option<String>,
    lisa_layers: Option<String>,
    scratchpad_code: Option<String>,
    training_objective: Option<String>,
    beta: Option<f64>,
    preference_source: Option<String>,
    pair_trait_filter: Option<String>,
    resume_from_checkpoint: Option<String>,
    colab_gpu_fallback_order: Option<Vec<String>>,
    pro_config: Option<Value>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    insert_pro_training_config(&mut payload, pro_config)?;
    payload.insert("base_model".to_owned(), Value::String(base_model));
    payload.insert(
        "manifest_artifact_id".to_owned(),
        Value::String(manifest_artifact_id.unwrap_or_default()),
    );
    payload.insert(
        "epochs".to_owned(),
        Value::String(epochs.filter(|s| !s.trim().is_empty()).unwrap_or_else(|| "1".to_owned())),
    );
    payload.insert(
        "lora_r".to_owned(),
        Value::String(lora_r.filter(|s| !s.trim().is_empty()).unwrap_or_else(|| "16".to_owned())),
    );
    payload.insert(
        "learning_rate".to_owned(),
        Value::String(
            learning_rate
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "0.0002".to_owned()),
        ),
    );
    payload.insert("runtime_spec".to_owned(), Value::String(runtime_spec.unwrap_or_default()));
    payload.insert(
        "vaccine_vector_id".to_owned(),
        Value::String(vaccine_vector_id.unwrap_or_default()),
    );
    payload.insert("lisa_layers".to_owned(), Value::String(lisa_layers.unwrap_or_default()));
    payload.insert(
        "scratchpad_code".to_owned(),
        Value::String(scratchpad_code.unwrap_or_default()),
    );
    payload.extend(studio_optional_payload([
        ("training_objective", training_objective),
        ("beta", beta.map(|value| value.to_string())),
        ("preference_source", preference_source),
        ("pair_trait_filter", pair_trait_filter),
        ("resume_from_checkpoint", resume_from_checkpoint),
        ("colab_gpu_fallback_order", colab_gpu_fallback_order.map(|order| serde_json::json!(order).to_string())),
    ]));
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.notebook.export",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_hf_status(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    verify: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert(
        "verify".to_owned(),
        Value::String(if verify.unwrap_or(false) { "true" } else { "false" }.to_owned()),
    );
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.hf.status",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_hf_auth(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    action: String,
    token: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("action".to_owned(), Value::String(action));
    if let Some(tok) = token.filter(|s| !s.trim().is_empty()) {
        payload.insert("token".to_owned(), Value::String(tok));
    }
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.hf.auth",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_hf_search(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    query: String,
    kind: Option<String>,
    limit: Option<u32>,
    safetensors_only: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("query".to_owned(), Value::String(query));
    if let Some(k) = kind.filter(|s| !s.trim().is_empty()) {
        payload.insert("kind".to_owned(), Value::String(k));
    }
    if let Some(lim) = limit {
        payload.insert("limit".to_owned(), Value::String(lim.to_string()));
    }
    if let Some(st) = safetensors_only {
        payload.insert(
            "safetensors_only".to_owned(),
            Value::String(if st { "true" } else { "false" }.to_owned()),
        );
    }
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.hf.search",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_hf_pull(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    repo_id: String,
    revision: String,
    kind: Option<String>,
    files: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("repo_id".to_owned(), Value::String(repo_id));
    payload.insert("revision".to_owned(), Value::String(revision));
    if let Some(k) = kind.filter(|s| !s.trim().is_empty()) {
        payload.insert("kind".to_owned(), Value::String(k));
    }
    if let Some(f) = files.filter(|s| !s.trim().is_empty()) {
        payload.insert("files".to_owned(), Value::String(f));
    }
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.hf.pull",
        Value::Object(payload),
        HF_PULL_TIMEOUT,
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn studio_hf_push(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    repo_id: String,
    artifact_kind: String,
    run_id: Option<String>,
    vector_id: Option<String>,
    source_path: Option<String>,
    private: Option<bool>,
    license: Option<String>,
    commit_message: Option<String>,
    branch: Option<String>,
    confirmation: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("repo_id".to_owned(), Value::String(repo_id));
    payload.insert("artifact_kind".to_owned(), Value::String(artifact_kind));
    payload.insert(
        "confirmation".to_owned(),
        Value::String(
            confirmation
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "PUSH_HUGGINGFACE_HUB".to_owned()),
        ),
    );
    if let Some(id) = run_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("run_id".to_owned(), Value::String(id));
    }
    if let Some(vid) = vector_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("vector_id".to_owned(), Value::String(vid));
    }
    if let Some(src) = source_path.filter(|s| !s.trim().is_empty()) {
        payload.insert("source_path".to_owned(), Value::String(src));
    }
    if let Some(priv_flag) = private {
        payload.insert(
            "private".to_owned(),
            Value::String(if priv_flag { "true" } else { "false" }.to_owned()),
        );
    }
    if let Some(lic) = license.filter(|s| !s.trim().is_empty()) {
        payload.insert("license".to_owned(), Value::String(lic));
    }
    if let Some(msg) = commit_message.filter(|s| !s.trim().is_empty()) {
        payload.insert("commit_message".to_owned(), Value::String(msg));
    }
    if let Some(br) = branch.filter(|s| !s.trim().is_empty()) {
        payload.insert("branch".to_owned(), Value::String(br));
    }
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.hf.push",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn studio_ssh_configure(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    host_id: Option<String>,
    hostname: Option<String>,
    port: Option<u16>,
    username: Option<String>,
    remote_work_dir: Option<String>,
    remote_python: Option<String>,
    host_key_policy: Option<String>,
    known_hosts_path: Option<String>,
    connect_timeout_s: Option<u16>,
    set_as_default_mode: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(v) = host_id {
        payload.insert("host_id".to_owned(), Value::String(v));
    }
    if let Some(v) = hostname {
        payload.insert("hostname".to_owned(), Value::String(v));
    }
    if let Some(p) = port {
        payload.insert("port".to_owned(), Value::String(p.to_string()));
    }
    if let Some(v) = username {
        payload.insert("username".to_owned(), Value::String(v));
    }
    if let Some(v) = remote_work_dir {
        payload.insert("remote_work_dir".to_owned(), Value::String(v));
    }
    if let Some(v) = remote_python {
        payload.insert("remote_python".to_owned(), Value::String(v));
    }
    if let Some(v) = host_key_policy {
        payload.insert("host_key_policy".to_owned(), Value::String(v));
    }
    if let Some(v) = known_hosts_path {
        payload.insert("known_hosts_path".to_owned(), Value::String(v));
    }
    if let Some(t) = connect_timeout_s {
        payload.insert("connect_timeout_s".to_owned(), Value::String(t.to_string()));
    }
    if let Some(def) = set_as_default_mode {
        payload.insert(
            "set_as_default_mode".to_owned(),
            Value::String(if def { "true" } else { "false" }.to_owned()),
        );
    }
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.ssh.configure",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn studio_kaggle_configure(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    username: Option<String>,
    default_spec: Option<String>,
    dataset_slug: Option<String>,
    kernel_slug: Option<String>,
    enable_internet: Option<bool>,
    max_wall_clock_seconds: Option<u32>,
    poll_interval_seconds: Option<u16>,
    set_as_default_mode: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(v) = username {
        payload.insert("username".to_owned(), Value::String(v));
    }
    if let Some(v) = default_spec {
        payload.insert("default_spec".to_owned(), Value::String(v));
    }
    if let Some(v) = dataset_slug {
        payload.insert("dataset_slug".to_owned(), Value::String(v));
    }
    if let Some(v) = kernel_slug {
        payload.insert("kernel_slug".to_owned(), Value::String(v));
    }
    if let Some(b) = enable_internet {
        payload.insert(
            "enable_internet".to_owned(),
            Value::String(if b { "true" } else { "false" }.to_owned()),
        );
    }
    if let Some(v) = max_wall_clock_seconds {
        payload.insert("max_wall_clock_seconds".to_owned(), Value::String(v.to_string()));
    }
    if let Some(v) = poll_interval_seconds {
        payload.insert("poll_interval_seconds".to_owned(), Value::String(v.to_string()));
    }
    if let Some(def) = set_as_default_mode {
        payload.insert(
            "set_as_default_mode".to_owned(),
            Value::String(if def { "true" } else { "false" }.to_owned()),
        );
    }
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.kaggle.configure",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_kaggle_probe(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
) -> Result<Value, DesktopDiagnostic> {
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.kaggle.probe",
        Value::Object(serde_json::Map::new()),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_kaggle_poll_run(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    run_id: String,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("run_id".to_owned(), Value::String(run_id));
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.kaggle.poll_run",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_kaggle_reattach_run(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    run_id: String,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    payload.insert("run_id".to_owned(), Value::String(run_id));
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.kaggle.reattach_run",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_ssh_probe(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    host_id: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let mut payload = serde_json::Map::new();
    if let Some(v) = host_id.filter(|s| !s.trim().is_empty()) {
        payload.insert("host_id".to_owned(), Value::String(v));
    }
    workspace_request_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.ssh.probe",
        Value::Object(payload),
        URL_INSPECT_TIMEOUT,
    )
    .await
}

#[tauri::command]
pub(super) async fn sidecar_labs_pro_rpc(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    method: String,
    payload: Option<Value>,
) -> Result<Value, DesktopDiagnostic> {
    let static_method: &'static str = match method.as_str() {
        "labs.list" => "labs.list",
        "labs.invoke" => "labs.invoke",
        "pro.multiworker.status" => "pro.multiworker.status",
        "pro.sandbox.policy_get" => "pro.sandbox.policy_get",
        "pro.sandbox.audit_list" => "pro.sandbox.audit_list",
        "pro.sandbox.exec" => "pro.sandbox.exec",
        "benchmark.settings_finder" => "benchmark.settings_finder",
        "benchmark.quant_plan" => "benchmark.quant_plan",
        "benchmark.mlx_eval" => "benchmark.mlx_eval",
        "benchmark.moe_cache_eval" => "benchmark.moe_cache_eval",
        "benchmark.pareto_eval" => "benchmark.pareto_eval",
        "benchmark.lora_merge" => "benchmark.lora_merge",
        _ => return Err(DesktopDiagnostic::new("DF619")),
    };
    let mut map = match payload {
        Some(Value::Object(obj)) => obj,
        Some(Value::Null) | None => serde_json::Map::new(),
        _ => return Err(DesktopDiagnostic::new("DF618")),
    };
    let needs_workspace = matches!(
        static_method,
        "pro.multiworker.status"
            | "pro.sandbox.policy_get"
            | "pro.sandbox.audit_list"
            | "pro.sandbox.exec"
    );
    if !map.contains_key("workspace") {
        if let Ok(ws) = checked_workspace_path(&preferences) {
            map.insert("workspace".to_owned(), serde_json::json!(ws));
        } else if needs_workspace {
            return Err(DesktopDiagnostic::new("DF003"));
        }
    }
    call_sidecar_with_timeout_async(
        app,
        Arc::clone(state.inner()),
        static_method,
        Value::Object(map),
        WEIGHTS_OP_TIMEOUT,
    )
    .await
}
