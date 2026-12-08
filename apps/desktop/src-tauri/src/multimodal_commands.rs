use super::{
    insert_pro_training_config, studio_optional_payload, workspace_data_request_async,
    workspace_long_request_async, Bridge, DesktopDiagnostic, WorkspacePreference,
};
use serde_json::{Map, Value};
use std::sync::{Arc, Mutex};
use tauri::{Emitter, State};

#[tauri::command]
pub(super) async fn studio_bundles_list(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    modality: Option<String>,
    limit: Option<u64>,
) -> Result<Value, DesktopDiagnostic> {
    let payload = studio_optional_payload([
        ("modality", modality),
        ("limit", limit.map(|value| value.to_string())),
    ]);
    workspace_data_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.bundles.list",
        Value::Object(payload),
    )
    .await
}

fn bundle_get_payload(
    bundle_id: String,
    verify: Option<bool>,
    preview_asset_digest: Option<String>,
    preview_max_bytes: Option<u64>,
    include_waveform: Option<bool>,
    waveform_bins: Option<u64>,
    include_held_out_samples: Option<bool>,
) -> Map<String, Value> {
    studio_optional_payload([
        ("bundle_id", Some(bundle_id)),
        ("verify", verify.map(|value| value.to_string())),
        ("preview_asset_digest", preview_asset_digest),
        (
            "preview_max_bytes",
            preview_max_bytes.map(|value| value.to_string()),
        ),
        (
            "include_waveform",
            include_waveform.map(|value| value.to_string()),
        ),
        (
            "waveform_bins",
            waveform_bins.map(|value| value.to_string()),
        ),
        (
            "include_held_out_samples",
            include_held_out_samples.map(|value| value.to_string()),
        ),
    ])
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn studio_bundles_get(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    bundle_id: String,
    verify: Option<bool>,
    preview_asset_digest: Option<String>,
    preview_max_bytes: Option<u64>,
    include_waveform: Option<bool>,
    waveform_bins: Option<u64>,
    include_held_out_samples: Option<bool>,
) -> Result<Value, DesktopDiagnostic> {
    let payload = bundle_get_payload(
        bundle_id,
        verify,
        preview_asset_digest,
        preview_max_bytes,
        include_waveform,
        waveform_bins,
        include_held_out_samples,
    );
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.bundles.get",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn studio_bundles_register_asset(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    source_path: String,
    media_type: String,
    metadata: Option<Map<String, Value>>,
    rights: Option<Map<String, Value>>,
    parent_digest: Option<String>,
    transform_fingerprint: Option<String>,
) -> Result<Value, DesktopDiagnostic> {
    let payload = studio_optional_payload([
        ("source_path", Some(source_path)),
        ("media_type", Some(media_type)),
        (
            "metadata",
            metadata.map(|value| Value::Object(value).to_string()),
        ),
        (
            "rights",
            rights.map(|value| Value::Object(value).to_string()),
        ),
        ("parent_digest", parent_digest),
        ("transform_fingerprint", transform_fingerprint),
    ]);
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.bundles.register_asset",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
pub(super) async fn studio_bundles_build(
    app: tauri::AppHandle,
    state: State<'_, Arc<Mutex<Bridge>>>,
    preferences: State<'_, Arc<Mutex<WorkspacePreference>>>,
    modality: String,
    samples: Vec<Map<String, Value>>,
    shard_size: Option<u64>,
) -> Result<Value, DesktopDiagnostic> {
    let payload = studio_optional_payload([
        ("modality", Some(modality)),
        ("samples", Some(serde_json::json!(samples).to_string())),
        ("shard_size", shard_size.map(|value| value.to_string())),
    ]);
    workspace_long_request_async(
        app,
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.bundles.build",
        Value::Object(payload),
    )
    .await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(super) async fn studio_vlm_finetune_launch(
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
    max_seq_length: Option<u64>,
    min_pixels: Option<u64>,
    max_pixels: Option<u64>,
    load_in_4bit: Option<bool>,
    model_revision: Option<String>,
    execution_mode: Option<String>,
    runtime_spec: Option<String>,
    allow_unsloth_lgpl: Option<bool>,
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
        (
            "learning_rate",
            learning_rate.map(|value| value.to_string()),
        ),
        ("batch_size", batch_size.map(|value| value.to_string())),
        (
            "max_seq_length",
            max_seq_length.map(|value| value.to_string()),
        ),
        ("min_pixels", min_pixels.map(|value| value.to_string())),
        ("max_pixels", max_pixels.map(|value| value.to_string())),
        ("load_in_4bit", load_in_4bit.map(|value| value.to_string())),
        ("model_revision", model_revision),
        ("execution_mode", execution_mode),
        ("runtime_spec", runtime_spec),
        (
            "allow_unsloth_lgpl",
            allow_unsloth_lgpl.map(|value| value.to_string()),
        ),
        ("async_mode", async_mode.map(|value| value.to_string())),
    ]);
    insert_pro_training_config(&mut payload, pro_config)?;
    let result = workspace_long_request_async(
        app.clone(),
        Arc::clone(state.inner()),
        Arc::clone(preferences.inner()),
        "studio.vlm.finetune.launch",
        Value::Object(payload),
    )
    .await?;
    let _ = app.emit(
        "dataforge:studio-runs-changed",
        serde_json::json!({ "kind": "launch" }),
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn bundle_get_omits_unset_preview_parameters() {
        let payload = bundle_get_payload("mmb-1".into(), None, None, None, None, None, None);
        assert_eq!(Value::Object(payload), json!({ "bundle_id": "mmb-1" }));
    }

    #[test]
    fn bundle_get_serializes_preview_parameters_as_sidecar_strings() {
        let digest = format!("sha256:{}", "a".repeat(64));
        let payload = bundle_get_payload(
            "mmb-1".into(),
            Some(true),
            Some(digest.clone()),
            Some(262_144),
            Some(false),
            Some(512),
            Some(true),
        );
        assert_eq!(
            Value::Object(payload),
            json!({
                "bundle_id": "mmb-1",
                "verify": "true",
                "preview_asset_digest": digest,
                "preview_max_bytes": "262144",
                "include_waveform": "false",
                "waveform_bins": "512",
                "include_held_out_samples": "true",
            })
        );
    }
}
