use super::{
    flag_value, is_json_or_stdin, is_valid_route, maybe_inject_workspace, parse_bool_str,
    parse_json_arg, resolve_abs_path_str, CliGlobalOpts, DispatchPlan, WaitKind,
};
use serde_json::{Map, Value};

fn build_sidecar_cli_args(
    cmd: &str,
    args: &[String],
    opts: &CliGlobalOpts,
    accepts_workspace: bool,
) -> Vec<String> {
    let mut full = Vec::with_capacity(args.len() + 4);
    full.push(cmd.to_owned());
    full.extend(args.iter().cloned());
    let has_help = args.iter().any(|a| matches!(a.as_str(), "-h" | "--help"));
    if !has_help {
        if accepts_workspace {
            let has_ws = args.iter().any(|a| {
                a == "--workspace" || a == "--ws" || a.starts_with("--workspace=") || a.starts_with("--ws=")
            });
            if !has_ws {
                if let Some(ws) = opts.workspace.as_deref().filter(|s| !s.trim().is_empty()) {
                    full.push("--workspace".to_owned());
                    full.push(ws.to_owned());
                }
            }
        }
        if (opts.json_output || opts.compact) && !args.iter().any(|a| a == "--json" || a == "-j") {
            let has_subcommand = !matches!(cmd, "behavior" | "research-map" | "sandbox") || args.iter().any(|a| !a.starts_with('-'));
            if has_subcommand {
                full.push("--json".to_owned());
            }
        }
    }
    full
}

fn build_steering_compare_payload(rest_args: &[String]) -> Result<Value, String> {
    if is_json_or_stdin(rest_args.first()) || rest_args.is_empty() {
        return parse_json_arg(rest_args.first().map(String::as_str));
    }
    let mut obj = Map::new();
    if let Some(v) = flag_value(rest_args, "--vector") {
        obj.insert("vector_id".to_owned(), Value::String(v));
    }
    if let Some(p) = flag_value(rest_args, "--prompt") {
        obj.insert("prompt".to_owned(), Value::String(p));
    }
    if let Some(ps) = flag_value(rest_args, "--prompts") {
        obj.insert("prompts".to_owned(), Value::String(ps));
    }
    if let Some(a) = flag_value(rest_args, "--alpha") {
        obj.insert("alpha".to_owned(), Value::String(a));
    }
    if let Some(b) = flag_value(rest_args, "--bake-mode") {
        obj.insert("bake_mode".to_owned(), Value::String(b));
    }
    if let Some(m) = flag_value(rest_args, "--mode") {
        obj.insert("execution_mode".to_owned(), Value::String(m));
    }
    Ok(Value::Object(obj))
}

pub(super) fn build_command_dispatch(
    cmd: &str,
    args: &[String],
    opts: &CliGlobalOpts,
) -> Result<DispatchPlan, String> {
    let mut plan = match cmd {
        "ping" | "status" | "st" => {
            if opts.headless {
                DispatchPlan::Rpc {
                    method: "health.ping".to_owned(),
                    payload: serde_json::json!({}),
                }
            } else {
                DispatchPlan::LiveOp {
                    op: "live.status".to_owned(),
                    payload: serde_json::json!({}),
                }
            }
        }
        "ws" | "workspace" => {
            let sub = args.first().map(String::as_str).unwrap_or("check");
            match sub {
                "open" | "init" => {
                    let raw_dir = args
                        .get(1)
                        .map(String::as_str)
                        .or(opts.workspace.as_deref())
                        .ok_or_else(|| "usage: dataforge ws open <dir> [--init]".to_owned())?;
                    if sub == "init" && opts.headless {
                        DispatchPlan::Rpc {
                            method: "workspace.init".to_owned(),
                            payload: serde_json::json!({
                                "workspace": resolve_abs_path_str(raw_dir),
                            }),
                        }
                    } else {
                        let init = sub == "init" || args.iter().any(|a| a == "--init");
                        DispatchPlan::LiveOp {
                            op: "live.workspace.open".to_owned(),
                            payload: serde_json::json!({
                                "workspace": resolve_abs_path_str(raw_dir),
                                "init": init,
                                "actor": opts.actor,
                            }),
                        }
                    }
                }
                "check" => {
                    let ws = args
                        .get(1)
                        .map(|p| resolve_abs_path_str(p))
                        .or_else(|| opts.workspace.clone());
                    DispatchPlan::Rpc {
                        method: "workspace.check".to_owned(),
                        payload: match ws {
                            Some(p) => serde_json::json!({ "workspace": p }),
                            None => serde_json::json!({}),
                        },
                    }
                }
                _ => return Err(format!("unknown ws subcommand: {sub}")),
            }
        }
        "go" => {
            let route = args
                .first()
                .ok_or_else(|| "usage: dataforge go <route> [--query k=v] [--split <route|off>]".to_owned())?;
            if !is_valid_route(route) {
                return Err(format!("unknown route '{route}'. Run `dataforge schema` to see routes."));
            }
            let query = flag_value(&args[1..], "--query");
            let split = flag_value(&args[1..], "--split");
            let mut payload = serde_json::json!({
                "route": route,
                "actor": opts.actor,
            });
            if let Some(q) = query {
                payload["query"] = Value::String(q);
            }
            if let Some(s) = split {
                payload["split"] = Value::String(s);
            }
            DispatchPlan::LiveOp {
                op: "live.ui.navigate".to_owned(),
                payload,
            }
        }
        "ui" => {
            let sub = args.first().map(String::as_str).unwrap_or("state");
            match sub {
                "state" => DispatchPlan::LiveOp {
                    op: "live.ui.state".to_owned(),
                    payload: serde_json::json!({}),
                },
                "go" => return build_command_dispatch("go", &args[1..], opts),
                "split" => {
                    let target = args
                        .get(1)
                        .ok_or_else(|| "usage: dataforge ui split <route|off>".to_owned())?;
                    DispatchPlan::LiveOp {
                        op: "live.ui.navigate".to_owned(),
                        payload: serde_json::json!({
                            "split": target,
                            "actor": opts.actor,
                        }),
                    }
                }
                "follow" => {
                    let state = args
                        .get(1)
                        .ok_or_else(|| "usage: dataforge ui follow <on|off>".to_owned())?;
                    let enabled = match state.as_str() {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => return Err("usage: dataforge ui follow <on|off>".to_owned()),
                    };
                    DispatchPlan::LiveOp {
                        op: "live.ui.follow".to_owned(),
                        payload: serde_json::json!({
                            "enabled": enabled,
                            "actor": opts.actor,
                        }),
                    }
                }
                "toast" => {
                    let title = args
                        .get(1)
                        .ok_or_else(|| "usage: dataforge ui toast <title> [--kind info|success|warning|error] [--detail ...]".to_owned())?;
                    let kind = flag_value(&args[2..], "--kind").unwrap_or_else(|| "info".to_owned());
                    let detail = flag_value(&args[2..], "--detail");
                    let mut p = serde_json::json!({
                        "title": title,
                        "kind": kind,
                        "actor": opts.actor,
                    });
                    if let Some(d) = detail {
                        p["detail"] = Value::String(d);
                    }
                    DispatchPlan::LiveOp {
                        op: "live.ui.toast".to_owned(),
                        payload: p,
                    }
                }
                _ => return Err(format!("unknown ui subcommand: {sub}")),
            }
        }
        "gpu" => {
            let power = args.first().map(String::as_str).unwrap_or("toggle");
            if !matches!(power, "on" | "off" | "toggle") {
                return Err("usage: dataforge gpu <on|off|toggle> [--target <key>]".to_owned());
            }
            let target = flag_value(&args[1..], "--target");
            let mut payload = serde_json::json!({
                "power": power,
                "follow": !opts.no_follow,
                "actor": opts.actor,
            });
            if let Some(t) = target {
                payload["target"] = Value::String(t);
            }
            DispatchPlan::LiveOp {
                op: "live.ui.gpu".to_owned(),
                payload,
            }
        }
        "src" | "source" => {
            let sub = args.first().map(String::as_str).unwrap_or("");
            match sub {
                "ingest" => {
                    let file = args
                        .get(1)
                        .ok_or_else(|| "usage: dataforge src ingest <file_path>".to_owned())?;
                    DispatchPlan::Rpc {
                        method: "source.ingest_file".to_owned(),
                        payload: serde_json::json!({ "source": resolve_abs_path_str(file) }),
                    }
                }
                "url-inspect" => {
                    let url = args
                        .get(1)
                        .ok_or_else(|| "usage: dataforge src url-inspect <url>".to_owned())?;
                    DispatchPlan::Rpc {
                        method: "source.url.inspect".to_owned(),
                        payload: serde_json::json!({ "url": url }),
                    }
                }
                "url-ingest" => {
                    let url = args
                        .get(1)
                        .ok_or_else(|| "usage: dataforge src url-ingest <url>".to_owned())?;
                    DispatchPlan::Rpc {
                        method: "source.url.ingest".to_owned(),
                        payload: serde_json::json!({ "url": url }),
                    }
                }
                "profiles" => {
                    let suffix = args.get(1).cloned().unwrap_or_else(|| ".txt".to_owned());
                    DispatchPlan::Rpc {
                        method: "profile.list".to_owned(),
                        payload: serde_json::json!({ "suffix": suffix }),
                    }
                }
                _ => return Err("usage: dataforge src <ingest|url-inspect|url-ingest|profiles> ...".to_owned()),
            }
        }
        "job" | "jobs" => {
            let sub = args.first().map(String::as_str).unwrap_or("ls");
            match sub {
                "ls" | "list" => DispatchPlan::Rpc {
                    method: "job.list_recent".to_owned(),
                    payload: serde_json::json!({}),
                },
                "submit" => {
                    let mat = args.get(1).ok_or("usage: dataforge job submit <materialization_id> <profile>")?;
                    let profile = args.get(2).ok_or("usage: dataforge job submit <materialization_id> <profile>")?;
                    DispatchPlan::Rpc {
                        method: "job.submit".to_owned(),
                        payload: serde_json::json!({ "materialization_id": mat, "profile": profile }),
                    }
                }
                "status" | "cancel" | "resume" | "retry" => {
                    let job_id = args.get(1).ok_or_else(|| format!("usage: dataforge job {sub} <job_id>"))?;
                    DispatchPlan::Rpc {
                        method: format!("job.{sub}"),
                        payload: serde_json::json!({ "job_id": job_id }),
                    }
                }
                "wait" => {
                    let job_id = args
                        .get(1)
                        .ok_or_else(|| "usage: dataforge job wait <job_id> [--interval-ms N] [--timeout S]".to_owned())?;
                    DispatchPlan::Wait {
                        kind: WaitKind::Job,
                        id: job_id.clone(),
                    }
                }
                _ => return Err(format!("unknown job subcommand: {sub}")),
            }
        }
        "ds" | "dataset" => {
            let sub = args.first().map(String::as_str).unwrap_or("ls");
            match sub {
                "ls" | "list" => {
                    let mut p = serde_json::json!({});
                    if let Some(limit) = flag_value(&args[1..], "--limit").or_else(|| opts.limit.map(|n| n.to_string())) {
                        p["limit"] = Value::String(limit);
                    }
                    if let Some(cursor) = flag_value(&args[1..], "--cursor") {
                        p["cursor"] = Value::String(cursor);
                    }
                    DispatchPlan::Rpc {
                        method: "dataset.list".to_owned(),
                        payload: p,
                    }
                }
                "search" => {
                    let q = args.get(1).ok_or("usage: dataforge ds search <query>")?;
                    let mut p = serde_json::json!({ "query": q });
                    if let Some(limit) = flag_value(&args[2..], "--limit").or_else(|| opts.limit.map(|n| n.to_string())) {
                        p["limit"] = Value::String(limit);
                    }
                    DispatchPlan::Rpc {
                        method: "dataset.search_names".to_owned(),
                        payload: p,
                    }
                }
                "get" => {
                    let id = args.get(1).ok_or("usage: dataforge ds get <manifest_artifact_id>")?;
                    DispatchPlan::Rpc {
                        method: "dataset.get".to_owned(),
                        payload: serde_json::json!({ "manifest_artifact_id": id }),
                    }
                }
                "rename" => {
                    let id = args.get(1).ok_or("usage: dataforge ds rename <manifest_artifact_id> <display_name>")?;
                    let name = args.get(2).ok_or("usage: dataforge ds rename <manifest_artifact_id> <display_name>")?;
                    DispatchPlan::Rpc {
                        method: "dataset.rename".to_owned(),
                        payload: serde_json::json!({ "manifest_artifact_id": id, "display_name": name }),
                    }
                }
                "page" => {
                    let id = args.get(1).ok_or("usage: dataforge ds page <manifest_artifact_id> [--split train] [--limit 20]")?;
                    let mut p = serde_json::json!({ "manifest_artifact_id": id });
                    if let Some(split) = flag_value(&args[2..], "--split") {
                        p["split"] = Value::String(split);
                    }
                    if let Some(limit) = flag_value(&args[2..], "--limit").or_else(|| opts.limit.map(|n| n.to_string())) {
                        p["limit"] = Value::String(limit);
                    }
                    if let Some(cursor) = flag_value(&args[2..], "--cursor") {
                        p["cursor"] = Value::String(cursor);
                    }
                    DispatchPlan::Rpc {
                        method: "dataset.page".to_owned(),
                        payload: p,
                    }
                }
                _ => return Err(format!("unknown dataset subcommand: {sub}")),
            }
        }
        "rev" | "review" => {
            let sub = args.first().map(String::as_str).unwrap_or("ls");
            match sub {
                "ls" | "list" => {
                    let mut p = serde_json::json!({});
                    if let Some(state) = flag_value(&args[1..], "--state") {
                        p["state"] = Value::String(state);
                    }
                    if let Some(limit) = flag_value(&args[1..], "--limit").or_else(|| opts.limit.map(|n| n.to_string())) {
                        p["limit"] = Value::String(limit);
                    }
                    if let Some(cursor) = flag_value(&args[1..], "--cursor") {
                        p["cursor"] = Value::String(cursor);
                    }
                    DispatchPlan::Rpc {
                        method: "review.list".to_owned(),
                        payload: p,
                    }
                }
                "get" => {
                    let id = args.get(1).ok_or("usage: dataforge rev get <review_id>")?;
                    DispatchPlan::Rpc {
                        method: "review.get".to_owned(),
                        payload: serde_json::json!({ "review_id": id }),
                    }
                }
                "accept" => {
                    let id = args.get(1).ok_or("usage: dataforge rev accept <review_id> <expected_version>")?;
                    let ver = args.get(2).ok_or("usage: dataforge rev accept <review_id> <expected_version>")?;
                    DispatchPlan::Rpc {
                        method: "review.accept".to_owned(),
                        payload: serde_json::json!({ "review_id": id, "expected_version": ver }),
                    }
                }
                "reject" => {
                    let id = args.get(1).ok_or("usage: dataforge rev reject <review_id> <expected_version> [--reason CODE]")?;
                    let ver = args.get(2).ok_or("usage: dataforge rev reject <review_id> <expected_version> [--reason CODE]")?;
                    let reason = flag_value(&args[3..], "--reason").unwrap_or_else(|| "NOT_USABLE".to_owned());
                    DispatchPlan::Rpc {
                        method: "review.reject".to_owned(),
                        payload: serde_json::json!({
                            "review_id": id,
                            "expected_version": ver,
                            "reason_code": reason,
                        }),
                    }
                }
                "edit" => {
                    let id = args.get(1).ok_or("usage: dataforge rev edit <review_id> <expected_version> <new_input>")?;
                    let ver = args.get(2).ok_or("usage: dataforge rev edit <review_id> <expected_version> <new_input>")?;
                    let input = args.get(3).ok_or("usage: dataforge rev edit <review_id> <expected_version> <new_input>")?;
                    DispatchPlan::Rpc {
                        method: "review.edit".to_owned(),
                        payload: serde_json::json!({
                            "review_id": id,
                            "expected_version": ver,
                            "input": input,
                        }),
                    }
                }
                _ => return Err(format!("unknown review subcommand: {sub}")),
            }
        }
        "find" | "search" => {
            let manifest = args.first().ok_or("usage: dataforge find <manifest_id> <content_hash> <query>")?;
            let hash = args.get(1).ok_or("usage: dataforge find <manifest_id> <content_hash> <query>")?;
            let q = args.get(2).ok_or("usage: dataforge find <manifest_id> <content_hash> <query>")?;
            let mut p = serde_json::json!({
                "manifest_artifact_id": manifest,
                "manifest_content_hash": hash,
                "query": q,
            });
            if let Some(limit) = flag_value(&args[3..], "--limit").or_else(|| opts.limit.map(|n| n.to_string())) {
                p["limit"] = Value::String(limit);
            }
            DispatchPlan::Rpc {
                method: "search.query".to_owned(),
                payload: p,
            }
        }
        "exp" | "export" => {
            let sub = args.first().map(String::as_str).unwrap_or("");
            match sub {
                "prepare" => {
                    let manifest = args.get(1).ok_or("usage: dataforge exp prepare <manifest_id> <content_hash>")?;
                    let hash = args.get(2).ok_or("usage: dataforge exp prepare <manifest_id> <content_hash>")?;
                    DispatchPlan::Rpc {
                        method: "export.prepare".to_owned(),
                        payload: serde_json::json!({ "manifest_artifact_id": manifest, "manifest_content_hash": hash }),
                    }
                }
                "run" => {
                    let manifest = args.get(1).ok_or("usage: dataforge exp run <manifest_id> <content_hash> <dest_dir>")?;
                    let hash = args.get(2).ok_or("usage: dataforge exp run <manifest_id> <content_hash> <dest_dir>")?;
                    let dest = args.get(3).ok_or("usage: dataforge exp run <manifest_id> <content_hash> <dest_dir>")?;
                    DispatchPlan::Rpc {
                        method: "export.run".to_owned(),
                        payload: serde_json::json!({
                            "manifest_artifact_id": manifest,
                            "manifest_content_hash": hash,
                            "destination_root": resolve_abs_path_str(dest),
                        }),
                    }
                }
                _ => return Err("usage: dataforge exp <prepare|run> <manifest_id> <content_hash> [dest_dir]".to_owned()),
            }
        }
        "studio" | "s" => {
            let sub = args.first().map(String::as_str).unwrap_or("overview");
            match sub {
                "overview" => DispatchPlan::Rpc { method: "studio.overview".to_owned(), payload: serde_json::json!({}) },
                "local" => DispatchPlan::Rpc { method: "studio.local.probe".to_owned(), payload: serde_json::json!({}) },
                "colab" => DispatchPlan::Rpc { method: "studio.colab.status".to_owned(), payload: serde_json::json!({}) },
                "specs" => DispatchPlan::Rpc { method: "studio.colab.specs".to_owned(), payload: serde_json::json!({}) },
                "runs" => DispatchPlan::Rpc { method: "studio.runs.list".to_owned(), payload: serde_json::json!({}) },
                "cancel" => {
                    let run_id = args.get(1).ok_or("usage: dataforge studio cancel <run_id>")?;
                    DispatchPlan::Rpc { method: "studio.runs.cancel".to_owned(), payload: serde_json::json!({ "run_id": run_id }) }
                }
                "pairs" => {
                    let trait_name = args.get(1).cloned().unwrap_or_default();
                    DispatchPlan::Rpc { method: "studio.pairs.list".to_owned(), payload: serde_json::json!({ "trait": trait_name }) }
                }
                "pairs-add" => {
                    let trait_name = flag_value(&args[1..], "--trait").ok_or("--trait required")?;
                    let prompt = flag_value(&args[1..], "--prompt").ok_or("--prompt required")?;
                    let pos = flag_value(&args[1..], "--pos").ok_or("--pos required")?;
                    let neg = flag_value(&args[1..], "--neg").ok_or("--neg required")?;
                    DispatchPlan::Rpc {
                        method: "studio.pairs.add".to_owned(),
                        payload: serde_json::json!({
                            "trait": trait_name,
                            "prompt": prompt,
                            "positive_response": pos,
                            "negative_response": neg,
                        }),
                    }
                }
                "pairs-del" => {
                    let pair_id = args.get(1).ok_or("usage: dataforge studio pairs-del <pair_id>")?;
                    DispatchPlan::Rpc { method: "studio.pairs.delete".to_owned(), payload: serde_json::json!({ "pair_id": pair_id }) }
                }
                "pairs-from-ds" => {
                    let manifest_id = args.get(1).ok_or("usage: dataforge studio pairs-from-ds <manifest_id> [--trait T]")?;
                    let trait_name = flag_value(&args[2..], "--trait").unwrap_or_else(|| "preferred_style".to_owned());
                    DispatchPlan::Rpc {
                        method: "studio.pairs.from_dataset".to_owned(),
                        payload: serde_json::json!({ "manifest_artifact_id": manifest_id, "trait": trait_name }),
                    }
                }
                "ft" | "finetune" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--model") {
                            obj.insert("base_model".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--manifest") {
                            obj.insert("manifest_artifact_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--epochs") {
                            obj.insert("epochs".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--lora-r") {
                            obj.insert("lora_r".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--lr")
                            .or_else(|| flag_value(rest, "--learning-rate"))
                        {
                            obj.insert("learning_rate".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--spec")
                            .or_else(|| flag_value(rest, "--runtime-spec"))
                        {
                            obj.insert("runtime_spec".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--mode")
                            .or_else(|| flag_value(rest, "--execution-mode"))
                        {
                            obj.insert("execution_mode".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--vaccine")
                            .or_else(|| flag_value(rest, "--vaccine-vector-id"))
                        {
                            obj.insert("vaccine_vector_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--lisa-layers") {
                            obj.insert("lisa_layers".to_owned(), Value::String(v));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.finetune.launch".to_owned(),
                        payload,
                    }
                }
                "extract" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--model") {
                            obj.insert("base_model".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--trait") {
                            obj.insert("trait".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--layer-fraction") {
                            obj.insert("layer_fraction".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--spec")
                            .or_else(|| flag_value(rest, "--runtime-spec"))
                        {
                            obj.insert("runtime_spec".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--mode")
                            .or_else(|| flag_value(rest, "--execution-mode"))
                        {
                            obj.insert("execution_mode".to_owned(), Value::String(v));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.steering.extract".to_owned(),
                        payload,
                    }
                }
                "steer" | "compare" => DispatchPlan::Rpc {
                    method: "studio.steering.compare".to_owned(),
                    payload: build_steering_compare_payload(&args[1..])?,
                },
                "wait" => {
                    let run_id = args
                        .get(1)
                        .ok_or("usage: dataforge studio wait <run_id> [--interval-ms N] [--timeout S]")?;
                    DispatchPlan::Wait {
                        kind: WaitKind::StudioRun,
                        id: run_id.clone(),
                    }
                }
                "colab-config" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--client-id") {
                            obj.insert("client_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--spec") {
                            obj.insert("default_spec".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--mode") {
                            obj.insert("execution_mode".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--local-device") {
                            obj.insert("local_device".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--local-python") {
                            obj.insert("local_python".to_owned(), Value::String(resolve_abs_path_str(&v)));
                        }
                        if let Some(v) = flag_value(rest, "--idle-timeout") {
                            obj.insert("idle_timeout_minutes".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--gpu-fallback") {
                            let b = parse_bool_str(&v, "usage: --gpu-fallback <on|off|true|false>")?;
                            obj.insert("allow_gpu_fallback".to_owned(), Value::Bool(b));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.colab.configure".to_owned(),
                        payload,
                    }
                }
                "colab-login" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--client-id") {
                            obj.insert("client_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--client-id-file") {
                            obj.insert("client_id_file".to_owned(), Value::String(resolve_abs_path_str(&v)));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.colab.login".to_owned(),
                        payload,
                    }
                }
                "pairs-import" => {
                    let src = args
                        .get(1)
                        .ok_or("usage: dataforge studio pairs-import <jsonl_path> [--name LABEL]")?;
                    let mut obj = Map::new();
                    obj.insert("source".to_owned(), Value::String(resolve_abs_path_str(src)));
                    if let Some(name) = flag_value(&args[2..], "--name") {
                        obj.insert("display_name".to_owned(), Value::String(name));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.dataset.import_pairs".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "compare-adapter" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--run") {
                            obj.insert("run_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--prompt") {
                            obj.insert("prompt".to_owned(), Value::String(v));
                        }
                        if let Some(ps) = flag_value(rest, "--prompts") {
                            obj.insert("prompts".to_owned(), Value::String(ps));
                        }
                        if let Some(v) = flag_value(rest, "--mode") {
                            obj.insert("execution_mode".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--spec") {
                            obj.insert("runtime_spec".to_owned(), Value::String(v));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.adapter.compare".to_owned(),
                        payload,
                    }
                }
                "export" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--run") {
                            obj.insert("run_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--vector") {
                            obj.insert("vector_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--format") {
                            obj.insert("export_format".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--bake-mode") {
                            obj.insert("bake_mode".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--alpha") {
                            obj.insert("alpha".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--name") {
                            obj.insert("output_name".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--mode") {
                            obj.insert("execution_mode".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--spec") {
                            obj.insert("runtime_spec".to_owned(), Value::String(v));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.model.export".to_owned(),
                        payload,
                    }
                }
                "weights-edit" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--name") {
                            obj.insert("output_name".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--run") {
                            obj.insert("run_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--path") {
                            obj.insert("path".to_owned(), Value::String(resolve_abs_path_str(&v)));
                        }
                        if let Some(v) = flag_value(rest, "--scale") {
                            obj.insert("global_scale".to_owned(), Value::String(v));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.weights.edit".to_owned(),
                        payload,
                    }
                }
                "bake" | "stream-bake" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--source") {
                            obj.insert("source_path".to_owned(), Value::String(resolve_abs_path_str(&v)));
                        }
                        if let Some(v) = flag_value(rest, "--vector") {
                            obj.insert("vector_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--mode") {
                            obj.insert("mode".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--alpha") {
                            obj.insert("alpha".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--name") {
                            obj.insert("output_name".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--layer-scale") {
                            obj.insert("layer_scale".to_owned(), Value::String(v));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.weights.stream_bake".to_owned(),
                        payload,
                    }
                }
                "vector-edit" => {
                    let rest = &args[1..];
                    let payload = if is_json_or_stdin(args.get(1)) || rest.is_empty() {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let mut obj = Map::new();
                        if let Some(v) = flag_value(rest, "--vector")
                            .or_else(|| args.get(1).filter(|a| !a.starts_with("--")).cloned())
                        {
                            obj.insert("vector_id".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--scale") {
                            obj.insert("scale".to_owned(), Value::String(v));
                        }
                        if rest.iter().any(|a| a == "--normalize") {
                            obj.insert("normalize".to_owned(), Value::Bool(true));
                        }
                        if let Some(v) = flag_value(rest, "--clamp") {
                            obj.insert("clamp_abs".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--top-k") {
                            obj.insert("keep_top_k".to_owned(), Value::String(v));
                        }
                        if let Some(v) = flag_value(rest, "--name") {
                            obj.insert("new_trait_name".to_owned(), Value::String(v));
                        }
                        Value::Object(obj)
                    };
                    DispatchPlan::Rpc {
                        method: "studio.vector.edit".to_owned(),
                        payload,
                    }
                }
                "weights" => {
                    let target = args.get(1).cloned().unwrap_or_default();
                    let payload = if target.ends_with(".safetensors") || target.ends_with(".zip") || target.contains('/') {
                        serde_json::json!({ "path": resolve_abs_path_str(&target) })
                    } else if !target.is_empty() {
                        serde_json::json!({ "run_id": target })
                    } else {
                        serde_json::json!({})
                    };
                    DispatchPlan::Rpc { method: "studio.weights.inspect".to_owned(), payload }
                }
                "vector" => {
                    let vector_id = args.get(1).ok_or("usage: dataforge studio vector <vector_id>")?;
                    DispatchPlan::Rpc { method: "studio.vector.inspect".to_owned(), payload: serde_json::json!({ "vector_id": vector_id }) }
                }
                "cell" | "exec" => {
                    let rest_args = &args[1..];
                    let code = flag_value(rest_args, "--code")
                        .or_else(|| {
                            args.get(1)
                                .filter(|a| !a.starts_with("--"))
                                .cloned()
                        })
                        .ok_or("usage: dataforge studio cell <code> [--mode local|local_mlx|colab_api|ssh_remote] [--spec gpu_t4] [--timeout 120] [--reset]")?;
                    let mut obj = Map::new();
                    obj.insert("code".to_owned(), Value::String(code));
                    if let Some(m) = flag_value(rest_args, "--mode") {
                        obj.insert("execution_mode".to_owned(), Value::String(m));
                    }
                    if let Some(s) = flag_value(rest_args, "--spec") {
                        obj.insert("runtime_spec".to_owned(), Value::String(s));
                    }
                    if let Some(t) = flag_value(rest_args, "--timeout").or_else(|| opts.timeout_s.map(|n| n.to_string())) {
                        obj.insert("timeout_s".to_owned(), Value::String(t));
                    }
                    if rest_args.iter().any(|a| a == "--reset") {
                        obj.insert("reset_runtime".to_owned(), Value::String("true".to_owned()));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.colab.exec_cell".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "disconnect" | "stop-runtime" => DispatchPlan::Rpc {
                    method: "studio.colab.disconnect".to_owned(),
                    payload: serde_json::json!({}),
                },
                "nb" | "notebook" => {
                    let rest_args = &args[1..];
                    let base_model = flag_value(rest_args, "--model")
                        .or_else(|| {
                            args.get(1)
                                .filter(|a| !a.starts_with("--"))
                                .cloned()
                        })
                        .ok_or("usage: dataforge studio nb --model <BASE_MODEL> [--manifest ID] [--epochs 1] [--lora-r 16] [--lr 0.0002] [--spec gpu_t4]")?;
                    let mut obj = Map::new();
                    obj.insert("base_model".to_owned(), Value::String(base_model));
                    if let Some(m) = flag_value(rest_args, "--manifest") {
                        obj.insert("manifest_artifact_id".to_owned(), Value::String(m));
                    }
                    if let Some(e) = flag_value(rest_args, "--epochs") {
                        obj.insert("epochs".to_owned(), Value::String(e));
                    }
                    if let Some(r) = flag_value(rest_args, "--lora-r") {
                        obj.insert("lora_r".to_owned(), Value::String(r));
                    }
                    if let Some(lr) = flag_value(rest_args, "--lr") {
                        obj.insert("learning_rate".to_owned(), Value::String(lr));
                    }
                    if let Some(s) = flag_value(rest_args, "--spec") {
                        obj.insert("runtime_spec".to_owned(), Value::String(s));
                    }
                    if let Some(c) = flag_value(rest_args, "--code") {
                        obj.insert("scratchpad_code".to_owned(), Value::String(c));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.notebook.export".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "hf-status" => {
                    let rest = &args[1..];
                    let verify = rest.iter().any(|a| a == "--verify");
                    DispatchPlan::Rpc {
                        method: "studio.hf.status".to_owned(),
                        payload: serde_json::json!({
                            "verify": if verify { "true" } else { "false" },
                        }),
                    }
                }
                "hf-auth" => {
                    let action = args
                        .get(1)
                        .ok_or("usage: dataforge studio hf-auth <set|clear|verify> [--token-stdin | --token-env <VAR>]")?
                        .as_str();
                    let rest = if args.len() > 2 { &args[2..] } else { &[] };
                    let mut obj = Map::new();
                    obj.insert("action".to_owned(), Value::String(action.to_owned()));
                    if action == "set" {
                        if rest.iter().any(|a| a == "--token" || a.starts_with("--token=")) {
                            return Err(
                                "Refusing --token on CLI argv (exposes secret in process list/shell history); pass --token-stdin or --token-env <VAR> instead."
                                    .to_owned(),
                            );
                        }
                        let token = if rest.iter().any(|a| a == "--token-stdin") {
                            let mut buf = String::new();
                            std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf)
                                .map_err(|e| format!("failed reading --token-stdin: {e}"))?;
                            buf.trim().to_owned()
                        } else if let Some(var_name) = flag_value(rest, "--token-env") {
                            std::env::var(&var_name).map_err(|_| {
                                format!("environment variable '{var_name}' is not set")
                            })?
                        } else {
                            return Err("usage: dataforge studio hf-auth set (--token-stdin | --token-env <VAR>)".to_owned());
                        };
                        if token.trim().is_empty() {
                            return Err("Hugging Face token cannot be empty".to_owned());
                        }
                        obj.insert("token".to_owned(), Value::String(token.trim().to_owned()));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.hf.auth".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "hf-search" => {
                    let query = args
                        .get(1)
                        .ok_or("usage: dataforge studio hf-search <query> [--kind model|dataset] [--limit N] [--all-formats]")?;
                    let rest = if args.len() > 2 { &args[2..] } else { &[] };
                    let mut obj = Map::new();
                    obj.insert("query".to_owned(), Value::String(query.clone()));
                    if let Some(kind) = flag_value(rest, "--kind") {
                        obj.insert("kind".to_owned(), Value::String(kind));
                    }
                    if let Some(limit) = opts.limit {
                        obj.insert("limit".to_owned(), serde_json::json!(limit));
                    } else if let Some(limit) = flag_value(rest, "--limit") {
                        obj.insert("limit".to_owned(), Value::String(limit));
                    }
                    if rest.iter().any(|a| a == "--all-formats") {
                        obj.insert("safetensors_only".to_owned(), Value::String("false".to_owned()));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.hf.search".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "hf-pull" => {
                    let repo_id = args
                        .get(1)
                        .ok_or("usage: dataforge studio hf-pull <repo_id> --revision <40-char-sha> [--kind model|dataset] [--files f1,f2]")?;
                    let rest = if args.len() > 2 { &args[2..] } else { &[] };
                    let revision = flag_value(rest, "--revision")
                        .ok_or("--revision <40-char-sha> is required for hf-pull")?;
                    let mut obj = Map::new();
                    obj.insert("repo_id".to_owned(), Value::String(repo_id.clone()));
                    obj.insert("revision".to_owned(), Value::String(revision));
                    if let Some(kind) = flag_value(rest, "--kind") {
                        obj.insert("kind".to_owned(), Value::String(kind));
                    }
                    if let Some(files) = flag_value(rest, "--files") {
                        obj.insert("files".to_owned(), Value::String(files));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.hf.pull".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "hf-push" => {
                    let repo_id = args
                        .get(1)
                        .ok_or("usage: dataforge --yes studio hf-push <repo_id> --kind <lora_adapter|steering_vector|gguf|hf_merged> [--run ID] [--vector ID] [--source /abs/path]")?;
                    let rest = if args.len() > 2 { &args[2..] } else { &[] };
                    let kind = flag_value(rest, "--kind")
                        .ok_or("--kind <lora_adapter|steering_vector|gguf|hf_merged> is required")?;
                    let mut obj = Map::new();
                    obj.insert("repo_id".to_owned(), Value::String(repo_id.clone()));
                    obj.insert("artifact_kind".to_owned(), Value::String(kind));
                    obj.insert(
                        "confirmation".to_owned(),
                        Value::String("PUSH_HUGGINGFACE_HUB".to_owned()),
                    );
                    if let Some(run_id) = flag_value(rest, "--run") {
                        obj.insert("run_id".to_owned(), Value::String(run_id));
                    }
                    if let Some(vec_id) = flag_value(rest, "--vector") {
                        obj.insert("vector_id".to_owned(), Value::String(vec_id));
                    }
                    if let Some(src) = flag_value(rest, "--source") {
                        obj.insert("source_path".to_owned(), Value::String(resolve_abs_path_str(&src)));
                    }
                    if rest.iter().any(|a| a == "--public") {
                        obj.insert("private".to_owned(), Value::String("false".to_owned()));
                    } else if rest.iter().any(|a| a == "--private") {
                        obj.insert("private".to_owned(), Value::String("true".to_owned()));
                    }
                    if let Some(lic) = flag_value(rest, "--license") {
                        obj.insert("license".to_owned(), Value::String(lic));
                    }
                    if let Some(msg) = flag_value(rest, "--message") {
                        obj.insert("commit_message".to_owned(), Value::String(msg));
                    }
                    if let Some(branch) = flag_value(rest, "--branch") {
                        obj.insert("branch".to_owned(), Value::String(branch));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.hf.push".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "ssh-config" => {
                    let rest = &args[1..];
                    let mut obj = Map::new();
                    if let Some(v) = flag_value(rest, "--host") {
                        obj.insert("host_id".to_owned(), Value::String(v));
                    }
                    if let Some(v) = flag_value(rest, "--hostname") {
                        obj.insert("hostname".to_owned(), Value::String(v));
                    }
                    if let Some(v) = flag_value(rest, "--port") {
                        obj.insert("port".to_owned(), Value::String(v));
                    }
                    if let Some(v) = flag_value(rest, "--user") {
                        obj.insert("username".to_owned(), Value::String(v));
                    }
                    if let Some(v) = flag_value(rest, "--work-dir") {
                        obj.insert("remote_work_dir".to_owned(), Value::String(v));
                    }
                    if let Some(v) = flag_value(rest, "--python") {
                        obj.insert("remote_python".to_owned(), Value::String(v));
                    }
                    if let Some(v) = flag_value(rest, "--host-key-policy") {
                        obj.insert("host_key_policy".to_owned(), Value::String(v));
                    }
                    if let Some(v) = flag_value(rest, "--known-hosts") {
                        obj.insert("known_hosts_path".to_owned(), Value::String(resolve_abs_path_str(&v)));
                    }
                    if let Some(v) = flag_value(rest, "--connect-timeout").or_else(|| opts.timeout_s.map(|n| n.to_string())) {
                        obj.insert("connect_timeout_s".to_owned(), Value::String(v));
                    }
                    if rest.iter().any(|a| a == "--default") {
                        obj.insert("set_as_default_mode".to_owned(), Value::String("true".to_owned()));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.ssh.configure".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "ssh-probe" => {
                    let rest = &args[1..];
                    let mut obj = Map::new();
                    if let Some(v) = flag_value(rest, "--host") {
                        obj.insert("host_id".to_owned(), Value::String(v));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.ssh.probe".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "kaggle-config" => {
                    let rest = &args[1..];
                    let mut obj = Map::new();
                    for (flag, key) in [
                        ("--username", "username"),
                        ("--spec", "default_spec"),
                        ("--dataset-slug", "dataset_slug"),
                        ("--kernel-slug", "kernel_slug"),
                        ("--internet", "enable_internet"),
                        ("--wall-clock", "max_wall_clock_seconds"),
                        ("--poll-interval", "poll_interval_seconds"),
                    ] {
                        if let Some(v) = flag_value(rest, flag) {
                            obj.insert(key.to_owned(), Value::String(v));
                        }
                    }
                    if rest.iter().any(|a| a == "--default") {
                        obj.insert("set_as_default_mode".to_owned(), Value::String("true".to_owned()));
                    }
                    DispatchPlan::Rpc {
                        method: "studio.kaggle.configure".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "kaggle-probe" => DispatchPlan::Rpc {
                    method: "studio.kaggle.probe".to_owned(),
                    payload: Value::Object(Map::new()),
                },
                "kaggle-poll" => {
                    let run_id = args.get(1).ok_or_else(|| "missing <run_id>".to_owned())?;
                    let mut obj = Map::new();
                    obj.insert("run_id".to_owned(), Value::String(run_id.clone()));
                    DispatchPlan::Rpc {
                        method: "studio.kaggle.poll_run".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "kaggle-reattach" => {
                    let run_id = args.get(1).ok_or_else(|| "missing <run_id>".to_owned())?;
                    let mut obj = Map::new();
                    obj.insert("run_id".to_owned(), Value::String(run_id.clone()));
                    DispatchPlan::Rpc {
                        method: "studio.kaggle.reattach_run".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "fork-history" | "fork-branch" | "fork-serve-check" | "fork-capture" | "fork-train" | "project-memory" | "research-memory" => {
                    DispatchPlan::SidecarCli {
                        args: build_sidecar_cli_args("studio", args, opts, true),
                    }
                }
                _ => return Err(format!("unknown studio subcommand: {sub}")),
            }
        }
        "secrets" | "sec" => {
            let sub = args.first().map(String::as_str).unwrap_or("status");
            match sub {
                "status" | "st" | "ls" => {
                    let rest = if args.len() > 1 { &args[1..] } else { &[] };
                    let mut obj = Map::new();
                    if let Some(slot) = flag_value(rest, "--slot").or_else(|| args.get(1).filter(|a| !a.starts_with("--")).cloned()) {
                        obj.insert("slot".to_owned(), Value::String(slot));
                    }
                    DispatchPlan::Rpc {
                        method: "secrets.status".to_owned(),
                        payload: Value::Object(obj),
                    }
                }
                "set" => {
                    let slot = args
                        .get(1)
                        .filter(|a| !a.starts_with("--"))
                        .cloned()
                        .ok_or("usage: dataforge secrets set <slot> (--stdin | --value-file <path>)")?;
                    let rest = &args[2..];
                    if rest.iter().any(|a| a == "--value" || a.starts_with("--value=")) {
                        return Err("Refusing --value on CLI argv (exposes secret in process list/shell history); pass --stdin or --value-file <path> instead.".to_owned());
                    }
                    let secret_val = if rest.iter().any(|a| a == "--stdin") {
                        let mut buf = String::new();
                        std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf)
                            .map_err(|e| format!("failed reading --stdin: {e}"))?;
                        buf.trim().to_owned()
                    } else if let Some(path_str) = flag_value(rest, "--value-file") {
                        let raw = std::fs::read_to_string(&path_str)
                            .map_err(|e| format!("failed reading --value-file '{path_str}': {e}"))?;
                        raw.trim().to_owned()
                    } else {
                        return Err("usage: dataforge secrets set <slot> (--stdin | --value-file <path>)".to_owned());
                    };
                    if secret_val.is_empty() {
                        return Err("Secret value cannot be empty".to_owned());
                    }
                    DispatchPlan::Rpc {
                        method: "secrets.set".to_owned(),
                        payload: serde_json::json!({
                            "slot": slot,
                            "value": secret_val,
                        }),
                    }
                }
                "delete" | "del" | "rm" => {
                    let slot = args
                        .get(1)
                        .filter(|a| !a.starts_with("--"))
                        .cloned()
                        .ok_or("usage: dataforge secrets delete <slot>")?;
                    DispatchPlan::Rpc {
                        method: "secrets.delete".to_owned(),
                        payload: serde_json::json!({ "slot": slot }),
                    }
                }
                _ => return Err(format!("unknown secrets subcommand: {sub}")),
            }
        }
        "diag" | "doctor" => {
            let sub = if cmd == "doctor" && args.is_empty() {
                "doctor"
            } else {
                args.first().map(String::as_str).unwrap_or("status")
            };
            match sub {
                "status" => DispatchPlan::Rpc { method: "diagnostics.status".to_owned(), payload: serde_json::json!({}) },
                "doctor" => DispatchPlan::Rpc { method: "diagnostics.doctor".to_owned(), payload: serde_json::json!({}) },
                "verify" => {
                    let kind = args.get(1).ok_or("usage: dataforge diag verify <run|artifact> <id>")?;
                    let id = args.get(2).ok_or("usage: dataforge diag verify <run|artifact> <id>")?;
                    DispatchPlan::Rpc {
                        method: "diagnostics.verify".to_owned(),
                        payload: serde_json::json!({ "kind": kind, "identifier": id }),
                    }
                }
                "fix" => {
                    let rest = &args[1..];
                    let phrase = flag_value(rest, "--confirm")
                        .or_else(|| args.get(1).filter(|a| !a.starts_with("--")).cloned())
                        .ok_or("usage: dataforge --yes diag fix --confirm REVALIDATE_STALE_CACHE_MAPPINGS --expected <N>")?;
                    let expected_raw = flag_value(rest, "--expected")
                        .or_else(|| args.get(2).filter(|a| !a.starts_with("--")).cloned())
                        .ok_or("usage: dataforge --yes diag fix --confirm REVALIDATE_STALE_CACHE_MAPPINGS --expected <N>")?;
                    let expected_count: usize = expected_raw
                        .trim()
                        .parse()
                        .map_err(|_| format!("invalid --expected count '{expected_raw}': expected non-negative integer"))?;
                    DispatchPlan::Rpc {
                        method: "diagnostics.fix_safe".to_owned(),
                        payload: serde_json::json!({
                            "confirmation": phrase,
                            "expected_count": expected_count,
                        }),
                    }
                }
                _ => return Err(format!("unknown diag subcommand: {sub}")),
            }
        }
        "eval" => {
            let sub = args.first().map(String::as_str).unwrap_or("runs");
            match sub {
                "runs" | "wait" | "export" | "weights" | "vector" | "adapter" => {
                    let mapped = if sub == "adapter" { "compare-adapter" } else { sub };
                    let mut delegated = Vec::with_capacity(args.len().max(1));
                    delegated.push(mapped.to_owned());
                    if args.len() > 1 {
                        delegated.extend_from_slice(&args[1..]);
                    }
                    return build_command_dispatch("studio", &delegated, opts);
                }
                "steer" => DispatchPlan::Rpc {
                    method: "studio.steering.compare".to_owned(),
                    payload: build_steering_compare_payload(args.get(1..).unwrap_or(&[]))?,
                },
                _ => return Err(format!("unknown eval subcommand: {sub}")),
            }
        }
        "plugin" | "plugins" => {
            let sub = args.first().map(String::as_str).unwrap_or("ls");
            match sub {
                "ls" | "list" => DispatchPlan::Rpc { method: "plugin.list".to_owned(), payload: serde_json::json!({}) },
                "dev" => {
                    let raw = args.get(1).ok_or("usage: dataforge --yes plugin dev <on|off>")?;
                    let enabled = parse_bool_str(raw, "usage: dataforge --yes plugin dev <on|off>")?;
                    DispatchPlan::Rpc {
                        method: "plugin.developer_mode.set".to_owned(),
                        payload: serde_json::json!({ "enabled": enabled }),
                    }
                }
                "invoke" => {
                    let plugin_id = args.get(1).ok_or("usage: dataforge plugin invoke <plugin_id> [json_payload]")?;
                    let payload = parse_json_arg(args.get(2).map(String::as_str))?;
                    DispatchPlan::Rpc {
                        method: "plugin.invoke".to_owned(),
                        payload: serde_json::json!({ "plugin_id": plugin_id, "payload": payload }),
                    }
                }
                "repo-inspect" => {
                    let url = args.get(1).ok_or("usage: dataforge plugin repo-inspect <repository_url>")?;
                    DispatchPlan::Rpc {
                        method: "plugin.repository.inspect".to_owned(),
                        payload: serde_json::json!({ "repository_url": url }),
                    }
                }
                "repo-install" => {
                    let payload = if is_json_or_stdin(args.get(1)) {
                        parse_json_arg(args.get(1).map(String::as_str))?
                    } else {
                        let rest = &args[1..];
                        let url = flag_value(rest, "--url")
                            .or_else(|| args.get(1).filter(|a| !a.starts_with("--")).cloned())
                            .ok_or("usage: dataforge --yes plugin repo-install <url> --rev <sha> --manifest-sha <sha256> --tree-sha <sha256>")?;
                        let rev = flag_value(rest, "--rev")
                            .or_else(|| flag_value(rest, "--revision"))
                            .ok_or("--rev <sha> required for plugin repo-install")?;
                        let manifest_sha = flag_value(rest, "--manifest-sha")
                            .or_else(|| flag_value(rest, "--manifest-sha256"))
                            .ok_or("--manifest-sha <sha256> required for plugin repo-install")?;
                        let tree_sha = flag_value(rest, "--tree-sha")
                            .or_else(|| flag_value(rest, "--tree-sha256"))
                            .ok_or("--tree-sha <sha256> required for plugin repo-install")?;
                        serde_json::json!({
                            "repository_url": url,
                            "revision": rev,
                            "manifest_sha256": manifest_sha,
                            "tree_sha256": tree_sha,
                        })
                    };
                    DispatchPlan::Rpc {
                        method: "plugin.repository.install".to_owned(),
                        payload,
                    }
                }
                "cap-install" => {
                    let cap = args.get(1).ok_or("usage: dataforge --yes plugin cap-install <documents|asr> [--consent]")?;
                    let consent = args[2..]
                        .iter()
                        .any(|a| matches!(a.as_str(), "--consent" | "--network-consent"));
                    DispatchPlan::Rpc {
                        method: "plugin.capability.install".to_owned(),
                        payload: serde_json::json!({
                            "capability": cap,
                            "network_consent": consent,
                        }),
                    }
                }
                "install-status" => {
                    let id = args.get(1).ok_or("usage: dataforge plugin install-status <install_id>")?;
                    DispatchPlan::Rpc {
                        method: "plugin.install.status".to_owned(),
                        payload: serde_json::json!({ "install_id": id }),
                    }
                }
                "install-wait" => {
                    let id = args.get(1).ok_or("usage: dataforge plugin install-wait <install_id>")?;
                    DispatchPlan::Wait {
                        kind: WaitKind::PluginInstall,
                        id: id.clone(),
                    }
                }
                "cap-path" => {
                    let key = args.get(1).ok_or("usage: dataforge plugin cap-path <docling_artifacts|asr_model> <path>")?;
                    let path = args.get(2).ok_or("usage: dataforge plugin cap-path <docling_artifacts|asr_model> <path>")?;
                    DispatchPlan::Rpc {
                        method: "capability.path.set".to_owned(),
                        payload: serde_json::json!({
                            "key": key,
                            "path": resolve_abs_path_str(path),
                        }),
                    }
                }
                "trust" => {
                    let id = args.get(1).ok_or("usage: dataforge --yes plugin trust <plugin_id> <repository_url> <revision>")?;
                    let url = args.get(2).ok_or("usage: dataforge --yes plugin trust <plugin_id> <repository_url> <revision>")?;
                    let rev = args.get(3).ok_or("usage: dataforge --yes plugin trust <plugin_id> <repository_url> <revision>")?;
                    DispatchPlan::Rpc {
                        method: "plugin.trust_revision".to_owned(),
                        payload: serde_json::json!({
                            "plugin_id": id,
                            "repository_url": url,
                            "revision": rev,
                        }),
                    }
                }
                "enable" => {
                    let id = args.get(1).ok_or("usage: dataforge plugin enable <plugin_id>")?;
                    DispatchPlan::Rpc {
                        method: "plugin.set_enabled".to_owned(),
                        payload: serde_json::json!({ "plugin_id": id, "enabled": true }),
                    }
                }
                "disable" => {
                    let id = args.get(1).ok_or("usage: dataforge plugin disable <plugin_id>")?;
                    DispatchPlan::Rpc {
                        method: "plugin.set_enabled".to_owned(),
                        payload: serde_json::json!({ "plugin_id": id, "enabled": false }),
                    }
                }
                "rm" | "remove" => {
                    let id = args.get(1).ok_or("usage: dataforge --yes plugin rm <plugin_id>")?;
                    DispatchPlan::Rpc {
                        method: "plugin.remove".to_owned(),
                        payload: serde_json::json!({ "plugin_id": id }),
                    }
                }
                _ => return Err(format!("unknown plugin subcommand: {sub}")),
            }
        }
        "behavior" | "research-map" => DispatchPlan::SidecarCli {
            args: build_sidecar_cli_args(cmd, args, opts, true),
        },
        "research-tool" => DispatchPlan::SidecarCli {
            args: build_sidecar_cli_args(cmd, args, opts, false),
        },
        "bench" | "verify-bundle" | "sandbox" => DispatchPlan::SidecarCli {
            args: build_sidecar_cli_args(cmd, args, opts, false),
        },
        "diagnose" => {
            if args.iter().any(|a| a == "--hardware-gate" || a == "-h" || a == "--help") {
                DispatchPlan::SidecarCli {
                    args: build_sidecar_cli_args("diagnose", args, opts, true),
                }
            } else {
                return build_command_dispatch("diag", args, opts);
            }
        }
        "local-serve" => {
            let sub = args.first().map(String::as_str).unwrap_or("status");
            match sub {
                "status" | "st" => DispatchPlan::LocalServeStatus,
                _ => return Err(format!("unknown local-serve subcommand: {sub}. Try `dataforge local-serve status`.")),
            }
        }
        other => return Err(format!("unknown command '{other}'. Run `dataforge --help` or `dataforge schema`.")),
    };

    if let DispatchPlan::Rpc {
        ref method,
        ref mut payload,
    } = plan
    {
        maybe_inject_workspace(method, payload, opts.workspace.as_deref());
    }
    if let DispatchPlan::LiveOp {
        ref mut payload, ..
    } = plan
    {
        payload["dryRun"] = Value::Bool(opts.dry_run);
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_fork_and_research_tool_dispatch_to_sidecar_cli() {
        let opts = CliGlobalOpts::default();
        for sub in [
            "fork-history",
            "fork-branch",
            "fork-serve-check",
            "fork-capture",
            "fork-train",
            "project-memory",
            "research-memory",
        ] {
            let plan = build_command_dispatch(
                "studio",
                &[sub.to_owned()],
                &opts,
            )
            .expect("studio subcommand should dispatch");
            match plan {
                DispatchPlan::SidecarCli { args } => {
                    assert_eq!(args.first().map(String::as_str), Some("studio"));
                    assert_eq!(args.get(1).map(String::as_str), Some(sub));
                }
                other => panic!("expected SidecarCli for studio {sub}, got {other:?}"),
            }
        }
        let plan = build_command_dispatch("research-tool", &["catalog".to_owned()], &opts)
            .expect("research-tool should dispatch");
        match plan {
            DispatchPlan::SidecarCli { args } => {
                assert_eq!(args, vec!["research-tool", "catalog"]);
            }
            other => panic!("expected SidecarCli for research-tool, got {other:?}"),
        }
    }
}
