# AutoForge Design Spec (DF-111)

Status: **Scaffold implemented (`src/dataforge_workbench/studio/autoforge.py`), pure Python stdlib.**
Real GPU training, GGUF export, and `llama-server` reload stay behind explicit adapter callbacks (`AutoForgeExecutors`).

## 1. Goals & Reused Modules

AutoForge orchestrates an end-to-end LoRA fine-tuning pipeline without duplicating existing Studio or Forge Impact logic:

| Stage | Module Reused | Responsibility |
| --- | --- | --- |
| 1. `dataset_audit` | `studio.bundle_dedup`, `studio.split_guard` | Exact SHA-256 + bounded shingle/SimHash/Jaccard near-dup audit; strict disjoint train/validation split guard |
| 2. `hardware_preflight` | `studio.preflight`, `studio.hardware_gate` | Read-only VRAM (and Kaggle disk) estimate; optional loopback chat/RSS probe when target supplied |
| 3. `gpu_release` | `training_handoff` contract / `release_gpu_fn` | Explicit `llama-server` / serving VRAM release before same-GPU training (fails closed if missing or unconfirmed) |
| 4. `train` | `studio.resume_contract` / `train_fn` | Fail-closed checkpoint verification; idempotent execution; no silent restart from scratch |
| 5. `export_gguf` | `studio.finetune_export`, `studio.training_handoff` | Export slug/hint generation; candidate SHA-256 validation via streaming `verify_artifact` |
| 6. `forge_impact_eval` | `impact.gate.evaluate_impact_gate` | Policy-bound, SHA-bound evaluation gate (`PASS` / `FAIL` / `STALE` / `INCONCLUSIVE`) |
| 7. `gated_swap` | `studio.model_swap.ModelSwapController` | Confirmed alias transition verified against live `served_sha256_fn` |

Atomic disk writes reuse `studio.runner_protocol.atomic_write_json` (exclusive sibling temp file + `fsync` + `os.replace`) and `security.paths.reject_link_ancestors`.

## 2. State Machine & Honest Outcomes

AutoForge never fabricates GPU, training, evaluation, or serving metrics. Every run finishes in one of five explicit outcomes:

- `dry_run`: Read-only `build_plan()` output. No intent written, no model modified, no training launched.
- `plan_only`: Preflight/audit/release passed, but no `train_fn` executor was supplied.
- `candidate_only`: Candidate produced (or eval ran), but NOT promoted — e.g. missing `export_fn`, missing Forge Impact evidence, `INCONCLUSIVE` verdict, missing `policy_digest`, unverified release artifact, or missing swap confirmation/`served_sha256_fn`. Original serving model remains untouched.
- `promoted`: Forge Impact returned `PASS` with `release_artifact_verified=True` and matching SHA/policy digests, AND `ModelSwapController.swap()` confirmed `served_sha256_fn() == candidate_sha256`.
- `blocked`: Pipeline halted fail-closed (split leakage, VRAM exceeded, hardware gate failure, GPU release failure, missing/invalid checkpoint, digest change invalidation, budget exceeded, Forge Impact `FAIL`/`STALE`/SHA mismatch/policy mismatch, or swap rejection).

```mermaid
flowchart LR
  A["dataset_audit"] --> B["hardware_preflight"]
  B --> C["gpu_release"]
  C --> D["train"]
  D --> E["export_gguf"]
  E --> F["forge_impact_eval"]
  F -->|"PASS + exact SHA & policy + confirm"| G["gated_swap (promoted)"]
  F -->|"missing / INCONCLUSIVE / no confirm"| H["candidate_only (serving untouched)"]
  A & B & C & D & E & F & G -->|"fail-closed"| I["blocked (serving untouched)"]
```

## 3. Durable Intent & Idempotency Schema (Audit A2)

`AutoForgeIntentStore` persists state atomically under `<state_dir>/`:

- `intents.json` (`dataforge.studio.autoforge.intent.v1`):
  - `intents`: map of `intent_key -> { intent_key, project_id, step, input_digest, run_id, status, checkpoint_path, verdict, metadata, created_at, updated_at, ... }`
  - `by_tuple`: map of `"<project_id>::<step>::<input_digest>" -> intent_key`
  - `project_runs`: map of `project_id -> [run_id, ...]`
- `runs/<run_id>.json` (`dataforge.studio.autoforge.run.v1`): full stage log, digests, budget usage, invalidated artifacts, Forge Impact gate output, and optional swap receipt.

Invariants:
1. **Replay idempotency:** Replaying the same `(project_id, step, input_digest)` or same `(project_id, intent_key)` with identical `input_digest` returns the persisted `run_id` (`idempotent_replay=True`, `duplicate_launch_prevented=True`) BEFORE budget checks and WITHOUT launching a second training run.
2. **Project isolation:** Reusing an `intent_key` across different `project_id` values raises `StudioError("DF618")`. `update_intent()` and `save_run()` reject cross-project overwrites.
3. **Digest-change invalidation:** Changing `base_model`, `dataset_digest`, `config_digest`, or `policy_digest` automatically marks prior intents/checkpoints/verdicts for that project as `status="invalidated"` with `mismatched_fields` instead of continuing blindly.

## 4. Fail-Closed Gates (Audit A3)

- **GPU release:** When `serving_active=True` and `same_gpu=True`, `release_gpu_fn` must exist and return strictly `True`. Exceptions, `None`, or `False` block training.
- **Checkpoint resume:** Explicit `resume_from_checkpoint` / `request.resume_checkpoint_path` or `require_checkpoint_for_resume=True` must verify via `resume_contract.resolve_resume_decision` (or `checkpoint_exists_fn`). Missing or mismatched checkpoints halt with `missing_checkpoint` / `checkpoint_invalid` instead of restarting from scratch.
- **Budget guards:** Enforces `max_runs`, `max_wall_time_s`, and optional `max_cost_usd` before launch and between stages.
- **Swap gate:** Alias promotion is impossible when Forge Impact verdict is `FAIL`, `STALE`, `INCONCLUSIVE`, missing evidence, missing/mismatched `policy_digest`, or mismatched `release_artifact`/`candidate_eval` SHA-256. Original serving SHA stays intact in every non-`promoted` outcome.

## 5. Integration Points

- **DF-115 (UI Wizard):** Bind wizard Step 1–4 directly to `AutoForgeOrchestrator.build_plan(request)` for live read-only preview (dedup counts, split status, VRAM envelope, stage list, local run hint). Display the exact `outcome` badge (`dry_run`, `plan_only`, `candidate_only`, `promoted`, `blocked`) and never show `promoted` unless `run["promoted"] is True`.
- **DF-127 (Swap Evidence Binding):** Populate `eval_payload["swap_comparison"]` from `model_swap.compare_candidate_artifacts(...)` alongside `release_artifact`, `candidate_eval`, and `policy_digest`. Bind `served_sha256_fn` to the real serving backend health/metadata endpoint returning the live loaded GGUF SHA-256.
- **DF-129 (Project Memory):** Persist/index `runs/<run_id>.json` summaries (`pipeline_digest`, `dataset_digest`, `config_digest`, `invalidated_artifacts`, `impact_gate.verdict`, `outcome`, `reason`) in project memory so future wizard runs surface prior blocked reasons, invalidated checkpoints, and budget consumption honestly.

## 6. Simulated vs. Real GPU Execution

- **Implemented & unit-tested now:** Plan builder, dedup/split audit, VRAM estimate, durable atomic intent store, cross-project isolation, replay idempotency, digest-change invalidation, budget guards, checkpoint verification via `resume_contract`, fail-closed Forge Impact gate via `impact.gate`, and alias transition via `ModelSwapController`.
- **Pending runtime wiring:** Concrete `AutoForgeExecutors` adapters wrapping `service_training` / `colab` / `kaggle` / `local` / `ssh` trainers, `finetune_export` GGUF conversion subprocesses, `llama-server` VRAM unload/reload hook (`release_gpu_fn` + `served_sha256_fn`), and live `impact.service` eval runner.
