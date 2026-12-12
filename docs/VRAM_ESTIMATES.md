# VRAM Estimates

`src/dataforge_workbench/studio/preflight.py` provides `estimate_training_vram(...)`, a read-only preflight heuristic. It returns an estimated GiB range (`min_gb` to `max_gb`) from model/settings inputs; it does **not** measure real hardware usage, allocate a model, or observe peak runtime VRAM.

## Outcomes

For one illustrative LoRA setup (`Qwen/Qwen2.5-7B-Instruct`, `quantization_mode="4bit"`, `gradient_checkpointing="standard"`, `batch_size=2`, `max_seq_length=2048`, `lora_r=16`), the estimator reports `min_gb=6.99`, `max_gb=15.22` (GiB).

| Available VRAM (GiB) | Status | Meaning |
| ---: | --- | --- |
| 15.22 (max endpoint) | `fits` | Available VRAM is at or above `max_gb`; the estimated range fits. |
| 11.11 (inside range) | `tight` | Available VRAM falls between `min_gb` and `max_gb`; it may fit, but headroom is limited. |
| 3.50 (below min endpoint) | `exceeds` | Available VRAM is below `min_gb`; the estimated range does not fit. |

## Missing input case

When required inputs are missing or unusable, the estimator returns `status="unknown"` with `min_gb=None` and `max_gb=None` instead of guessing a fit. For example, `base_model="unknown-model"` with no `known_model_params_b` cannot produce a parameter-count estimate, so the result is `unknown` and includes a warning describing the missing input.

## Notes

- `fits`/`tight`/`exceeds` compare available VRAM to the estimated range only when the range and a positive `available_vram_gb` are known.
- An `unknown` result means "not enough information to estimate fit", not "safe to run".
- Actual training VRAM can differ because of runtime, driver, framework, tokenizer, optimizer, and workload details.
