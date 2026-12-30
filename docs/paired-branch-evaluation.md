# Score the same evaluation samples across Fork branches

Use Paper2Exec → Advanced research tools. Scoring reads saved predictions locally. It never calls a model endpoint or deploys a checkpoint.

1. Use `batch-held-out` before planning. Provide `{"held_out":[{"id":"q1","prompt":"cat","expected":"mèo"}]}`. Keep the ordered rows outside training. Pin the returned `eval_digest` and `scoring_version` in `batch-plan`. Use the base checkpoint's model file SHA-256 as `model_version` and a stable `held_out_eval_id`.
2. Plan separate control, A, B and A+B arms from one checkpoint, grant each `eval` permission and review the budget. Run approved arms. Use `batch-status` to identify each branch, code digest and current revision.
3. Generate one prediction per ID on each completed branch. Never send expected answers to the predictor. The evaluator must save the following JSON as `predictions.json` via `ModelGitStore.save_checkpoint(..., output_files=[path])` on that branch. Use the matching branch ID, underlying model SHA-256 and adapter SHA-256 (null for a base-only run). This step requires an evaluator that writes the artifact. Scores from the isolated paper probe alone cannot substitute for predictions.

```json
{
  "branch_id": "<branch ID>",
  "base_checkpoint_id": "<common source>",
  "code_digest": "<approved arm digest>",
  "model_version": "<model file SHA-256>",
  "adapter_sha256": null,
  "held_out_eval_id": "words",
  "eval_digest": "<digest of ordered held_out rows>",
  "predictions": {"q1": "mèo"}
}
```

4. Review `batch-measure` with the same `held_out`, `orchestration_id` and `expected_revision`. Each branch head must be a saved checkpoint. DataForge checks the managed artifact digest, ancestry and IDs, compares strings after trimming whitespace, and counts corrected and newly incorrect samples against control. Reopen the report via `batch-compare`. Check `not_run_bundles` and `attribution_complete` before attributing gains. The budget includes runner-reported costs and local scoring time. Separate offline inference must be accounted for by the runner.

The verification verdict remains `INCONCLUSIVE` because artifact integrity alone cannot establish who generated the predictions or exclude training overlap. Never use this report alone to switch the serving model.
