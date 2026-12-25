# Forge Impact case studies

A paired evaluation scores the same examples before and after a model change. Forge Impact records what happened to each example, then applies a release gate to the comparison. Cases 01–03 use synthetic weights and prewritten scores. Case 04 grades synthetic responses with Eval Lab. All four require Python 3.11 or later and run without a GPU, model download, or evaluation harness.

<a id="sample"></a>
## Sample report · FAIL

**Synthetic adapter comparison** · 24 paired examples · 0 unmatched · [Offline HTML](https://raw.githubusercontent.com/rikkurea-boop/DataForge/main/docs/assets/forge-impact.html)

| Baseline | Candidate correct | Candidate incorrect |
| --- | ---: | ---: |
| Correct | 14 | 2 |
| Incorrect | 5 | 3 |

The pass rate rose from 66.7% to 79.2%. Two regressions (samples `held-out-14` and `held-out-15`) exceeded the allowed 2% of all pairs. That rule triggered the failure. The test does not establish an overall improvement (two-sided McNemar p = 0.453, bootstrap 95% interval for the change from −8.3 to +33.3 percentage points).

**Tóm tắt:** Mô hình trả lời đúng thêm 5 câu nhưng làm sai 2 câu trước đó đã đúng. Hai câu này chiếm 8,33% tổng số câu, vượt ngưỡng cho phép. Đây là dữ liệu mô phỏng.

## All examples

| Case | What happens | Gate result |
| --- | --- | --- |
| [Unsloth regression check](../examples/case_studies/01_unsloth_regression_check/run_case_study.py) | The candidate passes 19 of 24 examples, up from 16. Two examples that previously passed now fail. The 8.3% paired regression rate exceeds the 2% limit. | `FAIL` (exit `1`) |
| [Vietnamese adapter retention](../examples/case_studies/02_vietnamese_adapter_retention/run_case_study.py) | A LoRA scale sweep changes the active adapter setting. The old evaluation becomes `STALE`. A new evaluation at scale 0.75 passes with zero paired regressions. | `INCONCLUSIVE` (exit `2`), then `PASS` (exit `0`) |
| [GGUF release artifact gate](../examples/case_studies/03_gguf_release_artifact_gate/run_case_study.py) | The adapter and GGUF file have different SHA-256 digests. The adapter scores fail the GGUF release gate. Scores associated with the GGUF digest pass it. | `FAIL` (exit `1`), then `PASS` (exit `0`) |
| [04 · Tool calls and the A/A gate](../examples/case_studies/04_v110_tool_call_and_aa_gate/README.md) | Eval Lab grades seven synthetic responses. Two corrected prompts share one source. The gain across six sources matches the baseline repeat. | `INCONCLUSIVE` (`WITHIN_AA_NOISE_BAND`, gate code `2`, script exit `0`) |

## CLI release checks (cases 01–03)

For a release check, import the baseline, candidate, and exact file you plan to ship. Evaluate on the same held-out samples, which are examples set aside from training. Supply training digests when ingesting external scores so Forge Impact can check for overlap. Run `dforge impact compare`, then `dforge impact gate` and `dforge impact report`. Pass `--release-artifact-id` to `compare` to retain that release target for later gate and report commands.

External reports are recorded as `REPORT_ONLY_UNVERIFIED`. The examples explicitly pass `--allow-report-only` to demonstrate gating with fixture scores. A matching artifact digest confirms the evaluation record refers to those registered bytes. For external scores, the caller supplies the association between the scores and the artifact.

Each report includes artifact identity, provenance, the paired outcomes, and two ways to judge uncertainty. McNemar's p-value summarizes the imbalance between examples that improved and examples that regressed. The bootstrap confidence interval estimates a range for the change in pass rate by resampling whole pairs.

### A/A noise band and coverage thresholds

Pass `--aa-noise-band` (non-negative float, `>= 0`) and `--min-coverage-ratio` (float in `[0, 1]`) to `dforge impact compare`, `gate`, or `report` to guard against repeat-run noise and incomplete evaluation coverage. Note that `--aa-noise-band` alone does not enforce the noise-band gate check—pass `--require-stat-sig-improvement` on both `gate` and `report` so both commands apply the same policy.

`dforge impact calibrate-aa` runs a self-comparison check on a single evaluation; because it compares a run against itself, it cannot capture variation across independent runs. Compare independent repeat evaluations before choosing a repeat-run noise floor:

```bash
# Self-comparison sanity check (does not measure variation between independent runs)
dforge impact calibrate-aa <baseline_eval_id> --workspace ./ws --json

dforge impact compare <baseline_eval_id> <candidate_eval_id> \
  --workspace ./ws \
  --aa-noise-band 0.03 \
  --min-coverage-ratio 0.8 \
  --json

dforge impact gate <comparison_id> \
  --workspace ./ws \
  --aa-noise-band 0.03 \
  --min-coverage-ratio 0.8 \
  --require-stat-sig-improvement \
  --json

dforge impact report <comparison_id> \
  --workspace ./ws \
  --aa-noise-band 0.03 \
  --min-coverage-ratio 0.8 \
  --require-stat-sig-improvement \
  --json
```

[Run the case studies and find their output files](../examples/case_studies/README.md).
