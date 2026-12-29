# Local Long-Memory v1 (DF-113)

`Local Long-Memory v1` is a pure-Python stdlib prototype for bounded, durable local conversation memory built exclusively from **open prior-art techniques**. Zero AGPL/GPL dependencies are introduced.

## Legal & IP Boundary

This implementation relies strictly on standard open prior-art mechanisms:

1. **Hot tier**: bounded recent verbatim message window plus a deterministic rolling extractive/structured summary capped at `summary_budget_chars`.
2. **Cold tier**: local SQLite FTS5 BM25 full-text index (with an automatic pure-Python BM25 fallback when a Python build lacks FTS5).
3. **Runtime quantization descriptors**: standard `llama-server` KV cache dtype flags (`--cache-type-k`, `--cache-type-v` for `f16`, `q8_0`, `q4_0`).

It does **not** implement, copy, or depend on any proprietary or patent-pending KV/attention compression mechanism.

## Module Layout

- `src/dataforge_workbench/memory/local_long_memory.py`
  - `LocalLongMemoryStore`: SQLite-backed store with strict `(project_id, session_id)` scoping across all reads, rolling summaries, and BM25 queries so Project B cannot recall Project A turns even inside a shared DB file.
  - `LlamaKvCacheConfig`: validated descriptor for `f16`, `q8_0`, and `q4_0` KV cache types. Separates `requested` CLI arguments from `effective` runtime observations (defaulting to `"unknown"` / `"not_measured"` until probed) and projects cleanly into `RequestedRuntime`.
  - `LongMemoryBenchmark`: reproducible offline CPU benchmark harness comparing `full_kv`, `sliding_window`, and `hybrid_memory` across five distinct task probes.
  - `format_markdown_report`: renders the per-task breakdown table.
- `tests/test_df113_local_long_memory.py`: unit and isolation tests.

## Tokenization, Isolation, and Safety

- **Dual-column FTS5 BM25**: indexes `exact_text` (`unicode61 remove_diacritics 0 tokenchars '_'`) at weight `2.0` and diacritic-folded ASCII `folded_text` (including Vietnamese `đ`/`Đ` -> `d`) at weight `1.0`. This preserves exact JSON/code identifiers (`max_retries`, `export_gguf`) while supporting both accented and ASCII-folded Vietnamese queries.
- **Injection-safe FTS5 queries**: every search token is double-quoted and joined with `OR`, preventing FTS5 operator syntax errors (`AND`, `OR`, `NOT`, `NEAR`, `*`, unmatched quotes).
- **FTS5 fallback**: auto-detects SQLite FTS5 availability and falls back cleanly to an in-process BM25 scorer (`python_bm25_fallback`) when FTS5 is unavailable.
- **Strict scope isolation**: SQL queries always filter `project_id = ? AND session_id = ?`.
- **Secret redaction before persistence**: reuses `redact_secret_text` from `dataforge_workbench.security.secrets` plus extra `sk-` / `github_pat_` token redaction before writing turns or metadata to SQLite. Raw turn content is never logged.

## `llama-server` KV Cache Quantization Descriptors

`LlamaKvCacheConfig` emits exact CLI arguments without launching a server or GPU:

| Preset | CLI Args | Theoretical Bit-Width Ratio vs `f16` | Effective Runtime / VRAM Status |
| --- | --- | --- | --- |
| `f16` | `--cache-type-k f16 --cache-type-v f16` | `1.0` | `not_measured` (unprobed) |
| `q8_0` | `--cache-type-k q8_0 --cache-type-v q8_0` | `0.5` | `not_measured` (unprobed) |
| `q4_0` | `--cache-type-k q4_0 --cache-type-v q4_0` | `0.25` | `not_measured` (unprobed) |

> **Important**: Theoretical bit-width ratios are **not** measured GPU VRAM savings. Real VRAM, TTFT, decode tok/s, fallback detection, and perplexity require probing a live `llama-server` run.

## Offline CPU Benchmark Results (Measured)

> **Scope caveat**: The table below measures **offline retrieval context coverage** on CPU (whether expected ground-truth strings appear inside each strategy's constructed prompt context). It is **not** a real LLM inference evaluation. `real_llm_accuracy`, `perplexity`, `gpu_vram_mb`, `ttft_ms`, and `decode_tok_per_s` are all explicitly reported as `"not_measured"`.

Default configuration: `hot_window_turns=8`, `summary_budget_chars=800`, `recall_top_k=6`, `recall_budget_chars=2400`, `full_kv_ctx_limit_chars=128000`, backend `sqlite_fts5_bm25` (SQLite WAL mode).

| Task | `full_kv` | `sliding_window` | `hybrid_memory` |
| --- | --- | --- | --- |
| `common_fact_recall` | 100.0% | 0.0% | 100.0% |
| `vietnamese_fact_recall` | 100.0% | 0.0% | 100.0% |
| `multi_needle_recall` | 100.0% | 12.5% | 50.0% |
| `json_tool_call_state` | 100.0% | 0.0% | 100.0% |
| `variable_tracking` | 100.0% (stale=100%, clean=0%) | 33.3% (stale=0%, clean=33%) | 100.0% (stale=100%, clean=0%) |
| **Overall mean term recall** | **100.0%** | **9.6%** | **92.3%** |
| Avg context chars (~tok) | 2601 (~650) | 905 (~226) | 2195 (~549) |
| Peak hot bytes / Max DB bytes | 3534 / 0 | 934 / 0 | 1608 / 1643696 |
| Avg / p95 recall latency (ms) | 0.011 / 0.019 | 0.003 / 0.008 | 0.432 / 0.582 |

### Honest Trade-offs Observed

- **`multi_needle_recall` (50.0% on `hybrid_memory`)**: raw BM25 length normalization ranks short assistant acknowledgment turns (e.g., `"Acknowledged alpha_code."`) slightly above longer fact-bearing user turns (e.g., `"Needle alpha_code = KESTREL-918."`), consuming `top_k=6` slots. Future revisions can add value-density/role reranking or deduplicated needle clustering.
- **`variable_tracking` (stale distractors)**: both `full_kv` and `hybrid_memory` retain the latest assigned value (`100.0%` hit rate) **and** also retain earlier superseded assignments (`stale=100%`, `clean=0%`). The downstream LLM must still resolve recency across turns. `sliding_window` avoids stale distractors only when the latest update remains inside the hot window (`33.3%` hit rate).
- **WAL disk footprint**: `max_disk_db_bytes` (`1,643,696` bytes) intentionally reports the live SQLite footprint including uncheckpointed `-wal` and `-shm` files during per-turn commits. For `multi_01` specifically, running `PRAGMA wal_checkpoint(TRUNCATE)` compacts the file to `90,112` bytes (~88 KiB).
- **Token estimates**: `~tok` values use a `chars / 4` heuristic for offline comparison, not a model-specific tokenizer.
