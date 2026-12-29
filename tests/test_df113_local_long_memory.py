"""Tests for DF-113 Local Long-Memory v1 (open prior-art SQLite FTS5 + KV quant config)."""

from __future__ import annotations

import json

import pytest

from dataforge_workbench.memory import (
    MEMORY_BENCHMARK_SCHEMA,
    MEMORY_STORE_SCHEMA,
    VALID_KV_CACHE_TYPES,
    LlamaKvCacheConfig,
    LocalLongMemoryStore,
    LongMemoryBenchmark,
    format_markdown_report,
)


def test_turn_append_persistence_and_hot_cold_boundary(tmp_path):
    db_path = tmp_path / "mem.sqlite3"
    with LocalLongMemoryStore(
        db_path,
        hot_window_turns=3,
        summary_budget_chars=400,
        project_id="proj-alpha",
        session_id="sess-1",
    ) as store:
        for i in range(6):
            store.append_turn("user" if i % 2 == 0 else "assistant", f"turn_{i} config_key_{i} = val_{i}")
        m = store.metrics()
        assert m.schema == MEMORY_STORE_SCHEMA
        assert m.turn_count == 6
        assert m.hot_turn_count == 3
        assert m.cold_turn_count == 3
        assert m.disk_db_bytes > 0
        assert m.resident_hot_bytes > 0
        assert m.search_backend in ("sqlite_fts5_bm25", "python_bm25_fallback")
        assert m.redaction_enabled is True
        summary = store.rolling_summary()
        assert len(summary) <= 400
        assert "[t0:user]" in summary or "config_key_" in summary

    # Reopen and confirm durability across restarts
    with LocalLongMemoryStore(
        db_path,
        hot_window_turns=3,
        summary_budget_chars=400,
        project_id="proj-alpha",
        session_id="sess-1",
    ) as reopened:
        turns = reopened.get_turns()
        assert len(turns) == 6
        assert [t.turn_index for t in turns] == [0, 1, 2, 3, 4, 5]
        hot = reopened.hot_window()
        assert [t.turn_index for t in hot] == [3, 4, 5]
        assert reopened.rolling_summary()


def test_vietnamese_diacritic_and_folded_bm25_recall(tmp_path):
    db_path = tmp_path / "vi.sqlite3"
    with LocalLongMemoryStore(db_path, hot_window_turns=3) as store:
        cold = store.append_turn(
            "user",
            "Mã dự án là ĐÔNG-HẢI-42 và người phụ trách đồng bộ dữ liệu là Nguyễn Thảo Linh tại Đà Nẵng.",
        )
        for i in range(5):
            store.append_turn("assistant", f"Ghi chú phụ số {i} về định dạng tài liệu Markdown.")

        # Accented query matches exact Vietnamese diacritics
        hits_accented = store.recall("người phụ trách Đà Nẵng", top_k=2)
        assert hits_accented
        assert hits_accented[0].turn.turn_id == cold.turn_id
        assert hits_accented[0].score > 0

        # ASCII-folded query (including đ -> d) still recalls the Vietnamese cold turn
        hits_folded = store.recall("dong bo du lieu da nang", top_k=2)
        assert hits_folded
        assert hits_folded[0].turn.turn_id == cold.turn_id


def test_exact_json_and_code_token_recall(tmp_path):
    db_path = tmp_path / "json.sqlite3"
    payload = json.dumps(
        {
            "tool": "export_gguf",
            "args": {"quant_method": "Q4_K_M", "max_retries": 7, "context_length": 8192},
            "status": "queued",
        }
    )
    with LocalLongMemoryStore(db_path, hot_window_turns=2) as store:
        tool_turn = store.append_turn("tool", payload)
        for i in range(4):
            store.append_turn("user", f"Unrelated discussion item {i} about layout margins.")

        hits = store.recall("quant_method max_retries export_gguf", top_k=3)
        assert hits
        assert hits[0].turn.turn_id == tool_turn.turn_id
        assert '"max_retries": 7' in hits[0].turn.content

        pack = store.build_context("Q4_K_M max_retries")
        assert tool_turn.turn_id in pack.provenance_turn_ids
        assert '"quant_method": "Q4_K_M"' in pack.rendered_text
        assert pack.recall_latency_ms >= 0
        assert pack.context_token_estimate > 0


def test_fts5_query_injection_characters_do_not_crash(tmp_path):
    with LocalLongMemoryStore(tmp_path / "safe.sqlite3", hot_window_turns=2) as store:
        store.append_turn("user", "normal record about parser_mode = strict")
        for _ in range(3):
            store.append_turn("assistant", "filler line")
        # Should never raise sqlite3.OperationalError even with raw FTS5 syntax chars
        hits = store.recall('parser_mode AND NOT "unclosed* (NEAR/3)^', top_k=2)
        assert isinstance(hits, list)


def test_python_bm25_fallback_when_fts5_disabled(tmp_path):
    with LocalLongMemoryStore(tmp_path / "fallback.sqlite3", hot_window_turns=2, use_fts5=False) as store:
        assert store.search_backend == "python_bm25_fallback"
        target = store.append_turn("user", "Cấu hình bộ nhớ dài hạn alpha_token_99 dùng đồng bộ.")
        for i in range(4):
            store.append_turn("assistant", f"Other filler message {i}.")
        hits = store.recall("alpha_token_99 dong bo", top_k=2)
        assert hits
        assert hits[0].turn.turn_id == target.turn_id
        assert hits[0].backend == "python_bm25_fallback"


def test_strict_project_and_session_isolation(tmp_path):
    db_path = tmp_path / "shared.sqlite3"
    with LocalLongMemoryStore(db_path, hot_window_turns=2) as store:
        store.append_turn("user", "SECRET_PROJECT_A_CODE = FALCON-771", project_id="proj-a", session_id="s1")
        for i in range(4):
            store.append_turn("assistant", f"proj-a filler {i}", project_id="proj-a", session_id="s1")

        store.append_turn("user", "PUBLIC_PROJECT_B_CODE = SPARROW-102", project_id="proj-b", session_id="s1")
        for i in range(4):
            store.append_turn("assistant", f"proj-b filler {i}", project_id="proj-b", session_id="s1")

        # Project B cannot recall Project A turns even with the exact token and same session_id
        b_hits = store.recall("FALCON-771 SECRET_PROJECT_A_CODE", project_id="proj-b", session_id="s1", top_k=5)
        assert b_hits == []

        b_ctx = store.build_context("FALCON-771", project_id="proj-b", session_id="s1")
        assert "FALCON-771" not in b_ctx.rendered_text
        assert "SECRET_PROJECT_A_CODE" not in b_ctx.rendered_text

        # Different session within Project A also stays isolated
        a_s2_hits = store.recall("FALCON-771", project_id="proj-a", session_id="s2", top_k=5)
        assert a_s2_hits == []

        # Project A session s1 recalls its own turn normally
        a_hits = store.recall("FALCON-771", project_id="proj-a", session_id="s1", top_k=5)
        assert len(a_hits) == 1
        assert "FALCON-771" in a_hits[0].turn.content


def test_secret_redaction_before_persistence(tmp_path):
    db_path = tmp_path / "redact.sqlite3"
    fake_token = "hf_ABCDEFGHIJKLMNOP123456"
    fake_sk = "sk-testtoken1234567890abcdef"
    with LocalLongMemoryStore(db_path, hot_window_turns=4) as store:
        turn = store.append_turn(
            "user",
            f"Deploy with {fake_token} and api_key={fake_sk}",
            metadata={"note": f"bearer {fake_sk}"},
        )
        assert fake_token not in turn.content
        assert fake_sk not in turn.content
        assert fake_sk not in json.dumps(turn.metadata)
        assert "[REDACTED" in turn.content


def test_summary_budget_strictly_bounded(tmp_path):
    with LocalLongMemoryStore(tmp_path / "budget.sqlite3", hot_window_turns=2, summary_budget_chars=180) as store:
        for i in range(15):
            store.append_turn("user", f"key_{i} = " + ("x" * 90))
        summary = store.rolling_summary()
        assert len(summary) <= 180


def test_llama_kv_cache_config_validation_and_separation():
    assert VALID_KV_CACHE_TYPES == ("f16", "q8_0", "q4_0")
    cfg = LlamaKvCacheConfig(cache_type_k="Q8_0", cache_type_v="q4_0")
    assert cfg.cache_type_k == "q8_0"
    assert cfg.cache_type_v == "q4_0"
    assert cfg.to_cli_args() == ["--cache-type-k", "q8_0", "--cache-type-v", "q4_0"]
    assert cfg.cache_type_k_effective == "unknown"
    assert cfg.cache_type_v_effective == "unknown"
    assert cfg.fallback_detected is False

    data = cfg.to_dict()
    assert data["requested"]["cli_args"] == ["--cache-type-k", "q8_0", "--cache-type-v", "q4_0"]
    assert data["effective"]["status"] == "not_measured"
    assert data["vram_measurement_status"] == "not_measured"

    # Observed fallback is detected accurately
    probed = LlamaKvCacheConfig(
        cache_type_k="q4_0",
        cache_type_v="q4_0",
        cache_type_k_effective="f16",
        cache_type_v_effective="f16",
        effective_source="llama_server_startup_log",
    )
    assert probed.fallback_detected is True
    assert probed.to_dict()["effective"]["status"] == "measured"

    # Projection into RequestedRuntime matches existing telemetry contract
    req = LlamaKvCacheConfig(cache_type_k="q8_0", cache_type_v="q8_0").to_requested_runtime("local-model")
    assert req.kv_cache_dtype_requested == "q8_0"

    # Invalid cache types must fail loudly
    for bad in ("q2_k", "fp8", "int4", "", "auto"):
        with pytest.raises(ValueError):
            LlamaKvCacheConfig(cache_type_k=bad)
        with pytest.raises(ValueError):
            LlamaKvCacheConfig(cache_type_v=bad)


def test_long_memory_benchmark_per_task_and_honest_not_measured(tmp_path):
    report = LongMemoryBenchmark().run(tmp_path / "bench")
    assert report["schema"] == MEMORY_BENCHMARK_SCHEMA
    assert report["is_real_llm_eval"] is False
    assert report["score_semantics"] == "offline_retrieval_context_coverage"

    for key in ("real_llm_accuracy", "perplexity", "gpu_vram_mb", "ttft_ms", "decode_tok_per_s"):
        assert report["not_measured"][key] == "not_measured"

    for dtype in VALID_KV_CACHE_TYPES:
        assert report["kv_cache_configs"][dtype]["effective"]["status"] == "not_measured"
        assert report["kv_cache_configs"][dtype]["vram_measurement_status"] == "not_measured"

    expected_tasks = {
        "common_fact_recall",
        "vietnamese_fact_recall",
        "multi_needle_recall",
        "json_tool_call_state",
        "variable_tracking",
    }
    strategies = report["strategies"]
    assert set(strategies.keys()) == {"full_kv", "sliding_window", "hybrid_memory"}
    for name in ("full_kv", "sliding_window", "hybrid_memory"):
        assert set(strategies[name]["per_task"].keys()) == expected_tasks
        assert "efficiency" in strategies[name]
        assert "stale_distractor_rate" in strategies[name]["per_task"]["variable_tracking"]

    # hybrid_memory should outperform sliding_window on long-range fact/Vietnamese/JSON recall
    assert (
        strategies["hybrid_memory"]["per_task"]["common_fact_recall"]["term_recall"]
        > strategies["sliding_window"]["per_task"]["common_fact_recall"]["term_recall"]
    )
    assert (
        strategies["hybrid_memory"]["per_task"]["vietnamese_fact_recall"]["term_recall"]
        > strategies["sliding_window"]["per_task"]["vietnamese_fact_recall"]["term_recall"]
    )
    assert (
        strategies["hybrid_memory"]["per_task"]["json_tool_call_state"]["term_recall"]
        > strategies["sliding_window"]["per_task"]["json_tool_call_state"]["term_recall"]
    )
    assert strategies["hybrid_memory"]["efficiency"]["max_disk_db_bytes"] > 0

    md = format_markdown_report(report)
    assert "common_fact_recall" in md
    assert "vietnamese_fact_recall" in md
    assert "variable_tracking" in md
