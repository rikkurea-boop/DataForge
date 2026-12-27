"""Unit tests for Colab HF_TOKEN forwarding/redaction and T5Gemma2/VoxNexus Seq2Seq helpers."""

from __future__ import annotations

import ast
from pathlib import Path

from dataforge_workbench.studio.finetune import FinetuneJobConfig, _render_seq2seq_training_script
from dataforge_workbench.studio.finetune_templates import (
    encode_tagged_seq2seq_source,
    is_seq2seq_translation_model,
    resolve_flores_lang_tag_ids,
)
from dataforge_workbench.studio.service import StudioService


class _FakeFloresTokenizer:
    bos_token_id = 2
    eos_token_id = 1
    unk_token_id = 3

    _map = {
        "<src=jpn_Jpan>": 128179,
        "<tgt=vie_Latn>": 128214,
    }

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._map.get(tok, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = False, truncation: bool = True, max_length: int = 256):
        assert add_special_tokens is False
        return [100 + i for i in range(min(len(text), max_length))]


def test_voxnexus_and_t5gemma2_detected_as_seq2seq() -> None:
    assert is_seq2seq_translation_model("voxnexusai/VoxNexus-MT-0.6B") is True
    assert is_seq2seq_translation_model("google/t5gemma-2-1b-1b") is True
    assert is_seq2seq_translation_model("org/custom-t5gemma2-mt") is True
    assert is_seq2seq_translation_model("Qwen/Qwen2.5-3B-Instruct") is False


def test_flores_tag_encoding_matches_voxnexus_contract() -> None:
    tok = _FakeFloresTokenizer()
    assert resolve_flores_lang_tag_ids(tok, "jpn_Jpan", "vie_Latn") == (128179, 128214)
    assert resolve_flores_lang_tag_ids(tok, "ja", "vi") is None
    encoded = encode_tagged_seq2seq_source(tok, "abc", "jpn_Jpan", "vie_Latn", max_len=32)
    assert encoded == [2, 128179, 128214, 100, 101, 102, 1]


def test_rendered_seq2seq_script_for_voxnexus_is_ast_valid() -> None:
    cfg = FinetuneJobConfig(
        base_model="voxnexusai/VoxNexus-MT-0.6B",
        output_name="voxnexus_ja_vi_test",
        sft_jsonl_path="dataset.jsonl",
        src_lang="jpn_Jpan",
        tgt_lang="vie_Latn",
    )
    script = _render_seq2seq_training_script(cfg, execution_mode="colab_api", dataset_path="dataset.jsonl")
    ast.parse(script)
    assert "def resolve_flores_lang_tag_ids" in script
    assert "def encode_tagged_seq2seq_source" in script
    assert 'f"<src={src_lang}>"' in script


def test_colab_hf_env_preamble_and_output_scrubbing(tmp_path: Path) -> None:
    svc = StudioService(tmp_path / "ws")
    preamble, secret = svc._colab_hf_env_preamble()
    assert preamble == ""
    assert secret == ""

    fake_tok = "hf_synthetic_test_token_123456"
    svc._read_hf_token = lambda: fake_tok  # type: ignore[method-assign]
    preamble, secret = svc._colab_hf_env_preamble()
    assert "os.environ.setdefault('HF_TOKEN'" in preamble or "_df_os.environ.setdefault('HF_TOKEN'" in preamble
    assert "del _df_hf, _df_os" in preamble
    assert secret == fake_tok
    assert fake_tok not in svc._scrub_hf_secret(f"leaked={fake_tok}", secret)
    assert "[REDACTED_HF_TOKEN]" in svc._scrub_hf_secret(f"leaked={fake_tok}", secret)
