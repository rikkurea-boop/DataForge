"""Compression Recipe Learner & Cloning engine for DataForge Model Format Converter.

Pure Python stdlib implementation:
- Built-in SOTA mixed-precision recipes (GGUF dynamic/imatrix & MLX mixed-bit).
- Binary GGUF v2/v3 header & tensor-type inspector (struct-based, zero external deps).
- MLX / HuggingFace quantized directory inspector (`config.json` + `.safetensors` headers).
- README / Model Card fallback parser (`--tensor-type` flags & JSON quantization specs).
- Cross-depth recipe adaptation (`adapt_recipe_for_target`) for transferring layer rules
  across models with different layer counts.
- Atomic local JSON recipe persistence with path-traversal protection.
"""

from __future__ import annotations

import json
import os
import re
import struct
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Mapping

# ---------------------------------------------------------------------------
# GGML type ID mapping (GGUF v2/v3 specification)
# ---------------------------------------------------------------------------

GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    29: "IQ1_M",
    30: "BF16",
}

# GGUF metadata value type IDs -> fixed byte size (None for variable-length)
_GGUF_FIXED_SIZES: dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}

_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9

_MAX_GGUF_STRING_BYTES = 16 * 1024 * 1024
_MAX_GGUF_TENSORS = 2_000_000
_MAX_GGUF_KV = 1_000_000
_MAX_GGUF_ARRAY_COUNT = 10_000_000
_MAX_GGUF_DIMS = 16
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024

_GGUF_FILE_TYPE_TO_QUANT: dict[int, str] = {
    1: "F16",
    7: "Q8_0",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    25: "IQ4_NL",
    30: "IQ4_XS",
    32: "BF16",
}

_GGUF_CANONICAL_BASE_QUANT: dict[str, str] = {
    "Q4_K": "Q4_K_M",
    "Q5_K": "Q5_K_M",
    "Q5_0": "Q5_K_M",
    "Q4_0": "Q4_K_M",
}

_SAFE_RECIPE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_GGUF_BLOCK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_HF_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.(.+)$")

# Role classification for GGUF tensor suffixes (ordered most-specific first)
_GGUF_ROLE_SPEC: tuple[tuple[str, str, str], ...] = (
    ("token_embd", "embedding", r"token_embd\.weight"),
    ("output", "lm_head", r"output\.weight"),
    ("ffn_gate_inp", "router", r"ffn_gate_inp\.weight"),
    ("ffn_gate_shexp", "shared_expert", r"ffn_gate_shexp\.weight"),
    ("ffn_up_shexp", "shared_expert", r"ffn_up_shexp\.weight"),
    ("ffn_down_shexp", "shared_expert", r"ffn_down_shexp\.weight"),
    ("attn_q", "attn_q", r"attn_q\.weight"),
    ("attn_k", "attn_k", r"attn_k\.weight"),
    ("attn_v", "attn_v", r"attn_v\.weight"),
    ("attn_output", "attn_o", r"attn_output\.weight"),
    ("ffn_gate", "ffn_gate", r"ffn_gate\.weight"),
    ("ffn_up", "ffn_up", r"ffn_up\.weight"),
    ("ffn_down", "ffn_down", r"ffn_down\.weight"),
)

_NORM_OR_BIAS_HINTS = (
    "norm",
    ".bias",
    "rope_freqs",
    "rotary_emb",
)

# Canonical MLX module name extraction
_MLX_ROLE_TO_KEY: dict[str, str] = {
    "embedding": "embed_tokens",
    "lm_head": "lm_head",
    "attn_q": "q_proj",
    "attn_k": "k_proj",
    "attn_v": "v_proj",
    "attn_o": "o_proj",
    "ffn_gate": "gate_proj",
    "ffn_up": "up_proj",
    "ffn_down": "down_proj",
    "router": "gate",
    "shared_expert": "shared_expert",
}


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LayerQuantRule:
    """Single per-role or depth-scoped quantization override rule."""

    pattern: str
    role: str
    quant_type: str
    bits: int | None = None
    group_size: int | None = None
    depth_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.depth_range is not None:
            start, end = float(self.depth_range[0]), float(self.depth_range[1])
            self.depth_range = (start, end)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pattern": self.pattern,
            "role": self.role,
            "quant_type": self.quant_type,
            "bits": self.bits,
            "group_size": self.group_size,
            "depth_range": list(self.depth_range) if self.depth_range is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LayerQuantRule:
        raw_depth = data.get("depth_range")
        depth_range: tuple[float, float] | None = None
        if raw_depth is not None:
            if not isinstance(raw_depth, (list, tuple)) or len(raw_depth) != 2:
                raise ValueError(f"Invalid depth_range: {raw_depth!r}")
            depth_range = (float(raw_depth[0]), float(raw_depth[1]))
        bits_raw = data.get("bits")
        group_raw = data.get("group_size")
        return cls(
            pattern=str(data["pattern"]),
            role=str(data.get("role", "default")),
            quant_type=str(data["quant_type"]),
            bits=int(bits_raw) if bits_raw is not None else None,
            group_size=int(group_raw) if group_raw is not None else None,
            depth_range=depth_range,
        )


@dataclass(slots=True)
class CompressionRecipe:
    """Transferable mixed-precision compression recipe."""

    id: str
    name: str
    target_format: str
    base_quantization: str
    group_size: int | None = None
    use_imatrix: bool = False
    source_kind: str = "builtin"
    source_num_layers: int | None = None
    rules: list[LayerQuantRule] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    builtin: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "target_format": self.target_format,
            "base_quantization": self.base_quantization,
            "group_size": self.group_size,
            "use_imatrix": self.use_imatrix,
            "source_kind": self.source_kind,
            "source_num_layers": self.source_num_layers,
            "rules": [r.to_dict() for r in self.rules],
            "metadata": dict(self.metadata),
            "description": self.description,
            "builtin": self.builtin,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CompressionRecipe:
        rules_raw = data.get("rules", [])
        rules = [
            r if isinstance(r, LayerQuantRule) else LayerQuantRule.from_dict(r)
            for r in rules_raw
        ]
        group_raw = data.get("group_size")
        layers_raw = data.get("source_num_layers")
        meta_raw = data.get("metadata")
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            target_format=str(data["target_format"]),
            base_quantization=str(data["base_quantization"]),
            group_size=int(group_raw) if group_raw is not None else None,
            use_imatrix=bool(data.get("use_imatrix", False)),
            source_kind=str(data.get("source_kind", "builtin")),
            source_num_layers=int(layers_raw) if layers_raw is not None else None,
            rules=rules,
            metadata=dict(meta_raw) if isinstance(meta_raw, Mapping) else {},
            description=str(data.get("description", "")),
            builtin=bool(data.get("builtin", False)),
        )


# ---------------------------------------------------------------------------
# Built-in SOTA High-Quality Recipes
# ---------------------------------------------------------------------------

BUILTIN_RECIPES: dict[str, CompressionRecipe] = {
    "unsloth_dynamic_q4": CompressionRecipe(
        id="unsloth_dynamic_q4",
        name="Unsloth Dynamic Q4_K_M (Mixed-Precision + imatrix)",
        target_format="gguf",
        base_quantization="Q4_K_M",
        use_imatrix=True,
        source_kind="builtin",
        rules=[
            LayerQuantRule(
                pattern=r"token_embd\.weight",
                role="embedding",
                quant_type="q6_k",
                bits=6,
            ),
            LayerQuantRule(
                pattern=r"output\.weight",
                role="lm_head",
                quant_type="q6_k",
                bits=6,
            ),
            LayerQuantRule(
                pattern=r"attn_v\.weight",
                role="attn_v",
                quant_type="q6_k",
                bits=6,
            ),
            LayerQuantRule(
                pattern=r"ffn_down\.weight",
                role="ffn_down",
                quant_type="q5_k",
                bits=5,
            ),
            LayerQuantRule(
                pattern=r"ffn_gate_inp\.weight",
                role="router",
                quant_type="f32",
                bits=32,
            ),
            LayerQuantRule(
                pattern=r"blk\.\d+\.",
                role="edge_layer",
                quant_type="q6_k",
                bits=6,
                depth_range=(0.0, 0.08),
            ),
            LayerQuantRule(
                pattern=r"blk\.\d+\.",
                role="edge_layer",
                quant_type="q6_k",
                bits=6,
                depth_range=(0.92, 1.0),
            ),
        ],
        description=(
            "Dynamic mixed-precision GGUF Q4_K_M recipe preserving embeddings, "
            "LM head, attention V, MoE routers, FFN down projections, and edge "
            "layers at higher precision with importance matrix calibration."
        ),
        builtin=True,
    ),
    "sota_iq4_xs_imatrix": CompressionRecipe(
        id="sota_iq4_xs_imatrix",
        name="SOTA IQ4_XS + imatrix (High Quality / Compact)",
        target_format="gguf",
        base_quantization="IQ4_XS",
        use_imatrix=True,
        source_kind="builtin",
        rules=[
            LayerQuantRule(
                pattern=r"token_embd\.weight",
                role="embedding",
                quant_type="q6_k",
                bits=6,
            ),
            LayerQuantRule(
                pattern=r"output\.weight",
                role="lm_head",
                quant_type="q6_k",
                bits=6,
            ),
            LayerQuantRule(
                pattern=r"attn_v\.weight",
                role="attn_v",
                quant_type="q6_k",
                bits=6,
            ),
            LayerQuantRule(
                pattern=r"ffn_gate_inp\.weight",
                role="router",
                quant_type="f32",
                bits=32,
            ),
        ],
        description=(
            "Importance-matrix calibrated IQ4_XS recipe keeping sensitive "
            "embeddings, LM head, attention V, and MoE routers at elevated precision."
        ),
        builtin=True,
    ),
    "mlx_mixed_high_quality": CompressionRecipe(
        id="mlx_mixed_high_quality",
        name="MLX Mixed-Bit High Quality (4-bit Base + 6/8-bit Sensitive)",
        target_format="mlx",
        base_quantization="4-bit",
        group_size=64,
        use_imatrix=False,
        source_kind="builtin",
        rules=[
            LayerQuantRule(
                pattern="embed_tokens",
                role="embedding",
                quant_type="6-bit",
                bits=6,
                group_size=64,
            ),
            LayerQuantRule(
                pattern="lm_head",
                role="lm_head",
                quant_type="8-bit",
                bits=8,
                group_size=64,
            ),
            LayerQuantRule(
                pattern="v_proj",
                role="attn_v",
                quant_type="6-bit",
                bits=6,
                group_size=64,
            ),
            LayerQuantRule(
                pattern="o_proj",
                role="attn_o",
                quant_type="6-bit",
                bits=6,
                group_size=64,
            ),
            LayerQuantRule(
                pattern="edge_layers",
                role="edge_layer",
                quant_type="6-bit",
                bits=6,
                group_size=64,
                depth_range=(0.0, 0.08),
            ),
            LayerQuantRule(
                pattern="edge_layers",
                role="edge_layer",
                quant_type="6-bit",
                bits=6,
                group_size=64,
                depth_range=(0.92, 1.0),
            ),
        ],
        description=(
            "Apple Silicon MLX mixed-bit recipe using 4-bit base weights while "
            "protecting embed_tokens, lm_head, v_proj, o_proj, and edge layers."
        ),
        builtin=True,
    ),
    "mlx_q6_near_lossless": CompressionRecipe(
        id="mlx_q6_near_lossless",
        name="MLX 6-bit Near-Lossless (8-bit LM Head)",
        target_format="mlx",
        base_quantization="6-bit",
        group_size=64,
        use_imatrix=False,
        source_kind="builtin",
        rules=[
            LayerQuantRule(
                pattern="lm_head",
                role="lm_head",
                quant_type="8-bit",
                bits=8,
                group_size=64,
            ),
        ],
        description=(
            "Near-lossless 6-bit MLX quantization with group_size=64 and "
            "8-bit LM head for minimal perplexity degradation."
        ),
        builtin=True,
    ),
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("._-")
    if not slug:
        slug = "learned_recipe"
    if not slug[0].isalnum():
        slug = f"r_{slug}"
    return slug[:120]


def _validate_recipe_id(recipe_id: str) -> str:
    if (
        not isinstance(recipe_id, str)
        or not recipe_id
        or ".." in recipe_id
        or "/" in recipe_id
        or "\\" in recipe_id
        or "\x00" in recipe_id
        or not _SAFE_RECIPE_ID_RE.match(recipe_id)
    ):
        raise ValueError(
            f"Invalid recipe_id {recipe_id!r}: must match {_SAFE_RECIPE_ID_RE.pattern} "
            "and contain no path separators or traversal sequences."
        )
    return recipe_id


def _infer_bits_from_quant_type(quant_type: str) -> int | None:
    q = quant_type.strip().lower()
    m = re.match(r"^(\d+)[-_]?bit$", q)
    if m:
        return int(m.group(1))
    if q in ("f32", "fp32", "float32"):
        return 32
    if q in ("f16", "fp16", "float16", "bf16", "bfloat16"):
        return 16
    if q in ("fp8", "f8", "f8_e4m3", "f8_e5m2"):
        return 8
    m_q = re.match(r"^i?q(\d+)", q)
    if m_q:
        return int(m_q.group(1))
    return None


def _is_norm_or_bias(tensor_name: str) -> bool:
    low = tensor_name.lower()
    return any(hint in low for hint in _NORM_OR_BIAS_HINTS)


# ---------------------------------------------------------------------------
# Pure-stdlib GGUF v2/v3 binary header & tensor table parser
# ---------------------------------------------------------------------------


def _read_exact(fp: BinaryIO, n: int) -> bytes:
    data = fp.read(n)
    if len(data) != n:
        raise ValueError(f"Unexpected EOF while reading GGUF header (needed {n} bytes, got {len(data)})")
    return data


def _read_gguf_string(fp: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fp, 8))
    if length > _MAX_GGUF_STRING_BYTES:
        raise ValueError(f"GGUF string length exceeds safety limit: {length}")
    raw = _read_exact(fp, length)
    return raw.decode("utf-8", errors="replace")


def _skip_gguf_value(fp: BinaryIO, vtype: int, file_size: int | None = None) -> None:
    fixed = _GGUF_FIXED_SIZES.get(vtype)
    if fixed is not None:
        fp.seek(fixed, os.SEEK_CUR)
        return
    if vtype == _GGUF_TYPE_STRING:
        (length,) = struct.unpack("<Q", _read_exact(fp, 8))
        if length > _MAX_GGUF_STRING_BYTES:
            raise ValueError(f"GGUF string length exceeds safety limit: {length}")
        if file_size is not None and fp.tell() + length > file_size:
            raise ValueError(f"Malformed GGUF string length: {length}")
        fp.seek(length, os.SEEK_CUR)
        return
    if vtype == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fp, 12))
        if count > _MAX_GGUF_ARRAY_COUNT:
            raise ValueError(f"Malformed GGUF array length: {count}")
        elem_fixed = _GGUF_FIXED_SIZES.get(elem_type)
        if elem_fixed is not None:
            skip_bytes = elem_fixed * count
            if file_size is not None and (skip_bytes > file_size or fp.tell() + skip_bytes > file_size):
                raise ValueError(f"Malformed GGUF array length: {count}")
            fp.seek(skip_bytes, os.SEEK_CUR)
            return
        if count > _MAX_GGUF_KV:
            raise ValueError(f"Malformed GGUF array length: {count}")
        for _ in range(count):
            _skip_gguf_value(fp, elem_type, file_size=file_size)
        return
    raise ValueError(f"Unknown GGUF metadata value type: {vtype}")


def _read_gguf_scalar(fp: BinaryIO, vtype: int, file_size: int | None = None) -> Any:
    if vtype == _GGUF_TYPE_STRING:
        return _read_gguf_string(fp)
    fmt_map = {
        0: "<B",
        1: "<b",
        2: "<H",
        3: "<h",
        4: "<I",
        5: "<i",
        6: "<f",
        7: "<?",
        10: "<Q",
        11: "<q",
        12: "<d",
    }
    fmt = fmt_map.get(vtype)
    if fmt is not None:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, _read_exact(fp, size))[0]
    _skip_gguf_value(fp, vtype, file_size=file_size)
    return None


@dataclass(slots=True)
class _GGUFTensorInfo:
    name: str
    n_dims: int
    dims: tuple[int, ...]
    ggml_type_id: int
    ggml_type_name: str
    offset: int


def _parse_gguf_file(gguf_path: Path) -> tuple[dict[str, Any], list[_GGUFTensorInfo]]:
    file_size = gguf_path.stat().st_size
    with gguf_path.open("rb") as fp:
        magic = _read_exact(fp, 4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file (bad magic {magic!r}): {gguf_path.name}")
        version, tensor_count, metadata_kv_count = struct.unpack("<IQQ", _read_exact(fp, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {gguf_path.name}")
        if tensor_count > _MAX_GGUF_TENSORS:
            raise ValueError(f"GGUF tensor_count exceeds safety limit: {tensor_count}")
        if metadata_kv_count > _MAX_GGUF_KV:
            raise ValueError(f"GGUF metadata_kv_count exceeds safety limit: {metadata_kv_count}")

        meta: dict[str, Any] = {
            "gguf_version": version,
            "tensor_count": tensor_count,
        }
        for _ in range(metadata_kv_count):
            key = _read_gguf_string(fp)
            (vtype,) = struct.unpack("<I", _read_exact(fp, 4))
            if (
                key in (
                    "general.architecture",
                    "general.name",
                    "general.file_type",
                    "general.quantization_version",
                )
                or key.endswith(".block_count")
            ):
                val = _read_gguf_scalar(fp, vtype, file_size=file_size)
                if val is not None:
                    meta[key] = val
            else:
                _skip_gguf_value(fp, vtype, file_size=file_size)

        tensors: list[_GGUFTensorInfo] = []
        for _ in range(tensor_count):
            tname = _read_gguf_string(fp)
            (n_dims,) = struct.unpack("<I", _read_exact(fp, 4))
            if n_dims > _MAX_GGUF_DIMS:
                raise ValueError(f"GGUF tensor {tname!r} has excessive n_dims={n_dims}")
            dims = struct.unpack(f"<{n_dims}Q", _read_exact(fp, 8 * n_dims)) if n_dims else ()
            ggml_type_id, offset = struct.unpack("<IQ", _read_exact(fp, 12))
            type_name = GGML_TYPE_NAMES.get(ggml_type_id, f"TYPE_{ggml_type_id}")
            tensors.append(
                _GGUFTensorInfo(
                    name=tname,
                    n_dims=n_dims,
                    dims=dims,
                    ggml_type_id=ggml_type_id,
                    ggml_type_name=type_name,
                    offset=offset,
                )
            )
    return meta, tensors


def _classify_gguf_tensor(tensor_name: str) -> tuple[int | None, str, str] | None:
    """Return (block_idx_or_None, role, pattern) for a known GGUF weight tensor."""
    m = _GGUF_BLOCK_RE.match(tensor_name)
    block_idx: int | None = None
    suffix = tensor_name
    if m:
        block_idx = int(m.group(1))
        suffix = m.group(2)

    for prefix, role, pattern in _GGUF_ROLE_SPEC:
        if suffix == f"{prefix}.weight" or suffix.startswith(f"{prefix}_"):
            if suffix.endswith(".weight"):
                return block_idx, role, pattern
    return None


def _learn_from_gguf(
    gguf_files: list[Path],
    *,
    recipe_id: str | None = None,
    name: str | None = None,
) -> CompressionRecipe:
    all_tensors: list[_GGUFTensorInfo] = []
    merged_meta: dict[str, Any] = {}
    for gf in gguf_files:
        meta, tensors = _parse_gguf_file(gf)
        if not merged_meta:
            merged_meta = dict(meta)
        all_tensors.extend(tensors)

    if not all_tensors:
        raise ValueError(f"No tensors found in GGUF source: {gguf_files[0].name}")

    arch = str(merged_meta.get("general.architecture", ""))
    num_layers: int | None = None
    if arch and f"{arch}.block_count" in merged_meta:
        try:
            num_layers = int(merged_meta[f"{arch}.block_count"])
        except (TypeError, ValueError):
            num_layers = None

    max_block_idx = -1
    for t in all_tensors:
        m = _GGUF_BLOCK_RE.match(t.name)
        if m:
            max_block_idx = max(max_block_idx, int(m.group(1)))
    if num_layers is None and max_block_idx >= 0:
        num_layers = max_block_idx + 1

    # Compute dominant base quant across non-norm 2D+ weights
    weight_type_counts: Counter[str] = Counter()
    for t in all_tensors:
        if t.n_dims >= 2 and not _is_norm_or_bias(t.name):
            weight_type_counts[t.ggml_type_name] += 1
    if not weight_type_counts:
        for t in all_tensors:
            if not _is_norm_or_bias(t.name):
                weight_type_counts[t.ggml_type_name] += 1
    if not weight_type_counts:
        for t in all_tensors:
            weight_type_counts[t.ggml_type_name] += 1

    dominant_tensor_quant = weight_type_counts.most_common(1)[0][0]
    raw_file_type = merged_meta.get("general.file_type")
    mapped_file_type: str | None = None
    if isinstance(raw_file_type, int) and not isinstance(raw_file_type, bool):
        mapped_file_type = _GGUF_FILE_TYPE_TO_QUANT.get(raw_file_type)
    base_quant = mapped_file_type or _GGUF_CANONICAL_BASE_QUANT.get(
        dominant_tensor_quant, dominant_tensor_quant
    )

    # Collect per-role and per-layer statistics
    global_role_types: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    block_role_types: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
    layer_all_types: dict[int, dict[str, tuple[str, str]]] = defaultdict(dict)

    for t in all_tensors:
        if _is_norm_or_bias(t.name):
            continue
        classified = _classify_gguf_tensor(t.name)
        if classified is None:
            continue
        block_idx, role, pattern = classified
        if block_idx is None:
            global_role_types[(role, pattern)][t.ggml_type_name] += 1
        else:
            block_role_types[(role, pattern)][block_idx] = t.ggml_type_name
            layer_all_types[block_idx][pattern] = (role, t.ggml_type_name)

    rules: list[LayerQuantRule] = []
    globally_overridden_patterns: set[str] = set()

    # 1) Non-block global roles (embedding, lm_head)
    for (role, pattern), counts in global_role_types.items():
        dominant = counts.most_common(1)[0][0]
        if dominant != dominant_tensor_quant:
            q_lower = dominant.lower()
            rules.append(
                LayerQuantRule(
                    pattern=pattern,
                    role=role,
                    quant_type=q_lower,
                    bits=_infer_bits_from_quant_type(q_lower),
                )
            )
            globally_overridden_patterns.add(pattern)

    # 2) Block-level roles that consistently differ from base across layers
    for (role, pattern), idx_map in block_role_types.items():
        if not idx_map:
            continue
        counts = Counter(idx_map.values())
        dominant, dom_count = counts.most_common(1)[0]
        total = len(idx_map)
        # Emit a global role rule if a strict majority of occurrences use this non-base quant
        if dominant != dominant_tensor_quant and dom_count * 2 > total:
            q_lower = dominant.lower()
            rules.append(
                LayerQuantRule(
                    pattern=pattern,
                    role=role,
                    quant_type=q_lower,
                    bits=_infer_bits_from_quant_type(q_lower),
                )
            )
            globally_overridden_patterns.add(pattern)

    # 3) Edge-layer precision elevation (front & back contiguous layers differing from base)
    if num_layers and num_layers >= 2:
        # Inspect remaining (non-globally-overridden) deviations per layer
        layer_deviations: dict[int, list[tuple[str, str, str]]] = {}
        for idx in range(num_layers):
            entries = layer_all_types.get(idx, {})
            devs = [
                (pat, role, qtype)
                for pat, (role, qtype) in entries.items()
                if pat not in globally_overridden_patterns and qtype != dominant_tensor_quant
            ]
            if devs:
                layer_deviations[idx] = devs

        def _extract_edge_rules(edge_indices: list[int], is_front: bool) -> None:
            if not edge_indices:
                return
            # Group by quant_type and check whether whole-layer or specific-pattern elevated
            # Check if every elevated layer in this edge shares the same elevated quant across
            # all its non-overridden tensors
            whole_layer_quants: set[str] = set()
            whole_layer = True
            for idx in edge_indices:
                non_global_total = sum(
                    1 for pat in layer_all_types.get(idx, {}) if pat not in globally_overridden_patterns
                )
                devs = layer_deviations.get(idx, [])
                if not devs or len(devs) < non_global_total:
                    whole_layer = False
                    break
                qset = {q for _, _, q in devs}
                if len(qset) != 1:
                    whole_layer = False
                    break
                whole_layer_quants.update(qset)

            if is_front:
                depth_range = (0.0, round(len(edge_indices) / num_layers, 4))
            else:
                depth_range = (round((num_layers - len(edge_indices)) / num_layers, 4), 1.0)

            if whole_layer and len(whole_layer_quants) == 1:
                q_lower = next(iter(whole_layer_quants)).lower()
                rules.append(
                    LayerQuantRule(
                        pattern=r"blk\.\d+\.",
                        role="edge_layer",
                        quant_type=q_lower,
                        bits=_infer_bits_from_quant_type(q_lower),
                        depth_range=depth_range,
                    )
                )
                return

            # Role-specific edge elevation (e.g. blk.0.attn_v.weight=q6_k)
            pat_quants: dict[str, Counter[str]] = defaultdict(Counter)
            for idx in edge_indices:
                for pat, _role, qtype in layer_deviations.get(idx, []):
                    pat_quants[pat][qtype] += 1
            for pat, qcounts in pat_quants.items():
                dom_q = qcounts.most_common(1)[0][0].lower()
                rules.append(
                    LayerQuantRule(
                        pattern=pat,
                        role="edge_layer",
                        quant_type=dom_q,
                        bits=_infer_bits_from_quant_type(dom_q),
                        depth_range=depth_range,
                    )
                )

        # Contiguous front edge (max 25% of layers or at least layer 0)
        max_edge = max(1, num_layers // 4)
        front_edge: list[int] = []
        for idx in range(max_edge):
            if idx in layer_deviations:
                front_edge.append(idx)
            else:
                break

        back_edge: list[int] = []
        for idx in range(num_layers - 1, max(num_layers - 1 - max_edge, len(front_edge) - 1), -1):
            if idx in layer_deviations and idx not in front_edge:
                back_edge.append(idx)
            else:
                break
        back_edge.reverse()

        _extract_edge_rules(front_edge, is_front=True)
        _extract_edge_rules(back_edge, is_front=False)

    stem = gguf_files[0].stem
    rid = _validate_recipe_id(recipe_id) if recipe_id else _slugify(f"learned_{stem}")
    rname = name or str(merged_meta.get("general.name") or f"Learned GGUF ({stem})")

    return CompressionRecipe(
        id=rid,
        name=rname,
        target_format="gguf",
        base_quantization=base_quant,
        group_size=None,
        use_imatrix=base_quant.startswith("IQ"),
        source_kind="gguf",
        source_num_layers=num_layers,
        rules=rules,
        metadata={
            "architecture": arch or "unknown",
            "gguf_version": merged_meta.get("gguf_version"),
            "tensor_count": len(all_tensors),
            "tensor_type_distribution": dict(weight_type_counts),
        },
        description=f"Learned from GGUF model ({base_quant} base, {len(rules)} override rules).",
        builtin=False,
    )


# ---------------------------------------------------------------------------
# Pure-stdlib Safetensors header & MLX / HF directory inspector
# ---------------------------------------------------------------------------


def _read_safetensors_header(st_path: Path) -> dict[str, Any]:
    with st_path.open("rb") as fp:
        raw_len = fp.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header in {st_path.name}")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"Invalid safetensors header length ({header_len}) in {st_path.name}")
        header_bytes = fp.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors JSON header in {st_path.name}")
    parsed = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Safetensors header is not a JSON object in {st_path.name}")
    return parsed


def _classify_hf_module_name(module_name: str) -> tuple[int | None, str, str]:
    """Return (layer_idx_or_None, role, canonical_pattern) for an HF/MLX module or tensor name."""
    clean = module_name
    for suffix in (".weight", ".scales", ".biases", ".qweight"):
        if clean.endswith(suffix):
            clean = clean[: -len(suffix)]
            break

    layer_idx: int | None = None
    tail = clean
    m = _HF_LAYER_RE.search(clean)
    if m:
        layer_idx = int(m.group(1))
        tail = m.group(2)

    low = clean.lower()
    if "embed_tokens" in low or "wte" in low or "tok_embeddings" in low:
        return None, "embedding", "embed_tokens"
    if "lm_head" in low or low == "output":
        return None, "lm_head", "lm_head"

    last_part = tail.rsplit(".", 1)[-1]
    role_map = {
        "q_proj": "attn_q",
        "k_proj": "attn_k",
        "v_proj": "attn_v",
        "o_proj": "attn_o",
        "gate_proj": "ffn_gate",
        "up_proj": "ffn_up",
        "down_proj": "ffn_down",
        "gate": "router",
        "router": "router",
    }
    role = role_map.get(last_part, "default")
    return layer_idx, role, last_part


def _learn_from_config_dir(
    model_dir: Path,
    *,
    recipe_id: str | None = None,
    name: str | None = None,
) -> CompressionRecipe | None:
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        return None

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read config.json: {exc}") from exc

    if not isinstance(config, dict):
        raise ValueError("config.json must contain a JSON object")

    quant_mlx = config.get("quantization")
    quant_hf = config.get("quantization_config")
    if not isinstance(quant_mlx, Mapping) and not isinstance(quant_hf, Mapping):
        return None

    num_layers_raw = (
        config.get("num_hidden_layers")
        or config.get("n_layer")
        or config.get("num_layers")
    )
    num_layers = int(num_layers_raw) if isinstance(num_layers_raw, int) else None
    arch_list = config.get("architectures")
    arch = (
        str(arch_list[0])
        if isinstance(arch_list, list) and arch_list
        else str(config.get("model_type", "unknown"))
    )

    # Determine MLX vs HF quant
    is_mlx = isinstance(quant_mlx, Mapping) or (
        isinstance(quant_hf, Mapping)
        and "bits" in quant_hf
        and "group_size" in quant_hf
        and not quant_hf.get("quant_method")
    )

    rules: list[LayerQuantRule] = []
    seen_rule_keys: set[tuple[str, str, tuple[float, float] | None]] = set()

    def _add_rule(rule: LayerQuantRule) -> None:
        key = (rule.pattern, rule.quant_type, rule.depth_range)
        if key not in seen_rule_keys:
            seen_rule_keys.add(key)
            rules.append(rule)

    if is_mlx:
        qcfg = quant_mlx if isinstance(quant_mlx, Mapping) else quant_hf
        assert isinstance(qcfg, Mapping)
        base_bits = int(qcfg.get("bits", 4))
        base_group_size = int(qcfg["group_size"]) if qcfg.get("group_size") is not None else 64
        base_quant = f"{base_bits}-bit"
        target_format = "mlx"
        source_kind = "mlx_dir"

        # Collect per-layer overrides embedded in config["quantization"]
        # (mlx-lm stores module paths as keys mapped to {"bits": ..., "group_size": ...}
        #  or under "overrides" / "layer_bits")
        override_entries: dict[str, Mapping[str, Any] | int] = {}
        reserved_keys = {"bits", "group_size", "mode", "quant_method"}
        for k, v in qcfg.items():
            if k in reserved_keys:
                continue
            if k in ("overrides", "layer_bits") and isinstance(v, Mapping):
                for sub_k, sub_v in v.items():
                    override_entries[str(sub_k)] = sub_v
            elif isinstance(v, Mapping) and "bits" in v:
                override_entries[str(k)] = v

        # Inspect override entries
        edge_layer_bits: dict[int, list[int]] = defaultdict(list)
        role_override_bits: dict[tuple[str, str], list[int]] = defaultdict(list)
        for mod_path, spec in override_entries.items():
            if isinstance(spec, Mapping):
                obits = int(spec.get("bits", base_bits))
                ogroup = int(spec["group_size"]) if spec.get("group_size") is not None else base_group_size
            elif isinstance(spec, int):
                obits = spec
                ogroup = base_group_size
            else:
                continue
            if obits == base_bits:
                continue
            layer_idx, role, pat = _classify_hf_module_name(mod_path)
            if layer_idx is None:
                _add_rule(
                    LayerQuantRule(
                        pattern=pat,
                        role=role,
                        quant_type=f"{obits}-bit",
                        bits=obits,
                        group_size=ogroup,
                    )
                )
            else:
                edge_layer_bits[layer_idx].append(obits)
                role_override_bits[(role, pat)].append(obits)

        # Also inspect safetensors headers for unquantized sensitive tensors (e.g. lm_head/embed_tokens)
        st_tensors: dict[str, str] = {}
        for st_file in sorted(model_dir.glob("*.safetensors")):
            try:
                hdr = _read_safetensors_header(st_file)
            except ValueError:
                continue
            for tname, tinfo in hdr.items():
                if tname == "__metadata__" or not isinstance(tinfo, Mapping):
                    continue
                st_tensors[tname] = str(tinfo.get("dtype", ""))

        if st_tensors:
            # Find max layer index if config didn't specify num_layers
            if num_layers is None:
                max_idx = -1
                for tname in st_tensors:
                    m = _HF_LAYER_RE.search(tname)
                    if m:
                        max_idx = max(max_idx, int(m.group(1)))
                if max_idx >= 0:
                    num_layers = max_idx + 1

            quantized_prefixes = {
                tname[: -len(".scales")]
                for tname in st_tensors
                if tname.endswith(".scales")
            }
            for tname, dtype in st_tensors.items():
                if not tname.endswith(".weight") or _is_norm_or_bias(tname):
                    continue
                prefix = tname[: -len(".weight")]
                if prefix in quantized_prefixes:
                    continue
                # Unquantized tensor in a quantized MLX directory!
                layer_idx, role, pat = _classify_hf_module_name(tname)
                if layer_idx is None and role in ("embedding", "lm_head"):
                    dtype_bits = _infer_bits_from_quant_type(dtype) or 16
                    if dtype_bits > base_bits:
                        # Only add if no explicit config override already exists for this pattern
                        if not any(r.pattern == pat for r in rules):
                            _add_rule(
                                LayerQuantRule(
                                    pattern=pat,
                                    role=role,
                                    quant_type=dtype.lower() if dtype else f"{dtype_bits}-bit",
                                    bits=dtype_bits,
                                    group_size=None,
                                )
                            )

        # Convert layer-indexed overrides into either global role rules or edge depth_range rules
        if edge_layer_bits:
            if num_layers and num_layers >= 2:
                max_edge = max(1, num_layers // 4)
                front = [i for i in range(max_edge) if i in edge_layer_bits]
                back = [
                    i
                    for i in range(num_layers - max_edge, num_layers)
                    if i in edge_layer_bits and i not in front
                ]
                non_edge = [i for i in edge_layer_bits if i not in front and i not in back]
                if front and not non_edge:
                    fbits = max(b for i in front for b in edge_layer_bits[i])
                    _add_rule(
                        LayerQuantRule(
                            pattern="edge_layers",
                            role="edge_layer",
                            quant_type=f"{fbits}-bit",
                            bits=fbits,
                            group_size=base_group_size,
                            depth_range=(0.0, round(len(front) / num_layers, 4)),
                        )
                    )
                if back and not non_edge:
                    bbits = max(b for i in back for b in edge_layer_bits[i])
                    _add_rule(
                        LayerQuantRule(
                            pattern="edge_layers",
                            role="edge_layer",
                            quant_type=f"{bbits}-bit",
                            bits=bbits,
                            group_size=base_group_size,
                            depth_range=(round((num_layers - len(back)) / num_layers, 4), 1.0),
                        )
                    )
                if non_edge:
                    for (role, pat), blist in role_override_bits.items():
                        obits = Counter(blist).most_common(1)[0][0]
                        _add_rule(
                            LayerQuantRule(
                                pattern=pat,
                                role=role,
                                quant_type=f"{obits}-bit",
                                bits=obits,
                                group_size=base_group_size,
                            )
                        )
            else:
                for (role, pat), blist in role_override_bits.items():
                    obits = Counter(blist).most_common(1)[0][0]
                    _add_rule(
                        LayerQuantRule(
                            pattern=pat,
                            role=role,
                            quant_type=f"{obits}-bit",
                            bits=obits,
                            group_size=base_group_size,
                        )
                    )

        rid = _validate_recipe_id(recipe_id) if recipe_id else _slugify(f"learned_{model_dir.name}")
        rname = name or f"Learned MLX ({model_dir.name})"
        return CompressionRecipe(
            id=rid,
            name=rname,
            target_format=target_format,
            base_quantization=base_quant,
            group_size=base_group_size,
            use_imatrix=False,
            source_kind=source_kind,
            source_num_layers=num_layers,
            rules=rules,
            metadata={
                "architecture": arch,
                "mode": qcfg.get("mode", "affine"),
            },
            description=f"Learned from MLX directory ({base_quant}, group_size={base_group_size}).",
            builtin=False,
        )

    # HF quantized directory (AWQ / GPTQ / FP8 / EXL2 / BnB)
    assert isinstance(quant_hf, Mapping)
    qmethod = str(quant_hf.get("quant_method", "")).lower()
    format_map = {
        "awq": "awq",
        "gptq": "gptq",
        "fp8": "gpu_fp8",
        "fbgemm_fp8": "gpu_fp8",
        "exl2": "exl2",
        "mxfp4": "gpu_fp8",
    }
    target_format = format_map.get(qmethod, "gpu_fp8")
    bits_val = quant_hf.get("bits")
    group_val = quant_hf.get("group_size")
    base_quant = f"{bits_val}-bit" if isinstance(bits_val, int) else (qmethod.upper() or "FP8")

    ignored = quant_hf.get("modules_to_not_convert") or quant_hf.get("ignore") or []
    if isinstance(ignored, list):
        for mod in ignored:
            mod_s = str(mod)
            _, role, pat = _classify_hf_module_name(mod_s)
            _add_rule(
                LayerQuantRule(
                    pattern=pat or mod_s,
                    role=role,
                    quant_type="bf16",
                    bits=16,
                )
            )

    rid = _validate_recipe_id(recipe_id) if recipe_id else _slugify(f"learned_{model_dir.name}")
    rname = name or f"Learned {target_format.upper()} ({model_dir.name})"
    return CompressionRecipe(
        id=rid,
        name=rname,
        target_format=target_format,
        base_quantization=base_quant,
        group_size=int(group_val) if isinstance(group_val, int) else None,
        use_imatrix=False,
        source_kind="hf_quant_dir",
        source_num_layers=num_layers,
        rules=rules,
        metadata={
            "architecture": arch,
            "quant_method": qmethod,
        },
        description=f"Learned from HF quantized directory ({qmethod or target_format}).",
        builtin=False,
    )


# ---------------------------------------------------------------------------
# README / Model Card fallback parser
# ---------------------------------------------------------------------------

_TENSOR_TYPE_FLAG_RE = re.compile(
    r"(?:--tensor-type|-ot)\s+['\"]?([^\s='\"\n]+)=([A-Za-z0-9_]+)['\"]?"
)
_GGUF_QUANT_TOKEN_RE = re.compile(
    r"\b((?:I?Q[1-8]_(?:[K01SMX]|XXS|XS|NL|K_S|K_M|K_L))|Q8_0|F16|BF16|F32)\b"
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _infer_role_from_pattern(pattern: str) -> str:
    low = pattern.lower()
    if "token_embd" in low or "embed_tokens" in low:
        return "embedding"
    if "output" in low and "attn_output" not in low:
        return "lm_head"
    if "lm_head" in low:
        return "lm_head"
    if "ffn_gate_inp" in low or "router" in low:
        return "router"
    if "shexp" in low or "shared_expert" in low:
        return "shared_expert"
    if "attn_v" in low or "v_proj" in low:
        return "attn_v"
    if "attn_output" in low or "o_proj" in low:
        return "attn_o"
    if "attn_q" in low or "q_proj" in low:
        return "attn_q"
    if "attn_k" in low or "k_proj" in low:
        return "attn_k"
    if "ffn_down" in low or "down_proj" in low:
        return "ffn_down"
    if "ffn_gate" in low or "gate_proj" in low:
        return "ffn_gate"
    if "ffn_up" in low or "up_proj" in low:
        return "ffn_up"
    return "default"


def _learn_from_readme(
    readme_path: Path,
    *,
    recipe_id: str | None = None,
    name: str | None = None,
) -> CompressionRecipe:
    text = readme_path.read_text(encoding="utf-8", errors="replace")

    # 1) Look for --tensor-type / -ot flags
    tt_matches = _TENSOR_TYPE_FLAG_RE.findall(text)
    if tt_matches:
        rules: list[LayerQuantRule] = []
        seen: set[tuple[str, str]] = set()
        for pat, qtype in tt_matches:
            q_lower = qtype.lower()
            if (pat, q_lower) in seen:
                continue
            seen.add((pat, q_lower))
            rules.append(
                LayerQuantRule(
                    pattern=pat,
                    role=_infer_role_from_pattern(pat),
                    quant_type=q_lower,
                    bits=_infer_bits_from_quant_type(q_lower),
                )
            )
        # Try to detect base quantization from text (excluding rule quant types if possible)
        q_tokens = _GGUF_QUANT_TOKEN_RE.findall(text)
        base_quant = q_tokens[0] if q_tokens else "Q4_K_M"
        use_imatrix = "imatrix" in text.lower() or base_quant.startswith("IQ")
        stem = readme_path.parent.name if readme_path.name.lower() == "readme.md" else readme_path.stem
        rid = _validate_recipe_id(recipe_id) if recipe_id else _slugify(f"learned_{stem}")
        rname = name or f"Learned Spec ({stem})"
        return CompressionRecipe(
            id=rid,
            name=rname,
            target_format="gguf",
            base_quantization=base_quant,
            group_size=None,
            use_imatrix=use_imatrix,
            source_kind="readme_spec",
            source_num_layers=None,
            rules=rules,
            metadata={"source_file": readme_path.name},
            description=f"Learned from model card flags ({len(rules)} tensor-type rules).",
            builtin=False,
        )

    # 2) Look for JSON quantization blocks inside README
    for m in _JSON_FENCE_RE.finditer(text):
        try:
            blob = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(blob, dict):
            continue
        qcfg = blob.get("quantization") or blob.get("quantization_config") or (
            blob if "bits" in blob and "group_size" in blob else None
        )
        if isinstance(qcfg, Mapping) and "bits" in qcfg:
            base_bits = int(qcfg["bits"])
            group_size = int(qcfg["group_size"]) if qcfg.get("group_size") is not None else 64
            rules = []
            for k, v in qcfg.items():
                if k in ("bits", "group_size", "mode", "quant_method"):
                    continue
                if isinstance(v, Mapping) and "bits" in v:
                    obits = int(v["bits"])
                    _, role, pat = _classify_hf_module_name(str(k))
                    rules.append(
                        LayerQuantRule(
                            pattern=pat,
                            role=role,
                            quant_type=f"{obits}-bit",
                            bits=obits,
                            group_size=int(v.get("group_size", group_size)),
                        )
                    )
            stem = readme_path.parent.name if readme_path.name.lower() == "readme.md" else readme_path.stem
            rid = _validate_recipe_id(recipe_id) if recipe_id else _slugify(f"learned_{stem}")
            rname = name or f"Learned Spec ({stem})"
            return CompressionRecipe(
                id=rid,
                name=rname,
                target_format="mlx",
                base_quantization=f"{base_bits}-bit",
                group_size=group_size,
                use_imatrix=False,
                source_kind="readme_spec",
                source_num_layers=None,
                rules=rules,
                metadata={"source_file": readme_path.name},
                description="Learned from JSON quantization block in model card.",
                builtin=False,
            )

    raise ValueError(
        f"No recognizable quantization recipe found in {readme_path.name} "
        "(expected --tensor-type flags or JSON quantization block)."
    )


# ---------------------------------------------------------------------------
# Public Core Functions
# ---------------------------------------------------------------------------


def learn_recipe_from_path(
    source_path: str | Path,
    *,
    recipe_id: str | None = None,
    name: str | None = None,
) -> CompressionRecipe:
    """Inspect a GGUF file, MLX/HF quantized directory, or README spec and extract a recipe."""
    path = Path(source_path)
    if not path.exists():
        raise FileNotFoundError(f"Recipe source path does not exist: {path}")

    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".gguf":
            return _learn_from_gguf([path], recipe_id=recipe_id, name=name)
        if suffix in (".md", ".txt"):
            return _learn_from_readme(path, recipe_id=recipe_id, name=name)
        raise ValueError(f"Unsupported recipe source file type: {path.name}")

    if path.is_dir():
        gguf_files = sorted(path.glob("*.gguf"))
        if gguf_files:
            return _learn_from_gguf(gguf_files, recipe_id=recipe_id, name=name)

        cfg_recipe = _learn_from_config_dir(path, recipe_id=recipe_id, name=name)
        if cfg_recipe is not None:
            return cfg_recipe

        for candidate in ("README.md", "readme.md", "MODEL_CARD.md"):
            readme_path = path / candidate
            if readme_path.is_file():
                return _learn_from_readme(readme_path, recipe_id=recipe_id, name=name)

        raise ValueError(
            f"Unsupported or empty model directory for recipe learning: {path.name} "
            "(no .gguf, quantized config.json, or README.md with quantization spec found)."
        )

    raise ValueError(f"Unsupported recipe source path: {path}")


def _expand_depth_range(depth_range: tuple[float, float], num_layers: int) -> list[int]:
    """Map normalized depth range (start, end) in [0.0, 1.0] to concrete layer indices."""
    if num_layers <= 0:
        return []
    start, end = depth_range
    if start >= end:
        return []

    indices: list[int] = []
    if start <= 0.0:
        for i in range(num_layers):
            if (i / num_layers) < end:
                indices.append(i)
        if not indices and end > 0.0:
            indices.append(0)
    elif end >= 1.0:
        for i in range(num_layers):
            if ((i + 1) / num_layers) > start:
                indices.append(i)
        if not indices and start < 1.0:
            indices.append(num_layers - 1)
    else:
        for i in range(num_layers):
            center = (i + 0.5) / num_layers
            if start <= center < end:
                indices.append(i)
    return indices


def adapt_recipe_for_target(
    recipe: CompressionRecipe,
    *,
    target_num_layers: int | None = None,
    target_architecture: str = "",
) -> dict[str, Any]:
    """Adapt a CompressionRecipe to a target model's layer count and architecture."""
    _ = target_architecture  # reserved for future architecture-specific naming adjustments

    tensor_type_rules: list[str] = []
    mlx_layer_bits: dict[str, int] = {}
    mlx_edge_indices_set: set[int] = set()
    mlx_edge_bits: int | None = None

    is_gguf = recipe.target_format == "gguf"
    is_mlx = recipe.target_format == "mlx"

    for rule in recipe.rules:
        if rule.depth_range is not None:
            if target_num_layers is None or target_num_layers <= 0:
                continue
            indices = _expand_depth_range(rule.depth_range, target_num_layers)
            if not indices:
                continue

            if is_gguf:
                idx_expr = "|".join(str(i) for i in indices)
                pat = rule.pattern.strip()
                q_lower = rule.quant_type.lower()
                if not pat or pat in ("*", ".*", r"blk\.\d+\.", r"blk\.\d+\..*"):
                    tensor_type_rules.append(f"blk\\.({idx_expr})\\.={q_lower}")
                elif pat.startswith(r"blk\.\d+\."):
                    suffix = pat[len(r"blk\.\d+\."):]
                    tensor_type_rules.append(f"blk\\.({idx_expr})\\.{suffix}={q_lower}")
                else:
                    tensor_type_rules.append(f"blk\\.({idx_expr})\\.{pat}={q_lower}")

            if is_mlx:
                mlx_edge_indices_set.update(indices)
                bits = rule.bits if rule.bits is not None else _infer_bits_from_quant_type(rule.quant_type)
                if bits is not None:
                    mlx_edge_bits = bits if mlx_edge_bits is None else max(mlx_edge_bits, bits)
        else:
            if is_gguf:
                tensor_type_rules.append(f"{rule.pattern}={rule.quant_type.lower()}")
            if is_mlx:
                bits = rule.bits if rule.bits is not None else _infer_bits_from_quant_type(rule.quant_type)
                if bits is not None:
                    key = _MLX_ROLE_TO_KEY.get(rule.role, rule.pattern)
                    mlx_layer_bits[key] = bits

    return {
        "target_format": recipe.target_format,
        "quantization": recipe.base_quantization,
        "use_imatrix": recipe.use_imatrix,
        "group_size": recipe.group_size,
        "tensor_type_rules": tensor_type_rules,
        "mlx_layer_bits": mlx_layer_bits,
        "mlx_edge_layer_indices": sorted(mlx_edge_indices_set),
        "mlx_edge_bits": mlx_edge_bits,
        "recipe_id": recipe.id,
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def default_recipe_store_dir() -> Path:
    """Return the default user-level directory for saved compression recipes."""
    return Path.home() / ".dataforge" / "converter_recipes"


def save_recipe(recipe: CompressionRecipe, store_dir: Path | None = None) -> Path:
    """Atomically save a CompressionRecipe as `<recipe.id>.json`."""
    safe_id = _validate_recipe_id(recipe.id)
    base_dir = (store_dir if store_dir is not None else default_recipe_store_dir()).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    target_path = (base_dir / f"{safe_id}.json").resolve()
    if target_path.parent != base_dir:
        raise ValueError(f"Refusing to write recipe outside store directory: {recipe.id!r}")

    payload = json.dumps(recipe.to_dict(), indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{safe_id}.", suffix=".tmp", dir=str(base_dir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(payload)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target_path


def load_recipe(recipe_id: str, store_dir: Path | None = None) -> CompressionRecipe:
    """Load a recipe by ID, checking BUILTIN_RECIPES first, then user store."""
    if recipe_id in BUILTIN_RECIPES:
        return CompressionRecipe.from_dict(BUILTIN_RECIPES[recipe_id].to_dict())

    safe_id = _validate_recipe_id(recipe_id)
    base_dir = (store_dir if store_dir is not None else default_recipe_store_dir()).resolve()
    target_path = (base_dir / f"{safe_id}.json").resolve()
    if target_path.parent != base_dir:
        raise ValueError(f"Refusing to read recipe outside store directory: {recipe_id!r}")
    if not target_path.is_file():
        raise KeyError(f"Compression recipe not found: {recipe_id!r}")

    data = json.loads(target_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Corrupt recipe file: {target_path.name}")
    return CompressionRecipe.from_dict(data)


def list_recipes(store_dir: Path | None = None) -> list[CompressionRecipe]:
    """Return all built-in recipes plus saved user recipes, sorted by id."""
    by_id: dict[str, CompressionRecipe] = {
        rid: CompressionRecipe.from_dict(r.to_dict())
        for rid, r in BUILTIN_RECIPES.items()
    }
    base_dir = (store_dir if store_dir is not None else default_recipe_store_dir())
    if base_dir.is_dir():
        for json_file in sorted(base_dir.glob("*.json")):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
                if isinstance(data, Mapping) and "id" in data:
                    recipe = CompressionRecipe.from_dict(data)
                    if recipe.id not in by_id:
                        by_id[recipe.id] = recipe
            except (OSError, json.JSONDecodeError, KeyError, ValueError):
                continue
    return [by_id[k] for k in sorted(by_id)]
