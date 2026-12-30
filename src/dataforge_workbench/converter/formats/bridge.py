"""Bridge between ModelConverterService, CompressionRecipe, and Model Format SDK (DF-168).

Pure Python stdlib only. Separates:
- Format (how bytes are laid out and indexed: indexed_v1 / custom adapter)
- Recipe (how tensors are represented / compressed)
- Runtime (where execution happens)
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .api import FormatAdapter, FormatRef, Reader, TensorInfo
from .indexed import IndexedReader, pack as pack_indexed
from .registry import FormatRegistry
from .restore import export_safe, export_safe_directory
from .safe import SafeReader
from .spec import plan as plan_spec, validate as validate_spec

CODEC_VERSION = "1.0.0"

SUPPORTED_LOSSLESS_CODECS = frozenset({"raw", "zlib"})
SUPPORTED_LOSSY_CODECS = frozenset({"qint8_g32", "qint8_g64", "qint8_g128"})

DEFAULT_INDEXED_SPEC: dict[str, Any] = {
    "schema_version": 1,
    "id": "builtin.indexed_default",
    "version": "1.0.0",
    "container": "indexed_v1",
    "magic_hex": "4446494458563031",  # "DFIDXV01"
    "alignment": 4096,
    "block_bytes": 4 * 1024 * 1024,
    "default_codec": "raw",
    "rules": [],
}

MOE_COLD_SPEC: dict[str, Any] = {
    "schema_version": 1,
    "id": "builtin.moe_cold",
    "version": "1.0.0",
    "container": "indexed_v1",
    "magic_hex": "4d4f45434f4c4431",  # "MOECOLD1"
    "alignment": 4096,
    "block_bytes": 4 * 1024 * 1024,
    "default_codec": "raw",
    "rules": [
        {"glob": "*.router.weight", "group": 0, "codec": "raw"},
        {"glob": "*.experts.*", "group": 2, "codec": "zlib"},
    ],
}

BUILTIN_SPECS: dict[str, dict[str, Any]] = {
    "builtin.indexed_default@1.0.0": DEFAULT_INDEXED_SPEC,
    "builtin.moe_cold@1.0.0": MOE_COLD_SPEC,
}

REMEDIATION_HINTS: dict[str, str] = {
    "FORMAT_UNKNOWN": "Register the format in FormatRegistry or use a built-in format_ref such as builtin.indexed_default@1.0.0.",
    "VERSION_UNSUPPORTED": "Pin a registered major.minor.patch version for this format namespace and name.",
    "SPEC_INVALID": "Fix the JSON field reported in the error path and re-run format-validate.",
    "PLAN_STALE": "Source, spec, or recipe changed after planning. Re-run format-plan to obtain a fresh digest.",
    "RUNTIME_MISSING": "Install the required local runtime toolchain or choose a lossless storage-only format.",
    "VERIFY_FAILED": "Inspect checksums, shard completeness, and source stability before retrying.",
    "LOSSY_UNAPPROVED": "Pass allow_lossy=True explicitly to acknowledge lossy quantization.",
    "RECIPE_SPEC_CONFLICT": "Remove either the conflicting preset_id or format_spec, or align their rules.",
    "CODEC_MISSING": "Use a supported codec (raw, zlib) or install the required codec module.",
    "PATH_OUTSIDE_WORKSPACE": "Keep source and output paths inside the allowed workspace root.",
    "CANCELLED": "Operation was cancelled before publishing final output.",
}


@dataclass(frozen=True, slots=True)
class FormatBridgeError(ValueError):
    code: str
    message: str
    remediation: str = ""
    field_path: str | None = None

    def __post_init__(self) -> None:
        hint = self.remediation or REMEDIATION_HINTS.get(self.code, "")
        object.__setattr__(self, "remediation", hint)

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error_code": self.code,
            "message": self.message,
            "remediation": self.remediation,
        }
        if self.field_path:
            payload["field_path"] = self.field_path
        return payload


def _indexed_v1_adapter(spec: dict[str, Any]) -> FormatAdapter:
    validated = validate_spec(spec)
    ns, _, name = validated["id"].partition(".")
    ref = FormatRef(ns, name, validated["version"])
    return FormatAdapter(
        ref=ref,
        magic=bytes.fromhex(validated["magic_hex"]),
        reader=lambda p: IndexedReader(p),
        writer=None,
        random_access=True,
        codecs=("raw", "zlib"),
        runtimes=("python_decode",),
    )


def build_default_registry() -> FormatRegistry:
    """Create a FormatRegistry pre-populated with built-in declarative specs."""
    registry = FormatRegistry()
    for spec in BUILTIN_SPECS.values():
        registry.register(_indexed_v1_adapter(spec))
    return registry


def get_format_schema_v1() -> dict[str, Any]:
    """Return the closed JSON Schema v1 document for declarative indexed_v1 format specs."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "DataForge Model Format Spec v1",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema_version",
            "id",
            "version",
            "container",
            "magic_hex",
            "alignment",
            "block_bytes",
            "default_codec",
            "rules",
        ],
        "properties": {
            "schema_version": {"type": "integer", "const": 1},
            "id": {"type": "string", "pattern": r"^[a-z][a-z0-9_-]{0,63}\.[a-z][a-z0-9_-]{0,63}$"},
            "version": {"type": "string", "pattern": r"^(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}$"},
            "container": {"type": "string", "const": "indexed_v1"},
            "magic_hex": {"type": "string", "pattern": r"^[0-9a-fA-F]{16}$"},
            "alignment": {"type": "integer", "minimum": 1, "maximum": 1 << 20},
            "block_bytes": {"type": "integer", "minimum": 1, "maximum": 32 << 20},
            "default_codec": {"type": "string", "enum": sorted(SUPPORTED_LOSSLESS_CODECS)},
            "rules": {
                "type": "array",
                "maxItems": 256,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["glob", "group", "codec"],
                    "properties": {
                        "glob": {"type": "string", "minLength": 1, "maxLength": 256},
                        "group": {"type": "integer", "minimum": 0, "maximum": 65535},
                        "codec": {"type": "string", "enum": sorted(SUPPORTED_LOSSLESS_CODECS)},
                    },
                },
            },
        },
        "codecs": {
            "lossless": sorted(SUPPORTED_LOSSLESS_CODECS),
            "lossy_experimental": sorted(SUPPORTED_LOSSY_CODECS),
        },
    }


def _safe_digest_reader_source(source_path: Path, reader: Reader) -> str:
    """Compute a deterministic source digest from tensor descriptors + sidecar/metadata."""
    h = hashlib.sha256()
    info_blob = json.dumps(
        {
            "tensors": [asdict(t) for t in sorted(reader.iter_tensors(), key=lambda x: x.name)],
            "metadata": dict(reader.inspect().get("metadata", {})),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    h.update(info_blob.encode("utf-8"))
    if source_path.is_file():
        st = source_path.stat()
        h.update(f"|file:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    elif source_path.is_dir():
        for name in sorted(os.listdir(source_path)):
            p = source_path / name
            if p.is_file() and (name.endswith(".safetensors") or name.endswith(".json")):
                st = p.stat()
                h.update(f"|{name}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    return h.hexdigest()


def open_source_reader(source_path: str | Path, registry: FormatRegistry | None = None) -> Reader:
    """Open SafeTensors (file/dir/sharded) or indexed_v1 container without running foreign code."""
    p = Path(source_path)
    if not p.exists():
        raise FileNotFoundError(f"Source path not found: {p}")
    if p.is_dir():
        return SafeReader(p)
    with p.open("rb") as fh:
        prefix = fh.read(max(16, registry.max_magic_bytes if registry else 16))
    if registry is not None:
        try:
            adapter = registry.detect(prefix)
            if adapter.reader is not None:
                return adapter.reader(p)
        except LookupError:
            pass
    if len(prefix) >= 8:
        try:
            return IndexedReader(p)
        except ValueError:
            pass
    return SafeReader(p)


def translate_recipe_to_spec_rules(
    recipe: Mapping[str, Any],
    *,
    base_spec: Mapping[str, Any] | None = None,
    allow_lossy: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate a CompressionRecipe dict into compatible indexed_v1 spec rules + snapshot.

    Rejects lossy recipes unless allow_lossy=True and rejects unknown codecs.
    """
    spec = dict(base_spec) if base_spec is not None else dict(DEFAULT_INDEXED_SPEC)
    spec["rules"] = [dict(r) for r in spec.get("rules", [])]
    recipe_id = str(recipe.get("id") or recipe.get("recipe_id") or "custom_recipe")
    base_quant = str(recipe.get("base_quantization") or recipe.get("quantization") or "").upper()
    layer_rules = list(recipe.get("rules") or recipe.get("tensor_type_rules") or [])

    is_lossy_recipe = any(
        token in base_quant for token in ("Q4", "Q5", "Q3", "Q2", "IQ", "INT4", "INT8", "Q8", "NF4")
    )
    if is_lossy_recipe and not allow_lossy:
        raise FormatBridgeError(
            "LOSSY_UNAPPROVED",
            f"Recipe '{recipe_id}' ({base_quant or 'quantized'}) is lossy; indexed_v1 v1 is lossless-only unless allow_lossy=True is set.",
        )

    existing_globs = {str(r["glob"]) for r in spec["rules"]}
    translated_rules: list[dict[str, Any]] = []
    for raw_rule in layer_rules:
        if isinstance(raw_rule, Mapping):
            pattern = str(raw_rule.get("pattern") or raw_rule.get("glob") or "").strip()
            target_dtype = str(raw_rule.get("target_dtype") or raw_rule.get("codec") or "").upper()
        elif isinstance(raw_rule, (list, tuple)) and len(raw_rule) == 2:
            pattern, target_dtype = str(raw_rule[0]).strip(), str(raw_rule[1]).upper()
        else:
            continue
        if not pattern:
            continue
        lower_codec = target_dtype.lower()
        if lower_codec in SUPPORTED_LOSSLESS_CODECS:
            codec = lower_codec
        elif any(tok in target_dtype for tok in ("F16", "BF16", "F32", "FP16", "FP32")):
            codec = "raw"
        elif any(tok in target_dtype for tok in ("Q4", "Q5", "Q6", "Q8", "IQ", "INT")):
            if not allow_lossy:
                raise FormatBridgeError(
                    "LOSSY_UNAPPROVED",
                    f"Rule '{pattern} -> {target_dtype}' in recipe '{recipe_id}' requires lossy conversion (allow_lossy=True).",
                )
            codec = "zlib"
        else:
            raise FormatBridgeError(
                "CODEC_MISSING",
                f"Unsupported codec/dtype '{target_dtype}' for rule '{pattern}' in recipe '{recipe_id}'.",
            )
        if pattern in existing_globs:
            continue
        existing_globs.add(pattern)
        # Keep high-precision / router / norm tensors near the front of the file (group 0)
        group = 0 if codec == "raw" and any(k in pattern.lower() for k in ("router", "norm", "embed", "lm_head")) else 1
        translated_rules.append({"glob": pattern, "group": group, "codec": codec})

    spec["rules"].extend(translated_rules)
    snapshot = {
        "recipe_id": recipe_id,
        "base_quantization": base_quant or None,
        "codec_version": CODEC_VERSION,
        "translated_rule_count": len(translated_rules),
        "lossy_acknowledged": bool(allow_lossy),
    }
    return spec, snapshot


def resolve_format_spec(
    *,
    format_ref: str | None = None,
    format_spec: Mapping[str, Any] | None = None,
    registry: FormatRegistry | None = None,
    preset_id: str | None = None,
    recipe: Mapping[str, Any] | None = None,
    allow_lossy: bool = False,
) -> tuple[dict[str, Any], str, dict[str, Any] | None]:
    """Resolve format_ref / format_spec / recipe into a validated indexed_v1 spec."""
    if preset_id and (format_spec is not None or format_ref is not None):
        raise FormatBridgeError(
            "RECIPE_SPEC_CONFLICT",
            f"Cannot combine preset_id='{preset_id}' with custom format_ref/format_spec.",
        )

    reg = registry or build_default_registry()
    spec_dict: dict[str, Any] | None = None
    ref_str: str

    if format_spec is not None:
        spec_dict = dict(format_spec)
        try:
            spec_dict = validate_spec(spec_dict)
        except ValueError as exc:
            raise FormatBridgeError("SPEC_INVALID", str(exc)) from exc
        ref_str = f"{spec_dict['id']}@{spec_dict['version']}"
        if format_ref is not None and format_ref != ref_str:
            raise FormatBridgeError(
                "RECIPE_SPEC_CONFLICT",
                f"format_ref='{format_ref}' does not match format_spec identity '{ref_str}'.",
            )
    elif format_ref is not None:
        try:
            resolved_ref = FormatRef.parse(format_ref)
        except ValueError as exc:
            raise FormatBridgeError("FORMAT_UNKNOWN", f"Invalid format_ref '{format_ref}': {exc}") from exc
        ref_str = str(resolved_ref)
        if ref_str in BUILTIN_SPECS:
            spec_dict = dict(BUILTIN_SPECS[ref_str])
        else:
            # Verify it exists in registry (raises FORMAT_UNKNOWN or VERSION_UNSUPPORTED)
            try:
                reg.resolve(resolved_ref)
            except LookupError as exc:
                msg = str(exc)
                code = "VERSION_UNSUPPORTED" if msg.startswith("VERSION_UNSUPPORTED") else "FORMAT_UNKNOWN"
                raise FormatBridgeError(code, msg) from exc
            spec_dict = dict(DEFAULT_INDEXED_SPEC)
            spec_dict["id"] = f"{resolved_ref.namespace}.{resolved_ref.name}"
            spec_dict["version"] = resolved_ref.version
    else:
        raise FormatBridgeError(
            "FORMAT_UNKNOWN",
            "Missing format_ref or format_spec for SDK conversion.",
        )

    recipe_snapshot: dict[str, Any] | None = None
    if recipe is not None:
        spec_dict, recipe_snapshot = translate_recipe_to_spec_rules(
            recipe, base_spec=spec_dict, allow_lossy=allow_lossy
        )
        try:
            spec_dict = validate_spec(spec_dict)
        except ValueError as exc:
            raise FormatBridgeError("SPEC_INVALID", str(exc)) from exc

    return spec_dict, ref_str, recipe_snapshot


def _compute_combined_plan_digest(
    *,
    sdk_plan_digest: str,
    source_digest: str,
    format_ref: str,
    recipe_snapshot: dict[str, Any] | None,
    codec_version: str,
) -> str:
    payload = json.dumps(
        {
            "sdk_plan_digest": sdk_plan_digest,
            "source_digest": source_digest,
            "format_ref": format_ref,
            "recipe_snapshot": recipe_snapshot,
            "codec_version": codec_version,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_format_plan(
    source_path: str | Path,
    *,
    format_ref: str | None = None,
    format_spec: Mapping[str, Any] | None = None,
    registry: FormatRegistry | None = None,
    preset_id: str | None = None,
    recipe: Mapping[str, Any] | None = None,
    allow_lossy: bool = False,
) -> dict[str, Any]:
    """Build a deterministic metadata-only plan binding source, spec, recipe, and codec version."""
    spec, ref_str, recipe_snapshot = resolve_format_spec(
        format_ref=format_ref,
        format_spec=format_spec,
        registry=registry,
        preset_id=preset_id,
        recipe=recipe,
        allow_lossy=allow_lossy,
    )
    src = Path(source_path)
    reader = open_source_reader(src, registry=registry)
    source_digest = _safe_digest_reader_source(src, reader)
    try:
        sdk_plan = plan_spec(spec, reader.iter_tensors(), source_digest=source_digest)
    except ValueError as exc:
        raise FormatBridgeError("SPEC_INVALID", str(exc)) from exc

    total_logical = sum(int(row["logical_size"]) for row in sdk_plan["tensors"])
    plan_digest = _compute_combined_plan_digest(
        sdk_plan_digest=sdk_plan["digest"],
        source_digest=source_digest,
        format_ref=ref_str,
        recipe_snapshot=recipe_snapshot,
        codec_version=CODEC_VERSION,
    )
    return {
        "schema_version": 1,
        "format_ref": ref_str,
        "codec_version": CODEC_VERSION,
        "source_path": str(src),
        "source_digest": source_digest,
        "estimated_bytes": total_logical,
        "tensor_count": len(sdk_plan["tensors"]),
        "rule_matches": sdk_plan["rule_matches"],
        "index_at_end": sdk_plan["index_at_end"],
        "index_offset": sdk_plan["index_offset"],
        "spec": sdk_plan["spec"],
        "tensors": sdk_plan["tensors"],
        "recipe_snapshot": recipe_snapshot,
        "sdk_plan_digest": sdk_plan["digest"],
        "plan_digest": plan_digest,
        "runtime_capabilities": {
            "can_store": True,
            "can_restore": True,
            "can_decode_run": True,
            "native_runtime_verified": False,
        },
        "lossy": False,
    }


def run_format_conversion(
    source_path: str | Path,
    output_path: str | Path,
    *,
    format_ref: str | None = None,
    format_spec: Mapping[str, Any] | None = None,
    expected_plan_digest: str | None = None,
    registry: FormatRegistry | None = None,
    preset_id: str | None = None,
    recipe: Mapping[str, Any] | None = None,
    allow_lossy: bool = False,
    overwrite: bool = False,
    cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Execute a verified indexed_v1 conversion, enforcing expected_plan_digest when supplied."""
    current_plan = build_format_plan(
        source_path,
        format_ref=format_ref,
        format_spec=format_spec,
        registry=registry,
        preset_id=preset_id,
        recipe=recipe,
        allow_lossy=allow_lossy,
    )
    if expected_plan_digest is not None and current_plan["plan_digest"] != expected_plan_digest:
        raise FormatBridgeError(
            "PLAN_STALE",
            f"Expected plan digest {expected_plan_digest}, got {current_plan['plan_digest']}.",
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {out}")

    reader = open_source_reader(source_path, registry=registry)
    if overwrite and out.exists():
        # Write to a temp sibling then atomic replace
        with tempfile.NamedTemporaryFile(dir=out.parent, delete=False, suffix=".tmp") as tmp_fh:
            tmp_path = Path(tmp_fh.name)
        tmp_path.unlink(missing_ok=True)
        try:
            pack_indexed(reader, current_plan["spec"], tmp_path, cancel=cancel)
            os.replace(tmp_path, out)
        finally:
            tmp_path.unlink(missing_ok=True)
    else:
        pack_indexed(reader, current_plan["spec"], out, cancel=cancel)

    out_bytes = out.stat().st_size
    out_sha = _sha256_file(out)
    return {
        "status": "completed",
        "format_ref": current_plan["format_ref"],
        "codec_version": CODEC_VERSION,
        "output_path": str(out),
        "output_bytes": out_bytes,
        "output_sha256": out_sha,
        "plan_digest": current_plan["plan_digest"],
        "source_digest": current_plan["source_digest"],
        "recipe_snapshot": current_plan["recipe_snapshot"],
        "runtime_capabilities": current_plan["runtime_capabilities"],
        "verified": True,
    }


def verify_format_output(
    output_path: str | Path,
    *,
    source_path: str | Path | None = None,
    mode: str = "lossless",
    registry: FormatRegistry | None = None,
) -> dict[str, Any]:
    """Verify an indexed_v1 file (and optionally compare tensor-for-tensor against source)."""
    out = Path(output_path)
    reader = IndexedReader(out)
    reader.verify()
    tensors = list(reader.iter_tensors())
    checked_bytes = 0
    if source_path is not None and mode == "lossless":
        src_reader = open_source_reader(source_path, registry=registry)
        src_map = {t.name: t for t in src_reader.iter_tensors()}
        out_map = {t.name: t for t in tensors}
        if src_map.keys() != out_map.keys():
            raise FormatBridgeError(
                "VERIFY_FAILED",
                f"Tensor set mismatch: missing={sorted(src_map.keys() - out_map.keys())}, extra={sorted(out_map.keys() - src_map.keys())}",
            )
        for name, s_info in sorted(src_map.items()):
            o_info = out_map[name]
            if (s_info.shape, s_info.dtype, s_info.logical_size) != (o_info.shape, o_info.dtype, o_info.logical_size):
                raise FormatBridgeError(
                    "VERIFY_FAILED",
                    f"Descriptor mismatch on tensor '{name}'.",
                )
            for off in range(0, s_info.logical_size, 4 * 1024 * 1024):
                n = min(4 * 1024 * 1024, s_info.logical_size - off)
                if src_reader.read_range(name, off, n) != reader.read_range(name, off, n):
                    raise FormatBridgeError(
                        "VERIFY_FAILED",
                        f"Byte mismatch on tensor '{name}' at offset {off}.",
                    )
                checked_bytes += n
    return {
        "status": "PASS",
        "mode": mode,
        "output_path": str(out),
        "output_bytes": out.stat().st_size,
        "output_sha256": _sha256_file(out),
        "tensor_count": len(tensors),
        "checked_bytes": checked_bytes,
    }


def inspect_format_artifact(path: str | Path, *, registry: FormatRegistry | None = None) -> dict[str, Any]:
    """Inspect a SafeTensors checkpoint or indexed_v1 artifact without executing foreign code."""
    reader = open_source_reader(path, registry=registry)
    tensors = list(reader.iter_tensors())
    is_indexed = isinstance(reader, IndexedReader)
    return {
        "path": str(path),
        "container": "indexed_v1" if is_indexed else "safetensors",
        "spec": reader.spec if is_indexed else None,
        "metadata": reader.inspect(),
        "tensor_count": len(tensors),
        "total_logical_bytes": sum(t.logical_size for t in tensors),
        "tensors": [asdict(t) for t in tensors[:200]],
        "tensors_truncated": len(tensors) > 200,
    }


def restore_to_safetensors(
    indexed_path: str | Path,
    output_path: str | Path,
    *,
    as_directory: bool = False,
) -> Path:
    """Restore an indexed_v1 artifact back to verified SafeTensors."""
    reader = IndexedReader(indexed_path)
    if as_directory:
        return export_safe_directory(reader, Path(output_path))
    return export_safe(reader, Path(output_path))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
