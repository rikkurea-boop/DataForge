"""Post-Conversion Verification Gate (Tier 1) & Artifact Receipt Writer."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .models import ConversionReceipt, ModelInspection, TargetFormat, VerificationSummary

_GGUF_MIN_HEADER_BYTES = 24  # 4 (magic) + 4 (version) + 8 (tensor_count) + 8 (kv_count)
_MAX_SAFETENSORS_HEADER_BYTES = 10 * 1024 * 1024
_SINGLE_FILE_RECEIPT_SUFFIXES: frozenset[str] = frozenset(
    {".gguf", ".safetensors", ".onnx", ".bin", ".pt", ".pth", ".ckpt"}
)


def compute_sha256(
    file_path: Path,
    chunk_size: int = 1024 * 1024,
    full_hash: bool = True,
    max_large_size_bytes: int = 2 * 1024 * 1024 * 1024,
) -> str:
    """Compute SHA-256 (streaming 1 MiB chunks) or fast fingerprint for files > 2 GiB."""
    if not file_path.is_file():
        return ""

    file_size = file_path.stat().st_size
    sha256_algo = hashlib.sha256()

    if not full_hash and file_size > max_large_size_bytes:
        with file_path.open("rb") as fh:
            sha256_algo.update(fh.read(1024 * 1024))
            fh.seek(file_size // 2)
            sha256_algo.update(fh.read(1024 * 1024))
            fh.seek(max(0, file_size - 1024 * 1024))
            sha256_algo.update(fh.read(1024 * 1024))
            sha256_algo.update(str(file_size).encode("utf-8"))
        return f"fast_fp_{sha256_algo.hexdigest()}"

    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            sha256_algo.update(chunk)
    return sha256_algo.hexdigest()


def _verify_safetensors_shards(
    shards: list[Path],
    checks: list[dict[str, Any]],
    metrics: dict[str, Any],
) -> tuple[bool, str | None]:
    """Validate SafeTensors headers, tensor counts, and data_offsets bounds."""
    total_tensors = 0
    for shard in shards:
        try:
            shard_size = shard.stat().st_size
            if shard_size < 16:
                checks.append({"check": f"shard_header_{shard.name}", "passed": False, "detail": "Shard too small."})
                return False, f"Empty or truncated shard {shard.name}"
            with shard.open("rb") as sf:
                header_len = int.from_bytes(sf.read(8), byteorder="little")
                if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                    raise ValueError(f"Invalid header length: {header_len}")
                data_start = 8 + header_len
                if data_start > shard_size:
                    raise ValueError(f"Header length {header_len} exceeds shard size {shard_size}")
                header_dict = json.loads(sf.read(header_len).decode("utf-8"))
                if not isinstance(header_dict, dict):
                    raise ValueError("SafeTensors header is not a JSON object")

            n_tensors = 0
            for tensor_name, meta in header_dict.items():
                if tensor_name == "__metadata__":
                    continue
                if not isinstance(meta, dict):
                    raise ValueError(f"Invalid metadata for tensor '{tensor_name}'")
                offsets = meta.get("data_offsets")
                if not isinstance(offsets, list) or len(offsets) != 2:
                    raise ValueError(f"Missing or invalid data_offsets for tensor '{tensor_name}'")
                start_off, end_off = offsets[0], offsets[1]
                if (
                    not isinstance(start_off, int)
                    or not isinstance(end_off, int)
                    or isinstance(start_off, bool)
                    or isinstance(end_off, bool)
                ):
                    raise ValueError(f"Non-integer data_offsets for tensor '{tensor_name}'")
                if start_off < 0 or end_off < start_off or (data_start + end_off) > shard_size:
                    raise ValueError(
                        f"Tensor '{tensor_name}' data_offsets [{start_off}, {end_off}] exceed shard size {shard_size}"
                    )
                n_tensors += 1

            total_tensors += n_tensors
            checks.append(
                {"check": f"shard_header_{shard.name}", "passed": True, "detail": f"{n_tensors} tensors verified."}
            )
        except Exception as exc:
            checks.append({"check": f"shard_header_{shard.name}", "passed": False, "detail": f"Corrupt shard: {exc}"})
            return False, f"Corrupt shard {shard.name}: {exc}"

    metrics["tensor_count"] = total_tensors
    if total_tensors == 0:
        checks.append({"check": "tensor_count", "passed": False, "detail": "SafeTensors contains 0 tensors."})
        return False, "SafeTensors contains 0 tensors."
    checks.append({"check": "tensor_count", "passed": True, "detail": f"{total_tensors} total tensors."})
    return True, None


def verify_converted_model(
    output_path: str | Path,
    *,
    source_inspection: ModelInspection | None = None,
    target_format: TargetFormat | str | None = None,
) -> VerificationSummary:
    """Tier-1 structural & integrity gate (< 2s, no GPU required)."""
    del source_inspection
    path = Path(output_path)
    checks: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    target_val = target_format.value if isinstance(target_format, TargetFormat) else (str(target_format) if target_format else None)

    if not path.exists():
        return VerificationSummary(
            status="FAIL",
            checks=[{"check": "path_exists", "passed": False, "detail": f"Path not found: {path}"}],
            error_message="Output path does not exist.",
        )

    # 1. Single GGUF file
    if path.is_file() and path.suffix.lower() == ".gguf":
        file_size = path.stat().st_size
        metrics["file_size_bytes"] = file_size
        if file_size < _GGUF_MIN_HEADER_BYTES:
            checks.append(
                {
                    "check": "gguf_file_size",
                    "passed": False,
                    "detail": f"GGUF file size ({file_size} bytes) is below minimum header size ({_GGUF_MIN_HEADER_BYTES} bytes).",
                }
            )
            return VerificationSummary(
                status="FAIL",
                checks=checks,
                metrics=metrics,
                error_message="Empty or truncated GGUF file.",
            )
        checks.append({"check": "gguf_file_size", "passed": True, "detail": f"Size: {file_size} bytes"})

        try:
            with path.open("rb") as fh:
                head = fh.read(_GGUF_MIN_HEADER_BYTES)
                if len(head) < _GGUF_MIN_HEADER_BYTES:
                    checks.append({"check": "gguf_header", "passed": False, "detail": "Truncated GGUF header."})
                    return VerificationSummary(
                        status="FAIL", checks=checks, metrics=metrics, error_message="Truncated GGUF header."
                    )
                magic = head[:4]
                if magic != b"GGUF":
                    checks.append({"check": "gguf_magic_bytes", "passed": False, "detail": f"Invalid magic: {magic!r}"})
                    return VerificationSummary(
                        status="FAIL", checks=checks, metrics=metrics, error_message="Invalid GGUF magic bytes."
                    )
                checks.append({"check": "gguf_magic_bytes", "passed": True, "detail": "Magic bytes 'GGUF' verified."})

                version = int.from_bytes(head[4:8], byteorder="little")
                metrics["gguf_version"] = version
                if version not in (2, 3):
                    checks.append({"check": "gguf_version", "passed": False, "detail": f"Unsupported version: {version}"})
                    return VerificationSummary(
                        status="FAIL", checks=checks, metrics=metrics, error_message=f"Unsupported GGUF version {version}."
                    )
                checks.append({"check": "gguf_version", "passed": True, "detail": f"GGUF version {version} valid."})

                tensor_count = int.from_bytes(head[8:16], byteorder="little")
                metrics["tensor_count"] = tensor_count
                metrics["metadata_kv_count"] = int.from_bytes(head[16:24], byteorder="little")
                if tensor_count == 0:
                    checks.append({"check": "tensor_count", "passed": False, "detail": "GGUF tensor count is 0."})
                    return VerificationSummary(
                        status="FAIL", checks=checks, metrics=metrics, error_message="GGUF file contains 0 tensors."
                    )
                checks.append({"check": "tensor_count", "passed": True, "detail": f"Tensor count: {tensor_count}"})
        except OSError as exc:
            return VerificationSummary(
                status="FAIL", checks=checks, metrics=metrics, error_message=f"Error parsing GGUF header: {exc}"
            )

        return VerificationSummary(status="PASS", checks=checks, metrics=metrics)

    # 2. CoreML .mlpackage directory
    if path.is_dir() and (path.suffix.lower() == ".mlpackage" or target_val == TargetFormat.COREML.value):
        manifest_path = path / "Manifest.json"
        if not manifest_path.is_file():
            checks.append({"check": "coreml_manifest", "passed": False, "detail": "Missing Manifest.json in .mlpackage."})
            return VerificationSummary(
                status="FAIL", checks=checks, metrics=metrics, error_message="Missing Manifest.json in .mlpackage."
            )
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest_data, dict):
                raise ValueError("Manifest.json is not a JSON object")
            checks.append({"check": "coreml_manifest", "passed": True, "detail": "Manifest.json valid."})
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            checks.append({"check": "coreml_manifest", "passed": False, "detail": f"Corrupt Manifest.json: {exc}"})
            return VerificationSummary(
                status="FAIL", checks=checks, metrics=metrics, error_message=f"Corrupt Manifest.json: {exc}"
            )

        payload_files = [p for p in path.rglob("*") if p.is_file() and p.name != "Manifest.json"]
        total_bytes = sum(p.stat().st_size for p in payload_files)
        metrics["file_count"] = len(payload_files)
        metrics["file_size_bytes"] = total_bytes + manifest_path.stat().st_size
        if not payload_files or total_bytes == 0:
            checks.append({"check": "coreml_payload", "passed": False, "detail": "No non-empty model weights/files in .mlpackage."})
            return VerificationSummary(
                status="FAIL", checks=checks, metrics=metrics, error_message="Empty CoreML .mlpackage payload."
            )
        checks.append({"check": "coreml_payload", "passed": True, "detail": f"{len(payload_files)} payload file(s) ({total_bytes} bytes)."})
        return VerificationSummary(status="PASS", checks=checks, metrics=metrics)

    # 3. ONNX single file or directory
    is_onnx_dir = path.is_dir() and (target_val == TargetFormat.ONNX.value or bool(list(path.glob("*.onnx"))))
    if (path.is_file() and path.suffix.lower() == ".onnx") or is_onnx_dir:
        onnx_files = [path] if path.is_file() else sorted(path.glob("*.onnx"))
        metrics["onnx_file_count"] = len(onnx_files)
        metrics["onnx_files"] = [f.name for f in onnx_files]
        if not onnx_files:
            checks.append({"check": "onnx_files_exist", "passed": False, "detail": "No .onnx model files found."})
            return VerificationSummary(
                status="FAIL", checks=checks, metrics=metrics, error_message="No .onnx model files found."
            )
        total_bytes = 0
        for onnx_file in onnx_files:
            fsize = onnx_file.stat().st_size
            if fsize == 0:
                checks.append({"check": f"onnx_file_{onnx_file.name}", "passed": False, "detail": "ONNX file is 0 bytes."})
                return VerificationSummary(
                    status="FAIL", checks=checks, metrics=metrics, error_message=f"Empty ONNX file: {onnx_file.name}"
                )
            total_bytes += fsize
            checks.append({"check": f"onnx_file_{onnx_file.name}", "passed": True, "detail": f"Size: {fsize} bytes"})
        metrics["file_size_bytes"] = total_bytes
        return VerificationSummary(status="PASS", checks=checks, metrics=metrics)

    # 4. Nested Diffusers directory (unet/*.safetensors, transformer/*.safetensors, model_index.json)
    is_diffusers_dir = path.is_dir() and (
        (path / "model_index.json").is_file()
        or target_val == TargetFormat.DIFFUSION_FP8.value
        or (((path / "unet").is_dir() or (path / "transformer").is_dir()) and (path / "vae").is_dir())
    )
    if is_diffusers_dir:
        model_index_path = path / "model_index.json"
        has_fatal_failure = False
        fatal_msg: str | None = None
        if model_index_path.is_file():
            try:
                index_data = json.loads(model_index_path.read_text(encoding="utf-8"))
                if not isinstance(index_data, dict):
                    raise ValueError("model_index.json is not a JSON object")
                metrics["architecture"] = index_data.get("_class_name", "DiffusersPipeline")
                checks.append({"check": "model_index_json", "passed": True, "detail": "model_index.json valid."})
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                checks.append({"check": "model_index_json", "passed": False, "detail": f"Corrupt model_index.json: {exc}"})
                return VerificationSummary(
                    status="FAIL", checks=checks, metrics=metrics, error_message=f"Corrupt model_index.json: {exc}"
                )
        else:
            checks.append({"check": "model_index_json", "passed": False, "detail": "Missing model_index.json."})
            if not ((path / "unet").is_dir() or (path / "transformer").is_dir()):
                has_fatal_failure = True
                fatal_msg = "Missing model_index.json and diffusion model directories."

        shards = sorted(path.rglob("*.safetensors"))
        metrics["shard_count"] = len(shards)
        if not shards:
            checks.append({"check": "diffusers_shards_exist", "passed": False, "detail": "No .safetensors shards found in Diffusers tree."})
            return VerificationSummary(
                status="FAIL", checks=checks, metrics=metrics, error_message="No Diffusers .safetensors shards found."
            )

        ok_shards, shard_err = _verify_safetensors_shards(shards, checks, metrics)
        if not ok_shards:
            return VerificationSummary(status="FAIL", checks=checks, metrics=metrics, error_message=shard_err)
        if has_fatal_failure:
            return VerificationSummary(status="FAIL", checks=checks, metrics=metrics, error_message=fatal_msg)

        overall = "PASS" if all(c["passed"] for c in checks) else "WARN"
        return VerificationSummary(status=overall, checks=checks, metrics=metrics)

    # 5. SafeTensors file or HF/MLX/AWQ/GPTQ/EXL2 directory
    if path.is_dir() or (path.is_file() and path.suffix.lower() == ".safetensors"):
        shards = [path] if path.is_file() else sorted(path.glob("*.safetensors"))
        metrics["shard_count"] = len(shards)

        if not shards:
            checks.append({"check": "safetensors_shards_exist", "passed": False, "detail": "No .safetensors shards found."})
            return VerificationSummary(status="FAIL", checks=checks, metrics=metrics, error_message="No model shards found.")

        fatal_errors: list[str] = []
        if path.is_dir():
            config_path = path / "config.json"
            if config_path.is_file():
                try:
                    config_data = json.loads(config_path.read_text(encoding="utf-8"))
                    if not isinstance(config_data, dict):
                        raise ValueError("config.json is not a JSON object")
                    metrics["model_type"] = config_data.get("model_type", "unknown")
                    checks.append({"check": "config_json", "passed": True, "detail": "config.json valid."})
                except (OSError, json.JSONDecodeError, ValueError) as exc:
                    checks.append({"check": "config_json", "passed": False, "detail": f"Corrupt config.json: {exc}"})
                    return VerificationSummary(status="FAIL", checks=checks, metrics=metrics, error_message="Corrupt config.json")
            else:
                checks.append({"check": "config_json", "passed": False, "detail": "Missing config.json."})
                fatal_errors.append("Missing config.json.")

            if (
                (path / "tokenizer.json").is_file()
                or (path / "tokenizer_config.json").is_file()
                or (path / "tokenizer.model").is_file()
            ):
                checks.append({"check": "tokenizer_files", "passed": True, "detail": "Tokenizer files present."})
            else:
                checks.append({"check": "tokenizer_files", "passed": False, "detail": "Tokenizer files missing."})

        ok_shards, shard_err = _verify_safetensors_shards(shards, checks, metrics)
        if not ok_shards:
            return VerificationSummary(status="FAIL", checks=checks, metrics=metrics, error_message=shard_err)
        if fatal_errors:
            return VerificationSummary(
                status="FAIL", checks=checks, metrics=metrics, error_message="; ".join(fatal_errors)
            )

        overall = "PASS" if all(c["passed"] for c in checks) else "WARN"
        return VerificationSummary(status=overall, checks=checks, metrics=metrics)

    return VerificationSummary(
        status="FAIL",
        checks=[{"check": "unsupported_format", "passed": False, "detail": f"Unsupported path: {path}"}],
        error_message="Unsupported model format for verification.",
    )


def write_conversion_receipt(output_path: str | Path, receipt: ConversionReceipt) -> Path:
    """Atomically write artifact_receipt.json (dir) or <file>.receipt.json (single file)."""
    out_path = Path(output_path)
    is_single_file = out_path.is_file() or (
        not out_path.exists() and out_path.suffix.lower() in _SINGLE_FILE_RECEIPT_SUFFIXES
    )
    if is_single_file:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path = out_path.with_suffix(out_path.suffix + ".receipt.json")
    else:
        out_path.mkdir(parents=True, exist_ok=True)
        receipt_path = out_path / "artifact_receipt.json"

    payload = json.dumps(receipt.to_dict(), indent=2, ensure_ascii=False) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(receipt_path.parent),
            prefix=f".{receipt_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, receipt_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return receipt_path
