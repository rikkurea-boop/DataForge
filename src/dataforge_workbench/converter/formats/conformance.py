"""Public conformance test suite for Model Format SDK adapters (DF-169).

Verifies any custom FormatAdapter through the public API only:
- Round-trip fidelity (scalar, empty, BF16, Unicode metadata, shared/alias tensors)
- Exact range reads
- Magic detection without executing foreign code
- Invalid range rejection
- Cancel/abort behavior
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any

from .api import FormatAdapter, TensorInfo
from .registry import FormatRegistry


def _sample_fixtures() -> tuple[dict[str, object], list[tuple[TensorInfo, bytes]]]:
    metadata: dict[str, object] = {
        "name": "conformance-fixture",
        "lang": "Tiếng Việt / 日本語",
        "version": "1",
    }
    tensors: list[tuple[TensorInfo, bytes]] = [
        (TensorInfo("scalar.f32", (), "F32", 4), b"\x00\x00\x80\x3f"),
        (TensorInfo("empty.u8", (0,), "U8", 0), b""),
        (TensorInfo("weights.bf16", (2, 3), "BF16", 12), bytes(range(12))),
        (TensorInfo("unicode.đầu", (8,), "U8", 8, alias="weights.bf16"), b"ABCDEFGH"),
    ]
    return metadata, tensors


def run_conformance_suite(adapter: FormatAdapter) -> dict[str, Any]:
    """Run the public conformance suite against an adapter. Returns structured report."""
    checks: list[dict[str, Any]] = []

    def _record(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    # 1. Registry isolation & magic detection
    reg = FormatRegistry()
    reg.register(adapter)
    resolved = reg.resolve(adapter.ref)
    _record("registry_resolve", resolved is adapter)

    detected = reg.detect(adapter.magic + b"\x00" * 16)
    _record("magic_detect", detected is adapter)

    # 2. Writer & Reader required for full round-trip
    if adapter.writer is None or adapter.reader is None:
        _record("writer_reader_present", False, "Adapter must provide both writer and reader.")
        return {
            "passed": False,
            "format_ref": str(adapter.ref),
            "checks": checks,
        }
    _record("writer_reader_present", True)

    metadata, fixtures = _sample_fixtures()
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "conformance.bin"

        # 3. Write all fixtures
        writer = adapter.writer(out_path)
        writer.begin(metadata)
        for info, payload in fixtures:
            writer.append(info, 0, payload)
        writer.finalize()
        _record("write_finalize", out_path.is_file() and out_path.stat().st_size > 0)

        # 4. Detect real file header bytes
        with out_path.open("rb") as fh:
            header = fh.read(max(len(adapter.magic), reg.max_magic_bytes))
        _record("file_magic_match", reg.detect(header) is adapter)

        # 5. Inspect metadata round-trip
        reader = adapter.reader(out_path)
        got_meta = dict(reader.inspect())
        meta_ok = all(got_meta.get(k) == v for k, v in metadata.items())
        _record("metadata_roundtrip", meta_ok, f"got={got_meta}")

        # 6. Tensor descriptors & exact byte round-trip
        got_infos = {t.name: t for t in reader.iter_tensors()}
        names_ok = got_infos.keys() == {t.name for t, _ in fixtures}
        _record("tensor_set_exact", names_ok)

        bytes_ok = True
        alias_ok = True
        range_ok = True
        for info, payload in fixtures:
            if info.name not in got_infos:
                bytes_ok = False
                continue
            g = got_infos[info.name]
            if (g.shape, g.dtype, g.logical_size, g.byte_order) != (
                info.shape,
                info.dtype,
                info.logical_size,
                info.byte_order,
            ):
                bytes_ok = False
            if info.alias is not None and g.alias != info.alias:
                alias_ok = False
            got_bytes = reader.read_range(info.name, 0, info.logical_size)
            if hashlib.sha256(got_bytes).digest() != hashlib.sha256(payload).digest():
                bytes_ok = False
            if info.logical_size >= 4:
                sub = reader.read_range(info.name, 1, 3)
                if sub != payload[1:4]:
                    range_ok = False

        _record("tensor_bytes_exact", bytes_ok)
        _record("tensor_alias_preserved", alias_ok)
        _record("subrange_read_exact", range_ok)

        # 7. Reject out-of-bounds read
        oob_rejected = False
        try:
            reader.read_range("scalar.f32", 0, 999)
        except Exception:
            oob_rejected = True
        _record("oob_read_rejected", oob_rejected)

        # 8. Abort leaves no corrupted published output
        abort_path = Path(tmp) / "aborted.bin"
        w2 = adapter.writer(abort_path)
        w2.begin({"test": "abort"})
        w2.abort()
        _record("abort_clean", not abort_path.exists())

    all_passed = all(c["passed"] for c in checks)
    return {
        "passed": all_passed,
        "format_ref": str(adapter.ref),
        "checks": checks,
    }
