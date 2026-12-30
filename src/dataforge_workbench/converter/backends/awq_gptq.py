"""AWQ, GPTQ, and EXL2 quantization backend for DataForge Model Format Converter.

Supports:
- ``awq``  : 4-bit Activation-aware Weight Quantization (``GEMM`` / ``GEMV``, ``group_size=128``) via ``autoawq``.
- ``gptq`` : 4-bit / 8-bit GPTQ (``desc_act``, ``group_size=128``) via ``gptqmodel`` or ``auto_gptq``.
- ``exl2`` : ExLlamaV2 variable-bitrate quantization (``bpw`` in ``[2.5, 8.0]``) via ``exllamav2``.

All top-level imports are strictly Python stdlib + DataForge internal modules.
Optional ML libraries are probed lazily via ``importlib.util.find_spec`` and
executed inside isolated child processes with atomic staging/output replacement.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import logging
import math
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..base import (
    ConversionCancelledError,
    ConversionError,
    ConverterBackend,
    ConvertRequest,
    ConversionResult,
    ModelInspection,
    TargetFormat,
    ToolchainMissingError,
    ToolchainStatus,
    atomic_output_dir,
    safe_atomic_move,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]

SUPPORTED_METHODS: frozenset[str] = frozenset({"awq", "gptq", "exl2"})
AWQ_SUPPORTED_BITS: frozenset[int] = frozenset({4})
AWQ_SUPPORTED_KERNELS: frozenset[str] = frozenset({"gemm", "gemv"})
AWQ_GROUP_SIZES: frozenset[int] = frozenset({32, 64, 128})

GPTQ_SUPPORTED_BITS: frozenset[int] = frozenset({4, 8})
GPTQ_GROUP_SIZES: frozenset[int] = frozenset({32, 64, 128, -1})
GPTQ_ENGINES: frozenset[str] = frozenset({"auto", "gptqmodel", "auto_gptq"})

EXL2_MIN_BPW: float = 2.5
EXL2_MAX_BPW: float = 8.0
EXL2_HEAD_BITS: frozenset[int] = frozenset({4, 6, 8})

BUILTIN_CALIBRATION_PRESETS: frozenset[str] = frozenset(
    {"wikitext2", "c4", "pileval", "openorca"}
)

_SUPPORTED_CALIBRATION_EXTENSIONS: frozenset[str] = frozenset(
    {".jsonl", ".json", ".txt", ".parquet"}
)

_BPW_RE = re.compile(r"^(?:exl2[_\-]?)?(\d+(?:\.\d+)?)\s*(?:bpw)?$", re.IGNORECASE)
_BITS_RE = re.compile(r"^(?:awq|gptq)?[_\-\s]*(\d+)\s*(?:-?bit)?$", re.IGNORECASE)

_INSTALL_HINTS: dict[str, str] = {
    "awq": (
        f"{sys.executable} -m pip install --no-cache-dir autoawq  "
        "# Zero-root install inside active venv (add --user outside venv)"
    ),
    "gptq": (
        f"{sys.executable} -m pip install --no-cache-dir gptqmodel  "
        "# Zero-root install inside active venv (or auto-gptq; add --user outside venv)"
    ),
    "exl2": (
        f"{sys.executable} -m pip install --no-cache-dir exllamav2  "
        "# Zero-root install inside active venv (requires CUDA toolkit; add --user outside venv)"
    ),
}

_AUXILIARY_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "sentencepiece.bpe.model",
    "spiece.model",
    "tiktoken.model",
    "chat_template.jinja",
    "chat_template.json",
    "generation_config.json",
)


class InvalidQuantizationError(ConversionError, ValueError):
    """Raised when quantization method, bits, bpw, or calibration parameters are invalid."""


@dataclass(frozen=True, slots=True)
class CalibrationSpec:
    """Resolved calibration configuration and validation warnings."""

    mode: str  # "file" | "preset" | "unset"
    path: Path | None
    preset: str | None
    samples: int
    seq_len: int
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "path": str(self.path) if self.path is not None else None,
            "preset": self.preset,
            "samples": self.samples,
            "seq_len": self.seq_len,
        }


@dataclass(frozen=True, slots=True)
class QuantizationSpec:
    """Validated method-specific quantization parameters."""

    method: str  # "awq" | "gptq" | "exl2"
    bits: int | None = None
    group_size: int = 128
    kernel: str | None = None  # "GEMM" | "GEMV" for awq
    zero_point: bool = True
    desc_act: bool = False
    sym: bool = True
    damp_percent: float = 0.01
    engine: str = "auto"
    bpw: float | None = None
    head_bits: int = 6

    def to_quant_config(self) -> dict[str, Any]:
        if self.method == "awq":
            return {
                "quant_method": "awq",
                "w_bit": self.bits,
                "q_group_size": self.group_size,
                "version": self.kernel,
                "zero_point": self.zero_point,
            }
        if self.method == "gptq":
            return {
                "quant_method": "gptq",
                "bits": self.bits,
                "group_size": self.group_size,
                "desc_act": self.desc_act,
                "sym": self.sym,
                "damp_percent": self.damp_percent,
                "engine": self.engine,
            }
        return {
            "quant_method": "exl2",
            "bpw": self.bpw,
            "head_bits": self.head_bits,
        }


def _pkg_version(module_name: str, dist_name: str | None = None) -> str | None:
    """Probe package presence and version without importing it."""
    if importlib.util.find_spec(module_name) is None:
        return None
    target_dist = dist_name or module_name
    try:
        return importlib.metadata.version(target_dist)
    except importlib.metadata.PackageNotFoundError:
        return "installed"


def _emit_progress(
    progress_cb: ProgressCallback | None,
    fraction: float,
    message: str,
) -> None:
    if progress_cb is None:
        return
    clamped = max(0.0, min(1.0, float(fraction)))
    try:
        progress_cb(clamped, message)
    except Exception:  # pragma: no cover - callback errors must not abort cleanup
        logger.exception("Progress callback raised an unexpected error")


def _check_cancelled(cancel_event: threading.Event | None, stage: str) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ConversionCancelledError(f"Quantization cancelled during: {stage}")


def _parse_strict_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise InvalidQuantizationError(f"'{field_name}' must be an integer, got boolean.")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        raw = value.strip()
        match = _BITS_RE.match(raw)
        if match:
            return int(match.group(1))
        try:
            return int(raw)
        except ValueError as exc:
            raise InvalidQuantizationError(
                f"Invalid integer value for '{field_name}': {value!r}"
            ) from exc
    raise InvalidQuantizationError(f"'{field_name}' must be an integer, got {type(value).__name__}.")


def _parse_strict_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise InvalidQuantizationError(f"'{field_name}' must be a number, got boolean.")
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        raw = value.strip()
        match = _BPW_RE.match(raw)
        if match:
            num = float(match.group(1))
        else:
            try:
                num = float(raw)
            except ValueError as exc:
                raise InvalidQuantizationError(
                    f"Invalid numeric value for '{field_name}': {value!r}"
                ) from exc
    else:
        raise InvalidQuantizationError(f"'{field_name}' must be a number, got {type(value).__name__}.")
    if not math.isfinite(num):
        raise InvalidQuantizationError(f"'{field_name}' must be a finite number, got {value!r}.")
    return num


def _parse_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value in (0, 1):
            return bool(value)
        raise InvalidQuantizationError(f"Invalid boolean integer for '{field_name}': {value!r}")
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"true", "1", "yes", "y", "on"}:
            return True
        if norm in {"false", "0", "no", "n", "off"}:
            return False
    raise InvalidQuantizationError(f"Invalid boolean value for '{field_name}': {value!r}")


def _dir_size_bytes(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    total = 0
    for item in directory.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return total


def _copy_auxiliary_files(source_dir: Path, output_dir: Path) -> list[str]:
    copied: list[str] = []
    if not source_dir.is_dir():
        return copied
    candidates: dict[str, Path] = {}
    for name in _AUXILIARY_FILES:
        p = source_dir / name
        if p.is_file():
            candidates[name] = p
    for pattern in ("tokenizer*", "*chat_template*"):
        for p in source_dir.glob(pattern):
            if p.is_file():
                candidates[p.name] = p
    for name in sorted(candidates):
        dst = output_dir / name
        if not dst.exists():
            shutil.copy2(candidates[name], dst)
        copied.append(name)
    return copied


_PRESET_DATASET_MAP_LITERAL = (
    "{'wikitext2': ('wikitext', 'wikitext-2-raw-v1', 'test'), "
    "'c4': ('allenai/c4', 'en', 'validation'), "
    "'pileval': ('mit-han-lab/pile-val-backup', None, 'validation'), "
    "'openorca': ('Open-Orca/OpenOrca', None, 'train')}"
)


def _calibration_loader_source() -> str:
    """Return shared Python snippet defining ``_load_calibration_texts(cal_path, cal_preset, samples)``."""
    return (
        "def _load_calibration_texts(cal_path, cal_preset, samples):\n"
        "    texts = []\n"
        "    if cal_path:\n"
        "        cp = pathlib.Path(cal_path)\n"
        "        files = sorted(cp.rglob('*')) if cp.is_dir() else [cp]\n"
        "        for fp in files:\n"
        "            if not fp.is_file():\n"
        "                continue\n"
        "            sfx = fp.suffix.lower()\n"
        "            if sfx == '.jsonl':\n"
        "                for line in fp.read_text(encoding='utf-8').splitlines():\n"
        "                    if line.strip():\n"
        "                        obj = json.loads(line)\n"
        "                        texts.append(obj.get('text') or obj.get('content') or json.dumps(obj))\n"
        "            elif sfx == '.json':\n"
        "                data = json.loads(fp.read_text(encoding='utf-8'))\n"
        "                if isinstance(data, list):\n"
        "                    for item in data:\n"
        "                        texts.append(item if isinstance(item, str) else (item.get('text') or json.dumps(item)))\n"
        "            elif sfx == '.txt':\n"
        "                texts.extend(l for l in fp.read_text(encoding='utf-8').splitlines() if l.strip())\n"
        "            elif sfx == '.parquet':\n"
        "                try:\n"
        "                    import pyarrow.parquet as pq\n"
        "                    table = pq.read_table(fp)\n"
        "                    cols = table.column_names\n"
        "                    col = next((c for c in ('text', 'content', 'response') if c in cols), cols[0])\n"
        "                    texts.extend(str(v) for v in table[col].to_pylist() if v is not None and str(v).strip())\n"
        "                except ImportError:\n"
        "                    import pandas as pd\n"
        "                    df = pd.read_parquet(fp)\n"
        "                    col = next((c for c in ('text', 'content', 'response') if c in df.columns), df.columns[0])\n"
        "                    texts.extend(str(v) for v in df[col].tolist() if v is not None and str(v).strip())\n"
        "    else:\n"
        "        from datasets import load_dataset\n"
        f"        ds_map = {_PRESET_DATASET_MAP_LITERAL}\n"
        "        if cal_preset not in ds_map:\n"
        "            raise ValueError(f'Unsupported calibration preset: {cal_preset!r}')\n"
        "        ds_name = ds_map[cal_preset]\n"
        "        ds = load_dataset(ds_name[0], ds_name[1], split=f'{ds_name[2]}[:{samples}]')\n"
        "        texts = [r.get('text') or r.get('response') or r.get('content') or '' for r in ds if (r.get('text') or r.get('response') or r.get('content'))]\n"
        "    return texts[:samples]\n"
    )


def _build_awq_runner_source() -> str:
    return (
        "import argparse, json, pathlib\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--source', required=True)\n"
        "p.add_argument('--output', required=True)\n"
        "p.add_argument('--bits', type=int, required=True)\n"
        "p.add_argument('--group-size', type=int, required=True)\n"
        "p.add_argument('--version', required=True)\n"
        "p.add_argument('--zero-point', required=True)\n"
        "p.add_argument('--calibration-path', default='')\n"
        "p.add_argument('--calibration-preset', default='')\n"
        "p.add_argument('--samples', type=int, default=128)\n"
        "p.add_argument('--seq-len', type=int, default=2048)\n"
        "args = p.parse_args()\n"
        "from awq import AutoAWQForCausalLM\n"
        "from transformers import AutoTokenizer\n"
        + _calibration_loader_source()
        + "tokenizer = AutoTokenizer.from_pretrained(args.source, use_fast=True)\n"
        "model = AutoAWQForCausalLM.from_pretrained(args.source)\n"
        "qcfg = {'zero_point': args.zero_point.lower() == 'true', 'q_group_size': args.group_size, 'w_bit': args.bits, 'version': args.version}\n"
        "calib_texts = _load_calibration_texts(args.calibration_path, args.calibration_preset, args.samples)\n"
        "model.quantize(tokenizer, quant_config=qcfg, calib_data=calib_texts, n_parallel_calib_samples=min(args.samples, 64), max_calib_seq_len=args.seq_len)\n"
        "model.save_quantized(args.output)\n"
        "tokenizer.save_pretrained(args.output)\n"
    )


def _build_gptq_runner_source() -> str:
    return (
        "import argparse, json, pathlib\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--source', required=True)\n"
        "p.add_argument('--output', required=True)\n"
        "p.add_argument('--engine', required=True)\n"
        "p.add_argument('--bits', type=int, required=True)\n"
        "p.add_argument('--group-size', type=int, required=True)\n"
        "p.add_argument('--desc-act', required=True)\n"
        "p.add_argument('--sym', required=True)\n"
        "p.add_argument('--damp-percent', type=float, required=True)\n"
        "p.add_argument('--calibration-path', default='')\n"
        "p.add_argument('--calibration-preset', default='')\n"
        "p.add_argument('--samples', type=int, default=128)\n"
        "p.add_argument('--seq-len', type=int, default=2048)\n"
        "args = p.parse_args()\n"
        "from transformers import AutoTokenizer\n"
        "tok = AutoTokenizer.from_pretrained(args.source, use_fast=True)\n"
        + _calibration_loader_source()
        + "texts = _load_calibration_texts(args.calibration_path, args.calibration_preset, args.samples)\n"
        "desc_act = args.desc_act.lower() == 'true'\n"
        "sym = args.sym.lower() == 'true'\n"
        "if args.engine == 'gptqmodel':\n"
        "    from gptqmodel import GPTQModel, QuantizeConfig\n"
        "    qcfg = QuantizeConfig(bits=args.bits, group_size=args.group_size, desc_act=desc_act, sym=sym, damp_percent=args.damp_percent)\n"
        "    model = GPTQModel.load(args.source, qcfg)\n"
        "    model.quantize(texts)\n"
        "    model.save(args.output)\n"
        "else:\n"
        "    from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig\n"
        "    qcfg = BaseQuantizeConfig(bits=args.bits, group_size=args.group_size, desc_act=desc_act, sym=sym, damp_percent=args.damp_percent)\n"
        "    examples = [tok(t, truncation=True, max_length=args.seq_len, return_tensors='pt') for t in texts]\n"
        "    model = AutoGPTQForCausalLM.from_pretrained(args.source, qcfg)\n"
        "    model.quantize(examples)\n"
        "    model.save_quantized(args.output)\n"
        "tok.save_pretrained(args.output)\n"
    )


def _build_exl2_runner_source() -> str:
    return (
        "import argparse, pathlib, subprocess, sys, tempfile\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--source', required=True)\n"
        "p.add_argument('--output', required=True)\n"
        "p.add_argument('--bpw', type=float, required=True)\n"
        "p.add_argument('--head-bits', type=int, default=6)\n"
        "p.add_argument('--calibration-path', default='')\n"
        "p.add_argument('--calibration-preset', default='')\n"
        "p.add_argument('--samples', type=int, default=128)\n"
        "p.add_argument('--seq-len', type=int, default=2048)\n"
        "args = p.parse_args()\n"
        "cmd = [sys.executable, '-m', 'exllamav2.conversion.convert_exl2', '-i', args.source, '-o', args.output, '-b', str(args.bpw), '-hb', str(args.head_bits), '-nr', str(args.samples), '-l', str(args.seq_len)]\n"
        "tmp_dir = None\n"
        "cal_path = args.calibration_path\n"
        "if not cal_path and args.calibration_preset:\n"
        "    from datasets import load_dataset\n"
        f"    ds_map = {_PRESET_DATASET_MAP_LITERAL}\n"
        "    if args.calibration_preset not in ds_map:\n"
        "        raise ValueError(f'Unsupported calibration preset: {args.calibration_preset!r}')\n"
        "    ds_name = ds_map[args.calibration_preset]\n"
        "    ds = load_dataset(ds_name[0], ds_name[1], split=f'{ds_name[2]}[:{args.samples}]')\n"
        "    tmp_dir = tempfile.TemporaryDirectory(prefix='exl2_cal_')\n"
        "    pq_path = pathlib.Path(tmp_dir.name) / f'{args.calibration_preset}.parquet'\n"
        "    ds.to_parquet(str(pq_path))\n"
        "    cal_path = str(pq_path)\n"
        "if cal_path:\n"
        "    cmd.extend(['-c', cal_path])\n"
        "try:\n"
        "    subprocess.run(cmd, check=True)\n"
        "finally:\n"
        "    if tmp_dir is not None:\n"
        "        tmp_dir.cleanup()\n"
    )


class AwqGptqBackend(ConverterBackend):
    """Quantize HuggingFace SafeTensors models to AWQ, GPTQ, or EXL2."""

    name: str = "awq_gptq"
    supported_methods: frozenset[str] = SUPPORTED_METHODS

    def supported_targets(self) -> set[TargetFormat]:
        targets = {
            getattr(TargetFormat, name, None)
            for name in ("AWQ", "GPTQ", "EXL2")
        }
        return {t for t in targets if t is not None}

    def supports_method(self, method: str) -> bool:
        return method.strip().lower() in self.supported_methods

    def check_toolchain(self, method: str | None = None) -> ToolchainStatus:
        """Lazily probe ``autoawq``, ``gptqmodel``/``auto_gptq``, and ``exllamav2``."""
        if method is not None:
            norm = method.strip().lower()
            if norm not in self.supported_methods:
                raise InvalidQuantizationError(
                    f"Unsupported quantization method {method!r}. Expected one of {sorted(self.supported_methods)}."
                )
            return self._check_method_toolchain(norm)

        versions: dict[str, str] = {}
        missing_packages: list[str] = []
        ready_methods: list[str] = []

        awq_ver = _pkg_version("awq", "autoawq")
        if awq_ver is not None:
            versions["autoawq"] = awq_ver
            ready_methods.append("awq")
        else:
            missing_packages.append("autoawq")

        gptqmodel_ver = _pkg_version("gptqmodel", "gptqmodel")
        autogptq_ver = _pkg_version("auto_gptq", "auto-gptq")
        if gptqmodel_ver is not None:
            versions["gptqmodel"] = gptqmodel_ver
        if autogptq_ver is not None:
            versions["auto_gptq"] = autogptq_ver
        if gptqmodel_ver is not None or autogptq_ver is not None:
            ready_methods.append("gptq")
        else:
            missing_packages.append("gptqmodel|auto_gptq")

        exl2_ver = _pkg_version("exllamav2", "exllamav2")
        if exl2_ver is not None:
            versions["exllamav2"] = exl2_ver
            ready_methods.append("exl2")
        else:
            missing_packages.append("exllamav2")

        for core_mod in ("torch", "transformers", "safetensors"):
            core_ver = _pkg_version(core_mod)
            if core_ver is not None:
                versions[core_mod] = core_ver

        available = len(ready_methods) > 0
        if available:
            msg = f"AWQ/GPTQ/EXL2 tools ready for: {', '.join(ready_methods)}"
            if missing_packages:
                msg += f" (missing optional: {', '.join(missing_packages)})"
        else:
            msg = (
                "No AWQ/GPTQ/EXL2 quantization packages found "
                f"(missing: {', '.join(missing_packages)})."
            )

        hint = " ; ".join(_INSTALL_HINTS[m] for m in ("awq", "gptq", "exl2"))
        return ToolchainStatus(
            backend=self.name,
            available=available,
            versions=versions,
            missing_packages=missing_packages,
            message=msg,
            install_hint=hint,
        )

    def _check_method_toolchain(
        self,
        method: str,
        preferred_gptq_engine: str = "auto",
    ) -> ToolchainStatus:
        versions: dict[str, str] = {}
        missing: list[str] = []
        hint = _INSTALL_HINTS[method]

        if method == "awq":
            ver = _pkg_version("awq", "autoawq")
            if ver is not None:
                versions["autoawq"] = ver
                available = True
                msg = f"autoawq=={ver} available."
            else:
                missing.append("autoawq")
                available = False
                msg = f"Missing required package 'autoawq' for AWQ quantization. Install: {hint}"
        elif method == "gptq":
            gm_ver = _pkg_version("gptqmodel", "gptqmodel")
            ag_ver = _pkg_version("auto_gptq", "auto-gptq")
            if gm_ver is not None:
                versions["gptqmodel"] = gm_ver
            if ag_ver is not None:
                versions["auto_gptq"] = ag_ver

            if preferred_gptq_engine == "gptqmodel":
                available = gm_ver is not None
                if not available:
                    missing.append("gptqmodel")
            elif preferred_gptq_engine == "auto_gptq":
                available = ag_ver is not None
                if not available:
                    missing.append("auto_gptq")
            else:
                available = gm_ver is not None or ag_ver is not None
                if not available:
                    missing.append("gptqmodel|auto_gptq")

            if available:
                selected = (
                    preferred_gptq_engine
                    if preferred_gptq_engine != "auto"
                    else ("gptqmodel" if gm_ver is not None else "auto_gptq")
                )
                msg = f"GPTQ toolchain ready ({selected}=={versions[selected]})."
            else:
                msg = (
                    f"Missing required GPTQ package ({', '.join(missing)}). "
                    f"Install: {hint}"
                )
        elif method == "exl2":
            ver = _pkg_version("exllamav2", "exllamav2")
            if ver is not None:
                versions["exllamav2"] = ver
                available = True
                msg = f"exllamav2=={ver} available."
            else:
                missing.append("exllamav2")
                available = False
                msg = f"Missing required package 'exllamav2' for EXL2 quantization. Install: {hint}"
        else:  # pragma: no cover - guarded above
            raise InvalidQuantizationError(f"Unsupported method: {method!r}")

        return ToolchainStatus(
            backend=self.name,
            available=available,
            version=next(iter(versions.values()), None) if available else None,
            versions=versions,
            missing_packages=missing,
            message=msg,
            install_hint=hint,
        )

    def resolve_method(self, request: ConvertRequest, method: str | None = None) -> str:
        """Resolve and validate the target quantization method (``awq``, ``gptq``, or ``exl2``)."""
        options = dict(getattr(request, "options", None) or {})
        raw: Any = method
        if raw is None:
            raw = options.get("method") or options.get("quant_method")
        if raw is None:
            tgt = getattr(request, "target_format", None)
            tgt_val = tgt.value if hasattr(tgt, "value") else tgt
            if isinstance(tgt_val, str) and tgt_val.strip().lower() in self.supported_methods:
                raw = tgt_val
        if raw is None:
            quant = getattr(request, "quantization", None)
            if isinstance(quant, str):
                q_lower = quant.strip().lower()
                for candidate in ("awq", "gptq", "exl2"):
                    if q_lower == candidate or q_lower.startswith(f"{candidate}_") or q_lower.startswith(f"{candidate}-"):
                        raw = candidate
                        break

        if raw is None or not str(raw).strip():
            raise InvalidQuantizationError(
                "Missing quantization method. Specify 'method' in ('awq', 'gptq', 'exl2')."
            )
        norm = str(raw).strip().lower()
        if norm not in self.supported_methods:
            raise InvalidQuantizationError(
                f"Unsupported quantization method {raw!r}. Expected one of {sorted(self.supported_methods)}."
            )
        return norm

    def validate_quant_spec(
        self,
        request: ConvertRequest,
        *,
        method: str | None = None,
    ) -> QuantizationSpec:
        """Parse and strictly validate AWQ / GPTQ / EXL2 parameters."""
        resolved_method = self.resolve_method(request, method=method)
        options = dict(getattr(request, "options", None) or {})
        quant_str = getattr(request, "quantization", None)

        if resolved_method == "awq":
            raw_bits = options.get("bits", options.get("w_bit"))
            if raw_bits is None and isinstance(quant_str, str) and any(ch.isdigit() for ch in quant_str):
                raw_bits = quant_str
            bits = 4 if raw_bits is None else _parse_strict_int(raw_bits, "bits")
            if bits not in AWQ_SUPPORTED_BITS:
                raise InvalidQuantizationError(
                    f"AWQ only supports {sorted(AWQ_SUPPORTED_BITS)}-bit quantization, got {bits}-bit."
                )

            raw_kernel = (
                options.get("kernel")
                or options.get("version")
                or options.get("awq_version")
                or "gemm"
            )
            kernel_norm = str(raw_kernel).strip().lower()
            if kernel_norm not in AWQ_SUPPORTED_KERNELS:
                raise InvalidQuantizationError(
                    f"Unsupported AWQ kernel {raw_kernel!r}. Expected 'gemm' or 'gemv'."
                )

            raw_gs = options.get("group_size", options.get("q_group_size", 128))
            group_size = _parse_strict_int(raw_gs, "group_size")
            if group_size not in AWQ_GROUP_SIZES:
                raise InvalidQuantizationError(
                    f"Unsupported AWQ group_size {group_size}. Expected one of {sorted(AWQ_GROUP_SIZES)}."
                )

            return QuantizationSpec(
                method="awq",
                bits=bits,
                group_size=group_size,
                kernel=kernel_norm.upper(),
                zero_point=_parse_bool(options.get("zero_point", True), "zero_point"),
            )

        if resolved_method == "gptq":
            raw_bits = options.get("bits")
            if raw_bits is None and isinstance(quant_str, str) and any(ch.isdigit() for ch in quant_str):
                raw_bits = quant_str
            bits = 4 if raw_bits is None else _parse_strict_int(raw_bits, "bits")
            if bits not in GPTQ_SUPPORTED_BITS:
                raise InvalidQuantizationError(
                    f"GPTQ only supports {sorted(GPTQ_SUPPORTED_BITS)}-bit quantization, got {bits}-bit."
                )

            raw_gs = options.get("group_size", 128)
            group_size = _parse_strict_int(raw_gs, "group_size")
            if group_size not in GPTQ_GROUP_SIZES:
                raise InvalidQuantizationError(
                    f"Unsupported GPTQ group_size {group_size}. Expected one of {sorted(GPTQ_GROUP_SIZES)}."
                )

            damp_percent = _parse_strict_float(options.get("damp_percent", 0.01), "damp_percent")
            if not (0.0 < damp_percent < 1.0):
                raise InvalidQuantizationError(
                    f"GPTQ damp_percent must be strictly between 0 and 1, got {damp_percent}."
                )

            raw_engine = str(options.get("engine", options.get("gptq_engine", "auto"))).strip().lower()
            if raw_engine not in GPTQ_ENGINES:
                raise InvalidQuantizationError(
                    f"Unsupported GPTQ engine {raw_engine!r}. Expected one of {sorted(GPTQ_ENGINES)}."
                )

            return QuantizationSpec(
                method="gptq",
                bits=bits,
                group_size=group_size,
                desc_act=_parse_bool(options.get("desc_act", False), "desc_act"),
                sym=_parse_bool(options.get("sym", True), "sym"),
                damp_percent=damp_percent,
                engine=raw_engine,
            )

        # exl2
        raw_bpw = options.get("bpw", options.get("bits_per_weight"))
        if raw_bpw is None and isinstance(quant_str, str) and any(ch.isdigit() for ch in quant_str):
            raw_bpw = quant_str
        bpw = 4.0 if raw_bpw is None else _parse_strict_float(raw_bpw, "bpw")
        if bpw < EXL2_MIN_BPW or bpw > EXL2_MAX_BPW:
            raise InvalidQuantizationError(
                f"EXL2 bpw target must be between {EXL2_MIN_BPW} and {EXL2_MAX_BPW}, got {bpw}."
            )

        head_bits = _parse_strict_int(options.get("head_bits", 6), "head_bits")
        if head_bits not in EXL2_HEAD_BITS:
            raise InvalidQuantizationError(
                f"EXL2 head_bits must be one of {sorted(EXL2_HEAD_BITS)}, got {head_bits}."
            )

        return QuantizationSpec(
            method="exl2",
            bpw=round(bpw, 4),
            head_bits=head_bits,
        )

    def validate_calibration(
        self,
        request: ConvertRequest,
        *,
        dry_run: bool = False,
    ) -> CalibrationSpec:
        """Validate calibration dataset path or built-in calibration preset.

        Fail-closed when running non-dry-run if neither a valid calibration data
        path nor an explicit built-in calibration preset is supplied.
        """
        options = dict(getattr(request, "options", None) or {})

        raw_path = (
            options.get("calibration_path")
            or options.get("calibration_data_path")
            or options.get("dataset_path")
            or getattr(request, "calibration_file", None)
        )
        raw_preset = (
            options.get("calibration_preset")
            or options.get("builtin_calibration_preset")
            or options.get("calibration_dataset")
        )

        samples = _parse_strict_int(options.get("calibration_samples", 128), "calibration_samples")
        if samples < 1:
            raise InvalidQuantizationError(f"calibration_samples must be >= 1, got {samples}.")

        seq_len = _parse_strict_int(
            options.get("calibration_seq_len", options.get("seq_len", 2048)),
            "calibration_seq_len",
        )
        if seq_len < 32:
            raise InvalidQuantizationError(f"calibration_seq_len must be >= 32, got {seq_len}.")

        warnings: list[str] = []

        if raw_path is not None:
            path_str = str(raw_path).strip()
            if not path_str:
                raise InvalidQuantizationError("calibration_path cannot be empty.")
            cal_path = Path(path_str).expanduser().resolve()
            if not dry_run:
                if not cal_path.exists():
                    raise InvalidQuantizationError(
                        f"Calibration data path does not exist: '{cal_path}'."
                    )
                if cal_path.is_file():
                    if cal_path.stat().st_size == 0:
                        raise InvalidQuantizationError(
                            f"Calibration data file is empty: '{cal_path}'."
                        )
                elif cal_path.is_dir():
                    valid_files = [
                        p
                        for p in cal_path.rglob("*")
                        if p.is_file()
                        and p.suffix.lower() in _SUPPORTED_CALIBRATION_EXTENSIONS
                        and p.stat().st_size > 0
                    ]
                    if not valid_files:
                        raise InvalidQuantizationError(
                            f"Calibration directory '{cal_path}' contains no non-empty "
                            f"{sorted(_SUPPORTED_CALIBRATION_EXTENSIONS)} files."
                        )
                else:
                    raise InvalidQuantizationError(
                        f"Calibration path is neither a regular file nor directory: '{cal_path}'."
                    )
            elif not cal_path.exists():
                warnings.append(
                    f"Calibration path '{cal_path}' does not exist yet; "
                    "ensure it exists before non-dry-run quantization."
                )
            return CalibrationSpec(
                mode="file",
                path=cal_path,
                preset=None,
                samples=samples,
                seq_len=seq_len,
                warnings=tuple(warnings),
            )

        if raw_preset is not None:
            preset_norm = str(raw_preset).strip().lower()
            if preset_norm not in BUILTIN_CALIBRATION_PRESETS:
                raise InvalidQuantizationError(
                    f"Unknown calibration_preset {raw_preset!r}. "
                    f"Expected one of {sorted(BUILTIN_CALIBRATION_PRESETS)}."
                )
            preset_warning = (
                f"Using built-in calibration preset '{preset_norm}' without custom domain calibration data; "
                "quantization accuracy may degrade on specialized or non-English distributions."
            )
            warnings.append(preset_warning)
            logger.warning(preset_warning)
            return CalibrationSpec(
                mode="preset",
                path=None,
                preset=preset_norm,
                samples=samples,
                seq_len=seq_len,
                warnings=tuple(warnings),
            )

        if not dry_run:
            raise InvalidQuantizationError(
                "Calibration data is required for AWQ/GPTQ/EXL2 quantization. "
                "Provide 'calibration_path' or an explicit 'calibration_preset' "
                f"({', '.join(sorted(BUILTIN_CALIBRATION_PRESETS))})."
            )

        missing_cal_warning = (
            "No calibration_path or calibration_preset supplied; "
            "non-dry-run execution will fail-closed unless calibration data or an explicit preset is provided."
        )
        warnings.append(missing_cal_warning)
        return CalibrationSpec(
            mode="unset",
            path=None,
            preset=None,
            samples=samples,
            seq_len=seq_len,
            warnings=tuple(warnings),
        )

    def estimate_bytes(
        self,
        inspection: ModelInspection,
        request: ConvertRequest,
    ) -> tuple[int, int]:
        """Estimate output and peak disk bytes for AWQ, GPTQ, or EXL2 quantization."""
        spec = self.validate_quant_spec(request)
        source_bytes = (
            getattr(inspection, "size_bytes", 0)
            or getattr(inspection, "total_size_bytes", 0)
            or _dir_size_bytes(Path(request.source_path))
        )
        source_bytes = max(1, int(source_bytes))
        params = int(
            getattr(inspection, "estimated_params", 0)
            or getattr(inspection, "num_parameters", 0)
            or 0
        )

        if spec.method == "awq":
            effective_bpw = 4.5  # 4-bit weights + FP16 scales/zeros
        elif spec.method == "gptq":
            effective_bpw = 4.5 if spec.bits == 4 else 8.5
        else:
            effective_bpw = float(spec.bpw or 4.0) * 1.05

        if params > 0:
            estimated_out = max(1, int(params * (effective_bpw / 8.0)))
        else:
            estimated_out = max(1, int(source_bytes * (effective_bpw / 16.0)))

        # Peak includes source weights + staged quantized weights + calibration activations/measurements
        estimated_peak = source_bytes + int(estimated_out * 1.15)
        return estimated_out, max(estimated_out, estimated_peak)

    def build_command_plan(
        self,
        *,
        source_path: Path,
        output_path: Path,
        spec: QuantizationSpec,
        calibration: CalibrationSpec,
        resolved_engine: str | None = None,
    ) -> list[list[str]]:
        """Build deterministic command_plan steps for AWQ, GPTQ, or EXL2."""
        cal_path_str = str(calibration.path) if calibration.path is not None else ""
        cal_preset_str = calibration.preset or ""

        if spec.method == "awq":
            cmd = [
                sys.executable,
                "-c",
                _build_awq_runner_source(),
                "--source",
                str(source_path),
                "--output",
                str(output_path),
                "--bits",
                str(spec.bits),
                "--group-size",
                str(spec.group_size),
                "--version",
                str(spec.kernel),
                "--zero-point",
                "true" if spec.zero_point else "false",
                "--calibration-path",
                cal_path_str,
                "--calibration-preset",
                cal_preset_str,
                "--samples",
                str(calibration.samples),
                "--seq-len",
                str(calibration.seq_len),
            ]
            return [cmd]

        if spec.method == "gptq":
            engine = resolved_engine or (
                spec.engine if spec.engine != "auto" else "gptqmodel"
            )
            cmd = [
                sys.executable,
                "-c",
                _build_gptq_runner_source(),
                "--source",
                str(source_path),
                "--output",
                str(output_path),
                "--engine",
                engine,
                "--bits",
                str(spec.bits),
                "--group-size",
                str(spec.group_size),
                "--desc-act",
                "true" if spec.desc_act else "false",
                "--sym",
                "true" if spec.sym else "false",
                "--damp-percent",
                str(spec.damp_percent),
                "--calibration-path",
                cal_path_str,
                "--calibration-preset",
                cal_preset_str,
                "--samples",
                str(calibration.samples),
                "--seq-len",
                str(calibration.seq_len),
            ]
            return [cmd]

        bpw_val = float(spec.bpw if spec.bpw is not None else 4.0)
        cmd = [
            sys.executable,
            "-c",
            _build_exl2_runner_source(),
            "--source",
            str(source_path),
            "--output",
            str(output_path),
            "--bpw",
            f"{bpw_val:.4g}",
            "--head-bits",
            str(spec.head_bits),
            "--calibration-path",
            cal_path_str,
            "--calibration-preset",
            cal_preset_str,
            "--samples",
            str(calibration.samples),
            "--seq-len",
            str(calibration.seq_len),
        ]
        return [cmd]

    def _resolve_gptq_engine(self, spec: QuantizationSpec, toolchain: ToolchainStatus) -> str:
        if spec.engine != "auto":
            return spec.engine
        if "gptqmodel" in toolchain.versions:
            return "gptqmodel"
        if "auto_gptq" in toolchain.versions:
            return "auto_gptq"
        return "gptqmodel"

    def _validate_source_dir(self, source_path: Path) -> None:
        if not source_path.is_dir():
            raise ConversionError(f"Source HF SafeTensors directory does not exist: '{source_path}'.")
        if not (source_path / "config.json").is_file():
            raise ConversionError(f"Source directory '{source_path}' is missing 'config.json'.")
        has_weights = any(source_path.glob("*.safetensors")) or any(source_path.glob("*.bin"))
        if not has_weights:
            raise ConversionError(
                f"No '*.safetensors' or '*.bin' weight files found in '{source_path}'."
            )

    def _run_subprocess(
        self,
        cmd: list[str],
        *,
        progress_cb: ProgressCallback | None,
        cancel_event: threading.Event | None,
    ) -> list[str]:
        logs: list[str] = []
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                _check_cancelled(cancel_event, "quantization subprocess")
                stripped = line.rstrip()
                if stripped:
                    logs.append(stripped)
                    _emit_progress(progress_cb, 0.55, stripped[:160])
            rc = proc.wait()
        except ConversionCancelledError:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
        if rc != 0:
            tail = "\n".join(logs[-20:])
            raise ConversionError(
                f"Quantization process failed with exit code {rc}.\n{tail}".strip()
            )
        return logs

    def convert(
        self,
        request: ConvertRequest,
        inspection: ModelInspection | None = None,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        *,
        dry_run: bool | None = None,
        method: str | None = None,
    ) -> ConversionResult:
        """Validate, plan (dry-run), or execute AWQ / GPTQ / EXL2 quantization."""
        t0 = time.monotonic()
        effective_dry_run = (
            bool(dry_run)
            if dry_run is not None
            else bool(getattr(request, "dry_run", False))
        )
        warnings: list[str] = []
        fallback_target: Any = (
            method
            or getattr(request, "target_format", None)
            or (getattr(request, "options", None) or {}).get("method")
            or "unknown"
        )
        resolved_target: str | TargetFormat = fallback_target
        toolchain: ToolchainStatus | None = None

        try:
            _check_cancelled(cancel_event, "startup")
            _emit_progress(progress_cb, 0.05, "Validating quantization parameters and calibration")

            spec = self.validate_quant_spec(request, method=method)
            resolved_target = spec.method
            calibration = self.validate_calibration(request, dry_run=effective_dry_run)
            warnings = list(calibration.warnings)

            source_path = Path(request.source_path).expanduser().resolve()
            default_out = source_path.parent / f"{source_path.name}-{spec.method}"
            output_path = Path(request.output_path or default_out).expanduser().resolve()

            toolchain = self._check_method_toolchain(spec.method, preferred_gptq_engine=spec.engine)
            resolved_engine = (
                self._resolve_gptq_engine(spec, toolchain)
                if spec.method == "gptq"
                else ("autoawq" if spec.method == "awq" else "exllamav2")
            )

            if inspection is not None:
                est_out, est_peak = self.estimate_bytes(inspection, request)
            else:
                src_bytes = _dir_size_bytes(source_path) if source_path.is_dir() else 0
                est_out = max(1, int(src_bytes * 0.30)) if src_bytes else 0
                est_peak = src_bytes + est_out

            if effective_dry_run:
                if not source_path.is_dir():
                    warnings.append(
                        f"Source directory '{source_path}' does not exist yet; verify path before execution."
                    )
                if not toolchain.available:
                    warnings.append(toolchain.message)

                command_plan = self.build_command_plan(
                    source_path=source_path,
                    output_path=output_path,
                    spec=spec,
                    calibration=calibration,
                    resolved_engine=resolved_engine,
                )
                plan = {
                    "method": spec.method,
                    "engine": resolved_engine,
                    "source_path": str(source_path),
                    "output_path": str(output_path),
                    "quant_config": spec.to_quant_config(),
                    "calibration": calibration.to_dict(),
                    "estimated_output_bytes": est_out,
                    "estimated_peak_bytes": est_peak,
                    "toolchain": toolchain.to_dict(),
                }
                _emit_progress(progress_cb, 1.0, "Dry-run quantization plan generated")
                return ConversionResult(
                    success=True,
                    target_format=spec.method,
                    backend=self.name,
                    output_path=output_path,
                    status="dry_run",
                    dry_run=True,
                    duration_seconds=round(time.monotonic() - t0, 3),
                    command_plan=command_plan,
                    plan=plan,
                    warnings=warnings,
                    metadata={
                        "method": spec.method,
                        "engine": resolved_engine,
                        "quant_config": spec.to_quant_config(),
                        "calibration": calibration.to_dict(),
                        "toolchain_available": toolchain.available,
                    },
                )

            # Non-dry-run execution: fail-closed checks before spawning heavy child process.
            self._validate_source_dir(source_path)

            if output_path.exists() and not getattr(request, "overwrite", False):
                raise ConversionError(
                    f"Output path already exists and overwrite=False: '{output_path}'."
                )

            if not toolchain.available:
                raise ToolchainMissingError(
                    f"{toolchain.message}\nInstall hint: {toolchain.install_hint}"
                )

            _check_cancelled(cancel_event, "toolchain check")
            _emit_progress(progress_cb, 0.15, f"Staging {spec.method.upper()} quantization")

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with atomic_output_dir(output_path.parent, prefix=f".{output_path.name}.work_") as work_dir:
                staged_output = work_dir / "quantized"
                staged_output.mkdir(parents=True, exist_ok=True)

                command_plan = self.build_command_plan(
                    source_path=source_path,
                    output_path=staged_output,
                    spec=spec,
                    calibration=calibration,
                    resolved_engine=resolved_engine,
                )
                logs: list[str] = []
                for step in command_plan:
                    _check_cancelled(cancel_event, "quantization execution")
                    logs.extend(
                        self._run_subprocess(
                            step,
                            progress_cb=progress_cb,
                            cancel_event=cancel_event,
                        )
                    )

                _copy_auxiliary_files(source_path, staged_output)
                _emit_progress(progress_cb, 0.92, "Committing quantized output atomically")
                final_path = safe_atomic_move(
                    staged_output,
                    output_path,
                    overwrite=bool(getattr(request, "overwrite", False)),
                )

            out_bytes = _dir_size_bytes(final_path)
            _emit_progress(progress_cb, 1.0, f"{spec.method.upper()} quantization completed")
            return ConversionResult(
                success=True,
                target_format=spec.method,
                backend=self.name,
                output_path=final_path,
                status="completed",
                dry_run=False,
                duration_seconds=round(time.monotonic() - t0, 3),
                output_size_bytes=out_bytes,
                command_plan=command_plan,
                plan={
                    "method": spec.method,
                    "engine": resolved_engine,
                    "quant_config": spec.to_quant_config(),
                    "calibration": calibration.to_dict(),
                },
                warnings=warnings,
                metadata={
                    "method": spec.method,
                    "engine": resolved_engine,
                    "quant_config": spec.to_quant_config(),
                    "calibration": calibration.to_dict(),
                    "log_lines": len(logs),
                },
            )
        except ConversionCancelledError as exc:
            return ConversionResult(
                success=False,
                target_format=resolved_target,
                backend=self.name,
                output_path=None,
                status="cancelled",
                cancelled=True,
                dry_run=effective_dry_run,
                duration_seconds=round(time.monotonic() - t0, 3),
                warnings=warnings,
                error=str(exc),
            )
        except (
            InvalidQuantizationError,
            ToolchainMissingError,
            ConversionError,
            OSError,
            ValueError,
            RuntimeError,
        ) as exc:
            meta: dict[str, Any] = {}
            if toolchain is not None:
                meta["toolchain"] = toolchain.to_dict()
                meta["missing_packages"] = list(toolchain.missing_packages)
                meta["install_hint"] = toolchain.install_hint
            return ConversionResult(
                success=False,
                target_format=resolved_target,
                backend=self.name,
                output_path=None,
                status="failed",
                dry_run=effective_dry_run,
                duration_seconds=round(time.monotonic() - t0, 3),
                warnings=warnings,
                error=str(exc),
                metadata=meta,
            )


__all__ = [
    "AWQ_GROUP_SIZES",
    "AWQ_SUPPORTED_BITS",
    "AWQ_SUPPORTED_KERNELS",
    "BUILTIN_CALIBRATION_PRESETS",
    "EXL2_HEAD_BITS",
    "EXL2_MAX_BPW",
    "EXL2_MIN_BPW",
    "GPTQ_ENGINES",
    "GPTQ_GROUP_SIZES",
    "GPTQ_SUPPORTED_BITS",
    "SUPPORTED_METHODS",
    "AwqGptqBackend",
    "CalibrationSpec",
    "InvalidQuantizationError",
    "QuantizationSpec",
]
