from __future__ import annotations

import inspect
import json
import logging
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataforge_workbench.converter.backends.base import (
    ConversionCancelledError,
    ConversionError,
    ConversionRequest,
    ConverterBackend,
    ModelInspection,
    ProgressCallback,
    SourceFormat,
    TargetFormat,
    ToolchainMissingError,
    atomic_output_dir,
    emit_progress,
    safe_atomic_move,
)

# Integrations with DataForge Studio guard & preservation modules.
# Fallbacks keep this backend importable and runnable in isolated test environments.
try:
    from dataforge_workbench.studio.gguf_quant_guard import evaluate_imatrix_usage
except ImportError:  # pragma: no cover

    def evaluate_imatrix_usage(
        quant_type: str,
        has_imatrix: bool = False,
        **_: Any,
    ) -> dict[str, Any]:
        q = quant_type.upper()
        requires_imatrix = q in {"IQ3_XXS", "IQ4_XS"}
        return {
            "required": q == "IQ3_XXS",
            "recommended": requires_imatrix,
            "allow_without_imatrix": q != "IQ3_XXS",
            "reason": (
                f"{q} strongly benefits from an importance matrix (imatrix) to prevent severe perplexity degradation."
                if requires_imatrix and not has_imatrix
                else "Quantization configuration validated."
            ),
        }


try:
    from dataforge_workbench.studio.quant_preservation import build_gguf_tensor_type_rules
except ImportError:  # pragma: no cover

    def build_gguf_tensor_type_rules(
        quant_type: str,
        architecture: str = "",
        **_: Any,
    ) -> list[str]:
        q = quant_type.upper()
        if q in {"F16", "BF16", "Q8_0"}:
            return []
        return [
            r"token_embd\.weight=q6_k",
            r"output\.weight=q6_k",
        ]


logger = logging.getLogger(__name__)

SUPPORTED_GGUF_QUANTS: frozenset[str] = frozenset(
    {
        "F16",
        "BF16",
        "Q8_0",
        "Q6_K",
        "Q5_K_M",
        "Q5_K_S",
        "Q4_K_M",
        "Q4_K_S",
        "IQ4_NL",
        "IQ4_XS",
        "IQ3_XXS",
    }
)

# Approximate average bytes per parameter (including block scales/mins)
BYTES_PER_PARAM: dict[str, float] = {
    "F16": 2.00,
    "BF16": 2.00,
    "Q8_0": 1.07,
    "Q6_K": 0.83,
    "Q5_K_M": 0.72,
    "Q5_K_S": 0.69,
    "Q4_K_M": 0.61,
    "Q4_K_S": 0.58,
    "IQ4_NL": 0.57,
    "IQ4_XS": 0.55,
    "IQ3_XXS": 0.41,
}

# Architectures/families known to overflow FP16 activations/weights and require BF16 intermediate
BF16_REQUIRED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"gemma[\s\-_]?2", re.IGNORECASE),
    re.compile(r"gemma[\s\-_]?3", re.IGNORECASE),
    re.compile(r"llama[\s\-_]?3(?:[\._\-]?[0-9])?", re.IGNORECASE),
)

# Regex patterns to extract progress from llama.cpp tools
_RATIO_RE = re.compile(r"\[\s*(\d+)\s*/\s*(\d+)\s*\]")
_PERCENT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
_CHUNK_RE = re.compile(r"chunk\s+(\d+)\s*/\s*(\d+)", re.IGNORECASE)

_ZERO_ROOT_INSTALL_HINT = (
    "Install llama.cpp without root privileges:\n"
    "  mkdir -p ~/.dataforge/toolchains && cd ~/.dataforge/toolchains\n"
    "  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git\n"
    "  cd llama.cpp && cmake -B build -DLLAMA_CURL=OFF && "
    "cmake --build build --target llama-quantize llama-imatrix -j\n"
    "  pip install --user -r requirements/requirements-convert_hf_to_gguf.txt\n"
    "Or set DATAFORGE_LLAMA_CPP_DIR=/path/to/llama.cpp"
)


@dataclass(slots=True)
class CommandPlanStep:
    """Represents a single stage in the GGUF conversion pipeline."""

    name: str
    argv: list[str]
    weight_start: float
    weight_end: float


class GgufConverterBackend(ConverterBackend):
    """DataForge backend for converting HuggingFace/LoRA models into GGUF."""

    ENV_LLAMA_CPP_DIR = "DATAFORGE_LLAMA_CPP_DIR"
    DEFAULT_TOOLCHAIN_DIR = Path.home() / ".dataforge" / "toolchains" / "llama.cpp"

    def __init__(
        self,
        *,
        python_executable: str | None = None,
        toolchain_dir: Path | None = None,
        cancel_grace_seconds: float = 3.0,
    ) -> None:
        self._python_executable = python_executable or sys.executable
        self._toolchain_dir_override = Path(toolchain_dir) if toolchain_dir else None
        self._cancel_grace_seconds = max(0.5, float(cancel_grace_seconds))
        self.last_planned_commands: list[list[str]] = []

    @property
    def backend_id(self) -> str:
        return "gguf"

    def supported_targets(self) -> set[TargetFormat]:
        return {TargetFormat.GGUF}

    # ------------------------------------------------------------------
    # Zero-root binary discovery
    # ------------------------------------------------------------------

    def _candidate_search_roots(self) -> list[Path]:
        roots: list[Path] = []
        if self._toolchain_dir_override is not None:
            roots.append(self._toolchain_dir_override.expanduser())

        env_dir = os.environ.get(self.ENV_LLAMA_CPP_DIR, "").strip()
        if env_dir:
            roots.append(Path(env_dir).expanduser())

        roots.append(self.DEFAULT_TOOLCHAIN_DIR)
        return roots

    def _find_executable(self, names: Iterable[str], *, is_script: bool = False) -> Path | None:
        """Discover a binary or script across override, env, ~/.dataforge, and PATH."""
        suffixes = ("", ".exe") if os.name == "nt" and not is_script else ("",)
        sub_dirs = ("", "build/bin", "build/bin/Release", "bin", "scripts")

        # 1. Search configured directories first (zero-root local toolchains)
        for root in self._candidate_search_roots():
            if not root.exists():
                continue
            for sub in sub_dirs:
                base = root / sub if sub else root
                if not base.is_dir():
                    continue
                for name in names:
                    for suffix in suffixes:
                        candidate = base / f"{name}{suffix}"
                        if not candidate.is_file():
                            continue
                        if is_script or os.access(candidate, os.X_OK):
                            return candidate.resolve()

        # 2. Fallback to PATH
        for name in names:
            found = shutil.which(name)
            if found:
                return Path(found).resolve()

        return None

    def _find_convert_hf_to_gguf(self) -> Path | None:
        """Locate convert_hf_to_gguf.py across configured toolchains, ~/.dataforge, and PATH."""
        found = self._find_executable(
            ("convert_hf_to_gguf.py", "convert-hf-to-gguf.py"),
            is_script=True,
        )
        if found is not None:
            return found
        default_script = Path.home() / ".dataforge" / "toolchains" / "llama.cpp" / "convert_hf_to_gguf.py"
        if default_script.is_file():
            return default_script.resolve()
        return None

    def check_toolchain(self) -> dict[str, Any]:
        convert_script = self._find_convert_hf_to_gguf()
        quantize_bin = self._find_executable(("llama-quantize", "quantize"))
        imatrix_bin = self._find_executable(("llama-imatrix", "imatrix"))

        binary_paths: dict[str, str | None] = {
            "python": self._python_executable,
            "convert_hf_to_gguf.py": str(convert_script) if convert_script else None,
            "llama-quantize": str(quantize_bin) if quantize_bin else None,
            "llama-imatrix": str(imatrix_bin) if imatrix_bin else None,
        }

        available = bool(convert_script and quantize_bin)
        return {
            "available": available,
            "imatrix_available": bool(imatrix_bin),
            "binary_paths": binary_paths,
            "install_hint": _ZERO_ROOT_INSTALL_HINT,
        }

    # ------------------------------------------------------------------
    # Estimation & precision selection
    # ------------------------------------------------------------------

    def estimate_bytes(
        self,
        inspection: ModelInspection,
        request: ConversionRequest,
    ) -> tuple[int, int]:
        quant = request.quantization.upper()
        if quant not in SUPPORTED_GGUF_QUANTS:
            raise ConversionError(
                f"Unsupported GGUF quantization '{request.quantization}'. "
                f"Supported: {sorted(SUPPORTED_GGUF_QUANTS)}"
            )

        num_params = inspection.num_parameters
        if num_params <= 0 and inspection.total_size_bytes > 0:
            # Infer parameter count from safetensors size assuming 2 bytes/param default
            bytes_per_src = 4.0 if "32" in inspection.dtype else 2.0
            num_params = int(inspection.total_size_bytes / bytes_per_src)

        if num_params <= 0:
            # Conservative fallback when inspection has no size metadata
            num_params = 1_000_000_000

        metadata_overhead = max(32 * 1024 * 1024, int(num_params * 0.015))
        output_bytes = int(num_params * BYTES_PER_PARAM[quant]) + metadata_overhead

        if quant in {"F16", "BF16"}:
            intermediate_bytes = 0
        else:
            intermediate_bytes = int(num_params * BYTES_PER_PARAM["BF16"]) + metadata_overhead

        lora_merge_bytes = 0
        if inspection.source_format == SourceFormat.LORA_ADAPTER and not request.merged_model_dir:
            lora_merge_bytes = int(num_params * 2.0) + metadata_overhead

        peak_bytes = output_bytes + intermediate_bytes + lora_merge_bytes
        return output_bytes, max(output_bytes, peak_bytes)

    def _resolve_outtype(
        self,
        inspection: ModelInspection,
        request: ConversionRequest,
    ) -> str:
        """Select intermediate/direct GGUF outtype, enforcing bf16 for Gemma 2/3 & Llama 3/3.1."""
        if request.outtype:
            normalized = request.outtype.lower()
            if normalized in {"f16", "bf16", "f32", "q8_0", "auto"}:
                return normalized

        quant = request.quantization.upper()
        if quant == "BF16":
            return "bf16"

        if self._requires_bf16(inspection):
            return "bf16"

        if quant == "F16":
            return "f16"

        # Default intermediate precision
        if "bfloat16" in (inspection.dtype or "").lower() or "bf16" in (inspection.dtype or "").lower():
            return "bf16"
        return "f16"

    def _requires_bf16(self, inspection: ModelInspection) -> bool:
        """Detect Gemma 2/3 and Llama 3/3.1 models to prevent FP16 overflow."""
        signals: list[str] = [
            inspection.architecture,
            inspection.model_type,
            inspection.model_name,
            inspection.source_path.name,
        ]

        config_path = inspection.source_path / "config.json"
        if config_path.is_file():
            try:
                cfg = json.loads(config_path.read_text(encoding="utf-8"))
                signals.append(str(cfg.get("model_type", "")))
                signals.append(str(cfg.get("_name_or_path", "")))
                archs = cfg.get("architectures") or []
                if isinstance(archs, list):
                    signals.extend(str(a) for a in archs)
                # Llama 3/3.1 models also have vocab_size == 128256 and rope_theta >= 500000
                if (
                    str(cfg.get("model_type", "")).lower() == "llama"
                    and int(cfg.get("vocab_size", 0) or 0) >= 128_000
                ):
                    return True
            except (OSError, ValueError, TypeError):
                logger.debug("Could not parse config.json at %s", config_path)

        combined = " ".join(s for s in signals if s)
        return any(pattern.search(combined) for pattern in BF16_REQUIRED_PATTERNS)

    # ------------------------------------------------------------------
    # DataForge Studio module adapters
    # ------------------------------------------------------------------

    def _check_imatrix_guard(
        self,
        quant: str,
        request: ConversionRequest,
        inspection: ModelInspection,
    ) -> dict[str, Any]:
        """Invoke studio.gguf_quant_guard.evaluate_imatrix_usage safely."""
        has_imatrix = bool(request.imatrix_path or request.calibration_file)
        candidate_kwargs: dict[str, Any] = {
            "quant_type": quant,
            "quantization": quant,
            "quant": quant,
            "has_imatrix": has_imatrix,
            "imatrix_path": str(request.imatrix_path) if request.imatrix_path else None,
            "calibration_file": str(request.calibration_file) if request.calibration_file else None,
            "num_parameters": inspection.num_parameters,
            "architecture": inspection.architecture,
            "model_type": inspection.model_type,
        }
        result = self._call_with_matching_kwargs(evaluate_imatrix_usage, candidate_kwargs)

        if isinstance(result, dict):
            normalized = dict(result)
        else:
            normalized = {
                "required": bool(getattr(result, "required", False)),
                "recommended": bool(getattr(result, "recommended", False)),
                "allow_without_imatrix": bool(
                    getattr(result, "allow_without_imatrix", getattr(result, "allowed", True))
                ),
                "reason": str(
                    getattr(result, "reason", getattr(result, "message", ""))
                ),
            }

        required = bool(normalized.get("required", False))
        allow_without = bool(normalized.get("allow_without_imatrix", not required))
        reason = normalized.get("reason") or f"Quantization {quant} requires an imatrix."

        if not has_imatrix and (required or not allow_without) and not request.force:
            raise ConversionError(
                f"Blocked by gguf_quant_guard for {quant}: {reason} "
                "Provide imatrix_path or calibration_file, or set force=True to override."
            )

        if not has_imatrix and normalized.get("recommended"):
            logger.warning("gguf_quant_guard warning for %s: %s", quant, reason)

        return normalized

    @classmethod
    def _extract_rule_pairs(cls, raw: Any) -> list[tuple[str, str]]:
        """Normalize tensor-type rules into ordered (pattern, 'pattern=type') pairs."""
        if raw is None:
            return []
        if hasattr(raw, "cli_args"):
            raw = getattr(raw, "cli_args")
        elif hasattr(raw, "rules"):
            raw = getattr(raw, "rules")

        pairs: list[tuple[str, str]] = []
        if isinstance(raw, dict):
            # Handle structured plan dicts from studio.quant_preservation.build_gguf_tensor_type_rules
            if "lines" in raw and isinstance(raw["lines"], (list, tuple)):
                return cls._extract_rule_pairs(raw["lines"])
            if "rules" in raw and isinstance(raw["rules"], (list, tuple)):
                extracted: list[str] = []
                for entry in raw["rules"]:
                    if isinstance(entry, dict):
                        pat = str(entry.get("pattern") or entry.get("tensor") or "").strip()
                        prec = str(entry.get("precision") or entry.get("type") or "").strip()
                        if pat and prec:
                            extracted.append(f"{pat}={prec}")
                    elif isinstance(entry, str):
                        extracted.append(entry)
                return cls._extract_rule_pairs(extracted)
            for pattern, tensor_type in raw.items():
                if not isinstance(pattern, str) or not isinstance(tensor_type, str):
                    continue
                pat = pattern.strip()
                ttype = tensor_type.strip()
                if pat and ttype:
                    pairs.append((pat, f"{pat}={ttype}"))
        elif isinstance(raw, (list, tuple)):
            idx = 0
            items = list(raw)
            while idx < len(items):
                item = items[idx]
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    pat = str(item[0]).strip()
                    ttype = str(item[1]).strip()
                    if pat and ttype:
                        pairs.append((pat, f"{pat}={ttype}"))
                    idx += 1
                elif isinstance(item, str):
                    rule_str: str | None = None
                    if item == "--tensor-type" and idx + 1 < len(items):
                        rule_str = str(items[idx + 1]).strip()
                        idx += 2
                    elif item.startswith("--tensor-type="):
                        rule_str = item.split("=", 1)[1].strip()
                        idx += 1
                    else:
                        rule_str = item.strip()
                        idx += 1
                    if rule_str:
                        pat = rule_str.split("=", 1)[0].strip() if "=" in rule_str else rule_str
                        pairs.append((pat, rule_str))
                else:
                    idx += 1
        return pairs

    def _build_tensor_type_cli_args(
        self,
        quant: str,
        inspection: ModelInspection,
        request: ConversionRequest,
    ) -> list[str]:
        """Merge studio.quant_preservation rules with recipe tensor_type_rules (recipe wins)."""
        req_opts = getattr(request, "options", None)
        req_extra = getattr(request, "extra_args", None)
        recipe_rules_raw = None
        if isinstance(req_opts, dict) and req_opts.get("tensor_type_rules"):
            recipe_rules_raw = req_opts.get("tensor_type_rules")
        elif isinstance(req_extra, dict) and req_extra.get("tensor_type_rules"):
            recipe_rules_raw = req_extra.get("tensor_type_rules")

        if not request.preserve_quality and not recipe_rules_raw:
            return []

        merged: dict[str, str] = {}
        if request.preserve_quality:
            edited = (
                tuple(req_extra.get("edited_tensors", ()))
                if isinstance(req_extra, dict)
                else ()
            )
            candidate_kwargs: dict[str, Any] = {
                "edited_tensors": edited,
                "quant_type": quant,
                "quantization": quant,
                "quant": quant,
                "architecture": inspection.architecture,
                "model_type": inspection.model_type,
                "num_parameters": inspection.num_parameters,
                "extra": inspection.extra,
            }
            raw = self._call_with_matching_kwargs(build_gguf_tensor_type_rules, candidate_kwargs)
            for pattern, rule_str in self._extract_rule_pairs(raw):
                merged[pattern] = rule_str

        # Recipe rules take precedence over default preservation rules for matching patterns
        for pattern, rule_str in self._extract_rule_pairs(recipe_rules_raw):
            merged[pattern] = rule_str

        cli_args: list[str] = []
        for rule_str in merged.values():
            cli_args.extend(["--tensor-type", rule_str])
        return cli_args

    @staticmethod
    def _call_with_matching_kwargs(func: Any, candidate_kwargs: dict[str, Any]) -> Any:
        """Call ``func`` with only the keyword arguments its signature accepts."""
        sig = inspect.signature(func)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if accepts_var_kw:
            return func(**candidate_kwargs)

        bound_kwargs: dict[str, Any] = {}
        for name, param in sig.parameters.items():
            if name in candidate_kwargs and param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                bound_kwargs[name] = candidate_kwargs[name]
        return func(**bound_kwargs)

    # ------------------------------------------------------------------
    # Subprocess execution with progress streaming & process-group cancel
    # ------------------------------------------------------------------

    @staticmethod
    def _check_cancelled(cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise ConversionCancelledError("GGUF conversion was cancelled.")

    @staticmethod
    def _parse_line_progress(line: str) -> float | None:
        """Extract a normalized 0.0..1.0 progress fraction from llama.cpp output."""
        ratio_match = _RATIO_RE.search(line)
        if ratio_match:
            cur, total = int(ratio_match.group(1)), int(ratio_match.group(2))
            if total > 0 and cur <= total:
                return cur / total

        chunk_match = _CHUNK_RE.search(line)
        if chunk_match:
            cur, total = int(chunk_match.group(1)), int(chunk_match.group(2))
            if total > 0 and cur <= total:
                return cur / total

        pct_match = _PERCENT_RE.search(line)
        if pct_match:
            pct = float(pct_match.group(1))
            if 0.0 <= pct <= 100.0:
                return pct / 100.0

        return None

    def _terminate_process_group(self, proc: subprocess.Popen[str]) -> None:
        """Terminate and then forcefully kill the subprocess's entire process group."""
        if proc.poll() is not None:
            return

        if os.name == "posix":
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                return
            except OSError:
                proc.terminate()
        else:
            try:
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            except Exception:
                proc.terminate()

        deadline = time.monotonic() + self._cancel_grace_seconds
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            time.sleep(0.05)

        if proc.poll() is None:
            if os.name == "posix":
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except OSError:
                    proc.kill()
            else:
                proc.kill()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

    def _run_subprocess(
        self,
        step: CommandPlanStep,
        *,
        cwd: Path | None,
        progress_cb: ProgressCallback | None,
        cancel_event: threading.Event | None,
    ) -> None:
        """Run a command without shell=True, streaming progress and honoring cancel_event."""
        self._check_cancelled(cancel_event)
        emit_progress(progress_cb, step.weight_start, f"Starting {step.name}")

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "cwd": str(cwd) if cwd else None,
            "shell": False,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        else:
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        try:
            proc = subprocess.Popen(step.argv, **popen_kwargs)
        except OSError as exc:
            raise ConversionError(f"Failed to launch {step.name} ({step.argv[0]}): {exc}") from exc

        line_queue: queue.Queue[str | None] = queue.Queue()
        recent_lines: list[str] = []

        def _reader() -> None:
            assert proc.stdout is not None
            try:
                for raw_line in proc.stdout:
                    line_queue.put(raw_line.rstrip("\r\n"))
            finally:
                line_queue.put(None)

        reader_thread = threading.Thread(target=_reader, daemon=True)
        reader_thread.start()

        stream_done = False
        last_pct = step.weight_start
        span = max(0.0, step.weight_end - step.weight_start)

        try:
            while not stream_done or proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    self._terminate_process_group(proc)
                    raise ConversionCancelledError(f"Cancelled during {step.name}")

                try:
                    line = line_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                if line is None:
                    stream_done = True
                    continue

                if line:
                    recent_lines.append(line)
                    if len(recent_lines) > 40:
                        recent_lines.pop(0)
                    logger.debug("[%s] %s", step.name, line)

                    frac = self._parse_line_progress(line)
                    if frac is not None:
                        pct = step.weight_start + frac * span
                        if pct >= last_pct:
                            last_pct = pct
                            emit_progress(progress_cb, pct, f"{step.name}: {line[:120]}")

            return_code = proc.wait()
        except BaseException:
            self._terminate_process_group(proc)
            raise
        finally:
            reader_thread.join(timeout=1.0)

        if return_code != 0:
            tail = "\n".join(recent_lines[-15:])
            raise ConversionError(
                f"Step '{step.name}' failed with exit code {return_code}.\n"
                f"Command: {step.argv}\n"
                f"Last output:\n{tail}"
            )

        emit_progress(progress_cb, step.weight_end, f"Completed {step.name}")

    # ------------------------------------------------------------------
    # LoRA merge step (for SourceFormat.LORA_ADAPTER)
    # ------------------------------------------------------------------

    def _build_lora_merge_command(
        self,
        adapter_path: Path,
        base_model_path: Path,
        merged_out_dir: Path,
        outtype: str,
    ) -> list[str]:
        dtype_expr = "torch.bfloat16" if outtype == "bf16" else "torch.float16"
        merge_script = (
            "import sys, torch\n"
            "from peft import PeftModel\n"
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
            "base_dir, adapter_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]\n"
            f"model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype={dtype_expr}, low_cpu_mem_usage=True)\n"
            "model = PeftModel.from_pretrained(model, adapter_dir)\n"
            "model = model.merge_and_unload()\n"
            "model.save_pretrained(out_dir, safe_serialization=True)\n"
            "tok = AutoTokenizer.from_pretrained(adapter_dir)\n"
            "tok.save_pretrained(out_dir)\n"
            "print('100% LoRA merge complete', flush=True)\n"
        )
        return [
            self._python_executable,
            "-c",
            merge_script,
            str(base_model_path),
            str(adapter_path),
            str(merged_out_dir),
        ]

    # ------------------------------------------------------------------
    # Main conversion entrypoint
    # ------------------------------------------------------------------

    def convert(
        self,
        request: ConversionRequest,
        inspection: ModelInspection,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        self._check_cancelled(cancel_event)

        if request.target_format != TargetFormat.GGUF:
            raise ConversionError(
                f"GgufConverterBackend only supports GGUF, got {request.target_format}"
            )

        if inspection.source_format not in {
            SourceFormat.HF_SAFETENSORS,
            SourceFormat.LORA_ADAPTER,
        }:
            raise ConversionError(
                f"Unsupported source format for GGUF conversion: {inspection.source_format}"
            )

        quant = request.quantization.upper()
        if quant not in SUPPORTED_GGUF_QUANTS:
            raise ConversionError(
                f"Unsupported GGUF quantization '{request.quantization}'. "
                f"Supported: {sorted(SUPPORTED_GGUF_QUANTS)}"
            )

        # Validate imatrix policy via DataForge Studio guard
        self._check_imatrix_guard(quant, request, inspection)

        # Discover binaries (dry_run does not require binaries on disk)
        toolchain = self.check_toolchain()
        binaries = toolchain["binary_paths"]
        needs_quantize = quant not in {"F16", "BF16"}
        needs_imatrix_gen = bool(
            needs_quantize and request.calibration_file and not request.imatrix_path
        )

        if not request.dry_run:
            if not binaries["convert_hf_to_gguf.py"]:
                raise ToolchainMissingError(
                    f"Missing convert_hf_to_gguf.py.\n{toolchain['install_hint']}"
                )
            if needs_quantize and not binaries["llama-quantize"]:
                raise ToolchainMissingError(
                    f"Missing llama-quantize.\n{toolchain['install_hint']}"
                )
            if needs_imatrix_gen and not binaries["llama-imatrix"]:
                raise ToolchainMissingError(
                    f"Missing llama-imatrix required for calibration_file.\n{toolchain['install_hint']}"
                )

        convert_script = binaries["convert_hf_to_gguf.py"] or "convert_hf_to_gguf.py"
        quantize_bin = binaries["llama-quantize"] or "llama-quantize"
        imatrix_bin = binaries["llama-imatrix"] or "llama-imatrix"

        output_path = Path(request.output_path).resolve()
        if output_path.suffix.lower() != ".gguf":
            output_path = output_path.with_suffix(".gguf")

        if output_path.exists() and not request.overwrite and not request.dry_run:
            raise FileExistsError(f"Output file already exists: {output_path}")

        outtype = self._resolve_outtype(inspection, request)
        tensor_type_args = (
            self._build_tensor_type_cli_args(quant, inspection, request)
            if needs_quantize
            else []
        )

        # Resolve source directory (handle LoRA merge if required)
        needs_lora_merge = False
        hf_source_dir = Path(request.source_path).resolve()
        if inspection.source_format == SourceFormat.LORA_ADAPTER:
            if request.merged_model_dir is not None:
                hf_source_dir = Path(request.merged_model_dir).resolve()
            elif request.base_model_path is not None:
                needs_lora_merge = True
            else:
                raise ConversionError(
                    "LORA_ADAPTER conversion requires either merged_model_dir or base_model_path."
                )

        self.last_planned_commands = []

        if request.dry_run:
            # Build and record the exact command plan without touching filesystem outputs
            virtual_work = output_path.parent / ".dry_run_work"
            steps = self._build_pipeline_steps(
                work_dir=virtual_work,
                hf_source_dir=hf_source_dir,
                needs_lora_merge=needs_lora_merge,
                request=request,
                quant=quant,
                outtype=outtype,
                needs_quantize=needs_quantize,
                needs_imatrix_gen=needs_imatrix_gen,
                convert_script=convert_script,
                imatrix_bin=imatrix_bin,
                quantize_bin=quantize_bin,
                tensor_type_args=tensor_type_args,
            )
            self.last_planned_commands = [step.argv for step in steps]
            for step in steps:
                self._check_cancelled(cancel_event)
                emit_progress(
                    progress_cb,
                    step.weight_end,
                    f"[dry-run] {step.name}: {' '.join(step.argv)}",
                )
            emit_progress(progress_cb, 100.0, f"[dry-run] Planned output: {output_path}")
            return output_path

        # Live execution inside atomic temporary directory on the same filesystem
        with atomic_output_dir(output_path.parent, prefix=".df_gguf_") as work_dir:
            steps = self._build_pipeline_steps(
                work_dir=work_dir,
                hf_source_dir=hf_source_dir,
                needs_lora_merge=needs_lora_merge,
                request=request,
                quant=quant,
                outtype=outtype,
                needs_quantize=needs_quantize,
                needs_imatrix_gen=needs_imatrix_gen,
                convert_script=convert_script,
                imatrix_bin=imatrix_bin,
                quantize_bin=quantize_bin,
                tensor_type_args=tensor_type_args,
            )
            self.last_planned_commands = [step.argv for step in steps]

            for step in steps:
                self._run_subprocess(
                    step,
                    cwd=work_dir,
                    progress_cb=progress_cb,
                    cancel_event=cancel_event,
                )

            self._check_cancelled(cancel_event)
            staged_final = (
                work_dir / f"model-{quant.lower()}.gguf"
                if needs_quantize
                else work_dir / f"model-{outtype}.gguf"
            )
            if not staged_final.is_file():
                raise ConversionError(
                    f"Expected GGUF output artifact was not produced: {staged_final}"
                )

            emit_progress(progress_cb, 98.0, "Finalizing output atomically")
            final_path = safe_atomic_move(
                staged_final,
                output_path,
                overwrite=request.overwrite,
            )
            emit_progress(progress_cb, 100.0, f"GGUF conversion complete: {final_path.name}")
            return final_path

    def _build_pipeline_steps(
        self,
        *,
        work_dir: Path,
        hf_source_dir: Path,
        needs_lora_merge: bool,
        request: ConversionRequest,
        quant: str,
        outtype: str,
        needs_quantize: bool,
        needs_imatrix_gen: bool,
        convert_script: str,
        imatrix_bin: str,
        quantize_bin: str,
        tensor_type_args: list[str],
    ) -> list[CommandPlanStep]:
        """Construct ordered pipeline stages with proportional progress weights."""
        steps: list[CommandPlanStep] = []

        # Allocate progress weights dynamically based on active stages
        stage_weights: list[tuple[str, float]] = []
        if needs_lora_merge:
            stage_weights.append(("lora_merge", 20.0))
        stage_weights.append(("convert_hf_to_gguf", 45.0 if needs_quantize else 95.0))
        if needs_imatrix_gen:
            stage_weights.append(("llama_imatrix", 20.0))
        if needs_quantize:
            stage_weights.append(("llama_quantize", 30.0))

        total_weight = sum(w for _, w in stage_weights)
        usable_span = 96.0  # Reserve final 4% for atomic finalization
        cursor = 0.0
        ranges: dict[str, tuple[float, float]] = {}
        for name, weight in stage_weights:
            end = cursor + (weight / total_weight) * usable_span
            ranges[name] = (cursor, end)
            cursor = end

        effective_hf_dir = hf_source_dir
        if needs_lora_merge:
            assert request.base_model_path is not None
            merged_dir = work_dir / "merged_hf"
            start, end = ranges["lora_merge"]
            steps.append(
                CommandPlanStep(
                    name="lora_merge",
                    argv=self._build_lora_merge_command(
                        adapter_path=Path(request.source_path).resolve(),
                        base_model_path=Path(request.base_model_path).resolve(),
                        merged_out_dir=merged_dir,
                        outtype=outtype,
                    ),
                    weight_start=start,
                    weight_end=end,
                )
            )
            effective_hf_dir = merged_dir

        base_gguf = work_dir / f"model-{outtype}.gguf"
        start, end = ranges["convert_hf_to_gguf"]
        convert_argv = [
            self._python_executable,
            convert_script,
            str(effective_hf_dir),
            "--outfile",
            str(base_gguf),
            "--outtype",
            outtype,
        ]
        steps.append(
            CommandPlanStep(
                name="convert_hf_to_gguf",
                argv=convert_argv,
                weight_start=start,
                weight_end=end,
            )
        )

        imatrix_file: Path | None = (
            Path(request.imatrix_path).resolve() if request.imatrix_path else None
        )
        if needs_imatrix_gen:
            assert request.calibration_file is not None
            imatrix_file = work_dir / "imatrix.dat"
            start, end = ranges["llama_imatrix"]
            imatrix_argv = [
                imatrix_bin,
                "-m",
                str(base_gguf),
                "-f",
                str(Path(request.calibration_file).resolve()),
                "-o",
                str(imatrix_file),
                "--chunks",
                str(request.imatrix_chunks),
                "-c",
                str(request.imatrix_ctx_size),
            ]
            if request.threads:
                imatrix_argv.extend(["-t", str(request.threads)])
            steps.append(
                CommandPlanStep(
                    name="llama_imatrix",
                    argv=imatrix_argv,
                    weight_start=start,
                    weight_end=end,
                )
            )

        if needs_quantize:
            quant_gguf = work_dir / f"model-{quant.lower()}.gguf"
            start, end = ranges["llama_quantize"]
            quant_argv = [quantize_bin]
            if imatrix_file is not None:
                quant_argv.extend(["--imatrix", str(imatrix_file)])
            if tensor_type_args:
                quant_argv.extend(tensor_type_args)
            quant_argv.extend([str(base_gguf), str(quant_gguf), quant])
            if request.threads:
                quant_argv.append(str(request.threads))
            steps.append(
                CommandPlanStep(
                    name="llama_quantize",
                    argv=quant_argv,
                    weight_start=start,
                    weight_end=end,
                )
            )

        return steps