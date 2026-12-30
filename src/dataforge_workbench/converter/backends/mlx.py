"""Apple Silicon MLX conversion & LoRA fusion backend (Gemini Web c_224eb55e7bd2ce65)."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import logging
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from dataforge_workbench.converter.models import (
    ConversionRequest,
    ConversionResult,
    ModelFormat,
    TargetFormat,
    ToolchainStatus,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]

SUPPORTED_PRECISIONS: frozenset[str] = frozenset({"4-bit", "6-bit", "8-bit", "fp16", "bf16"})
QUANTIZED_BITS_MAP: dict[str, int] = {"4-bit": 4, "6-bit": 6, "8-bit": 8}
FLOAT_DTYPE_MAP: dict[str, str] = {"fp16": "float16", "bf16": "bfloat16"}
VALID_DTYPES: frozenset[str] = frozenset({"float16", "bfloat16", "float32"})
VALID_Q_GROUP_SIZES: frozenset[int] = frozenset({32, 64, 128})

_PERCENT_RE = re.compile(r"(?P<pct>\d{1,3})(?:\.\d+)?%")
_STAGE_HINTS: tuple[tuple[str, float], ...] = (
    ("fetching", 0.15),
    ("loading", 0.25),
    ("quantizing", 0.55),
    ("fusing", 0.50),
    ("saving", 0.85),
    ("writing", 0.90),
)

_MLX_MIXED_CONVERT_SCRIPT = (
    "import json, os, sys, mlx_lm\n"
    "raw = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('DATAFORGE_MLX_MIXED_SPEC', '{}')\n"
    "spec = json.loads(raw)\n"
    "gs = int(spec.get('q_group_size', 64))\n"
    "layer_bits = {str(k): int(v) for k, v in (spec.get('mlx_layer_bits') or {}).items()}\n"
    "edge_indices = [int(i) for i in (spec.get('mlx_edge_layer_indices') or [])]\n"
    "edge_bits = spec.get('mlx_edge_bits')\n"
    "edge_bits_int = int(edge_bits) if edge_bits is not None else 6\n"
    "def quant_predicate(path, module, *args):\n"
    "    p = str(path)\n"
    "    for key, bits in layer_bits.items():\n"
    "        if p == key or p.endswith('.' + key) or ('.' + key + '.') in ('.' + p + '.'):\n"
    "            return False if bits >= 16 else {'bits': bits, 'group_size': gs}\n"
    "    for idx in edge_indices:\n"
    "        token = f'layers.{idx}.'\n"
    "        if token in p or p.endswith(f'layers.{idx}'):\n"
    "            return False if edge_bits_int >= 16 else {'bits': edge_bits_int, 'group_size': gs}\n"
    "    return True\n"
    "kwargs = {\n"
    "    'hf_path': spec['hf_path'],\n"
    "    'mlx_path': spec['mlx_path'],\n"
    "    'quantize': True,\n"
    "    'q_group_size': gs,\n"
    "    'q_bits': int(spec['q_bits']),\n"
    "    'quant_predicate': quant_predicate,\n"
    "}\n"
    "if spec.get('dtype'):\n"
    "    kwargs['dtype'] = spec['dtype']\n"
    "if spec.get('trust_remote_code'):\n"
    "    kwargs['trust_remote_code'] = True\n"
    "mlx_lm.convert(**kwargs)\n"
)


class MlxConverterBackend:
    """Apple Silicon MLX conversion & LoRA fusion backend for DataForge."""

    name: str = "mlx"
    backend_id: str = "mlx"
    supported_input_formats: frozenset[ModelFormat] = frozenset(
        {ModelFormat.HF_SAFETENSORS, ModelFormat.SAFETENSORS, ModelFormat.LORA_ADAPTER}
    )
    supported_output_formats: frozenset[TargetFormat] = frozenset({TargetFormat.MLX})

    def supported_targets(self) -> set[TargetFormat]:
        return {TargetFormat.MLX}

    def check_toolchain(self) -> ToolchainStatus:
        """Verify Apple Silicon (Darwin arm64) and local `mlx_lm` availability."""
        sys_name = platform.system()
        arch = platform.machine()
        is_apple_silicon = sys_name == "Darwin" and arch == "arm64"
        install_hint = f"{sys.executable} -m pip install mlx-lm  # Cài trong venv cục bộ, không cần root"

        if not is_apple_silicon:
            return ToolchainStatus(
                backend=self.name,
                available=False,
                version=None,
                message=f"MLX yêu cầu Apple Silicon (Darwin/arm64), phát hiện {sys_name}/{arch}.",
                install_hint=install_hint,
            )

        if importlib.util.find_spec("mlx_lm") is None:
            return ToolchainStatus(
                backend=self.name,
                available=False,
                version=None,
                message="Chưa cài đặt gói `mlx-lm` trong môi trường Python hiện tại.",
                install_hint=install_hint,
            )

        try:
            version = importlib.metadata.version("mlx-lm")
        except importlib.metadata.PackageNotFoundError:
            version = "unknown"

        return ToolchainStatus(
            backend=self.name,
            available=True,
            version=version,
            message=f"Sẵn sàng trên Apple Silicon ({sys_name}/{arch}), mlx-lm=={version}.",
            install_hint=install_hint,
        )

    def convert(
        self,
        request: ConversionRequest,
        *,
        source_format: ModelFormat = ModelFormat.HF_SAFETENSORS,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        dry_run: bool = False,
    ) -> ConversionResult:
        """Convert HF Safetensors or fuse a LoRA adapter into an MLX model directory."""
        start_time = time.monotonic()
        warnings: list[str] = []
        effective_dry_run = dry_run or bool(request.dry_run)

        try:
            self._validate_request(request, source_format, warnings)
        except ValueError as exc:
            return ConversionResult(
                success=False,
                backend=self.name,
                target_format=TargetFormat.MLX,
                output_path=None,
                error=str(exc),
                warnings=warnings,
                dry_run=effective_dry_run,
                duration_seconds=round(time.monotonic() - start_time, 3),
            )

        if not effective_dry_run:
            status = self.check_toolchain()
            if not status.available:
                return ConversionResult(
                    success=False,
                    backend=self.name,
                    target_format=TargetFormat.MLX,
                    output_path=None,
                    error=f"{status.message} Gợi ý: {status.install_hint}",
                    warnings=warnings,
                    dry_run=False,
                    duration_seconds=round(time.monotonic() - start_time, 3),
                )

        raw_out = request.output_path or (Path(request.source_path).parent / f"{Path(request.source_path).name}-mlx")
        output_path = Path(raw_out).expanduser().resolve()

        if effective_dry_run:
            plan = self._build_command_plan(
                request=request,
                source_format=source_format,
                final_staging_path=output_path,
                fuse_staging_path=output_path.parent / f".{output_path.name}.fused_tmp",
            )
            return ConversionResult(
                success=True,
                backend=self.name,
                target_format=TargetFormat.MLX,
                status="dry_run",
                output_path=output_path,
                command_plan=plan,
                warnings=warnings,
                dry_run=True,
                duration_seconds=round(time.monotonic() - start_time, 3),
            )

        if output_path.exists() and not request.overwrite:
            return ConversionResult(
                success=False,
                backend=self.name,
                target_format=TargetFormat.MLX,
                output_path=None,
                error=f"Thư mục đích đã tồn tại: {output_path}. Bật `overwrite=True` để ghi đè.",
                warnings=warnings,
                dry_run=False,
                duration_seconds=round(time.monotonic() - start_time, 3),
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_root = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.mlx_tmp.", dir=str(output_path.parent)))
        fuse_staging_path = temp_root / "fused_model"
        final_staging_path = temp_root / "mlx_output"

        command_plan = self._build_command_plan(
            request=request,
            source_format=source_format,
            final_staging_path=final_staging_path,
            fuse_staging_path=fuse_staging_path,
        )

        logs: list[str] = []
        try:
            self._emit_progress(progress_cb, 0.02, "Bắt đầu chuyển đổi MLX...")
            total_steps = len(command_plan)

            for step_idx, cmd in enumerate(command_plan):
                if cancel_event is not None and cancel_event.is_set():
                    return ConversionResult(
                        success=False,
                        backend=self.name,
                        target_format=TargetFormat.MLX,
                        command_plan=command_plan,
                        warnings=warnings,
                        error="Quá trình chuyển đổi đã bị hủy bởi người dùng.",
                        cancelled=True,
                        duration_seconds=round(time.monotonic() - start_time, 3),
                    )

                step_label = "Fuse LoRA adapter" if "mlx_lm.fuse" in cmd else "Chuyển đổi sang MLX"
                rc, step_logs, cancelled = self._run_subprocess(
                    cmd=cmd,
                    progress_cb=progress_cb,
                    cancel_event=cancel_event,
                    step_base=step_idx / total_steps,
                    step_span=0.90 / total_steps,
                    step_label=step_label,
                )
                logs.extend(step_logs)

                if cancelled:
                    return ConversionResult(
                        success=False,
                        backend=self.name,
                        target_format=TargetFormat.MLX,
                        command_plan=command_plan,
                        warnings=warnings,
                        error="Quá trình chuyển đổi đã bị hủy bởi người dùng.",
                        cancelled=True,
                        duration_seconds=round(time.monotonic() - start_time, 3),
                    )
                if rc != 0:
                    tail = "\n".join(step_logs[-20:])
                    return ConversionResult(
                        success=False,
                        backend=self.name,
                        target_format=TargetFormat.MLX,
                        command_plan=command_plan,
                        warnings=warnings,
                        error=f"Lệnh `{' '.join(cmd)}` thất bại với mã thoát {rc}.\n{tail}",
                        duration_seconds=round(time.monotonic() - start_time, 3),
                    )

            if not final_staging_path.exists():
                return ConversionResult(
                    success=False,
                    backend=self.name,
                    target_format=TargetFormat.MLX,
                    command_plan=command_plan,
                    warnings=warnings,
                    error=f"Không tìm thấy thư mục output sau khi chạy: {final_staging_path}",
                    duration_seconds=round(time.monotonic() - start_time, 3),
                )

            self._emit_progress(progress_cb, 0.95, "Di chuyển output nguyên tử (atomic)...")
            self._atomic_replace_dir(src_dir=final_staging_path, dst_dir=output_path, overwrite=request.overwrite)
            self._emit_progress(progress_cb, 1.0, "Hoàn tất chuyển đổi MLX.")

            return ConversionResult(
                success=True,
                backend=self.name,
                target_format=TargetFormat.MLX,
                output_path=output_path,
                command_plan=command_plan,
                warnings=warnings,
                duration_seconds=round(time.monotonic() - start_time, 3),
            )
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)

    def _validate_request(self, request: ConversionRequest, source_format: ModelFormat, warnings: list[str]) -> None:
        if source_format not in self.supported_input_formats:
            raise ValueError(f"MLX không hỗ trợ nguồn định dạng {source_format}.")
        precision = self._get_precision(request)
        if precision not in SUPPORTED_PRECISIONS:
            raise ValueError(f"Precision `{precision}` không hợp lệ. Hỗ trợ: {sorted(SUPPORTED_PRECISIONS)}.")
        q_group_size = self._get_q_group_size(request)
        if q_group_size not in VALID_Q_GROUP_SIZES:
            raise ValueError(f"q_group_size={q_group_size} không hợp lệ. Chỉ hỗ trợ: {sorted(VALID_Q_GROUP_SIZES)}.")
        dtype = self._get_dtype(request)
        if dtype is not None and dtype not in VALID_DTYPES:
            raise ValueError(f"dtype `{dtype}` không hợp lệ. Chỉ hỗ trợ: {sorted(VALID_DTYPES)}.")
        if source_format == ModelFormat.LORA_ADAPTER:
            base_model_path = self._get_base_model_path(request)
            if not base_model_path:
                raise ValueError("Khi input là LORA_ADAPTER, bắt buộc phải cung cấp `base_model_path`.")
            if self._is_quantized_model(Path(base_model_path)):
                warning_msg = (
                    "CẢNH BÁO: `base_model_path` đã được quantize trước đó. "
                    "Fuse LoRA lên base đã quantize sẽ gây dequantize-fuse-requantize làm suy giảm chất lượng."
                )
                warnings.append(warning_msg)
                logger.warning(warning_msg)

    def _build_command_plan(
        self,
        request: ConversionRequest,
        source_format: ModelFormat,
        final_staging_path: Path,
        fuse_staging_path: Path,
    ) -> list[list[str]]:
        precision = self._get_precision(request)
        q_group_size = self._get_q_group_size(request)
        dtype = self._get_dtype(request)
        extra_options = request.options

        if source_format == ModelFormat.LORA_ADAPTER:
            base_model = str(self._get_base_model_path(request))
            is_quantized_target = precision in QUANTIZED_BITS_MAP
            fuse_target = fuse_staging_path if is_quantized_target else final_staging_path
            fuse_cmd: list[str] = [
                sys.executable,
                "-m",
                "mlx_lm.fuse",
                "--model",
                base_model,
                "--adapter-path",
                str(request.source_path),
                "--save-path",
                str(fuse_target),
            ]
            if self._is_quantized_model(Path(base_model)) and bool(extra_options.get("allow_dequantize_fuse", False)):
                fuse_cmd.append("--de-quantize")
            if not is_quantized_target:
                return [fuse_cmd]
            return [
                fuse_cmd,
                self._build_convert_command(
                    hf_path=str(fuse_target),
                    mlx_path=final_staging_path,
                    precision=precision,
                    q_group_size=q_group_size,
                    dtype=dtype,
                    extra_options=extra_options,
                ),
            ]

        return [
            self._build_convert_command(
                hf_path=str(request.source_path),
                mlx_path=final_staging_path,
                precision=precision,
                q_group_size=q_group_size,
                dtype=dtype,
                extra_options=extra_options,
            )
        ]

    def _build_convert_command(
        self,
        *,
        hf_path: str,
        mlx_path: Path,
        precision: str,
        q_group_size: int,
        dtype: str | None,
        extra_options: Mapping[str, Any],
    ) -> list[str]:
        mlx_layer_bits = extra_options.get("mlx_layer_bits")
        mlx_edge_indices = extra_options.get("mlx_edge_layer_indices")
        has_mixed_rules = bool(mlx_layer_bits) or bool(mlx_edge_indices)

        if precision in QUANTIZED_BITS_MAP and has_mixed_rules:
            spec: dict[str, Any] = {
                "hf_path": hf_path,
                "mlx_path": str(mlx_path),
                "q_bits": QUANTIZED_BITS_MAP[precision],
                "q_group_size": q_group_size,
                "dtype": dtype,
                "trust_remote_code": bool(extra_options.get("trust_remote_code", False)),
                "mlx_layer_bits": dict(mlx_layer_bits) if isinstance(mlx_layer_bits, Mapping) else {},
                "mlx_edge_layer_indices": list(mlx_edge_indices) if isinstance(mlx_edge_indices, (list, tuple)) else [],
                "mlx_edge_bits": extra_options.get("mlx_edge_bits"),
            }
            return [
                sys.executable,
                "-c",
                _MLX_MIXED_CONVERT_SCRIPT,
                json.dumps(spec, sort_keys=True),
            ]

        cmd: list[str] = [sys.executable, "-m", "mlx_lm.convert", "--hf-path", hf_path, "--mlx-path", str(mlx_path)]
        if precision in QUANTIZED_BITS_MAP:
            cmd.extend(["-q", "--q-bits", str(QUANTIZED_BITS_MAP[precision]), "--q-group-size", str(q_group_size)])
            if dtype is not None:
                cmd.extend(["--dtype", dtype])
        else:
            cmd.extend(["--dtype", dtype or FLOAT_DTYPE_MAP[precision]])
        if bool(extra_options.get("trust_remote_code", False)):
            cmd.append("--trust-remote-code")
        return cmd

    def _run_subprocess(
        self,
        *,
        cmd: list[str],
        progress_cb: ProgressCallback | None,
        cancel_event: threading.Event | None,
        step_base: float,
        step_span: float,
        step_label: str,
    ) -> tuple[int, list[str], bool]:
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        line_queue: queue.Queue[str | None] = queue.Queue()
        logs: list[str] = []

        def _reader() -> None:
            assert proc.stdout is not None
            try:
                for raw_line in proc.stdout:
                    line_queue.put(raw_line.rstrip("\r\n"))
            finally:
                line_queue.put(None)

        reader_thread = threading.Thread(target=_reader, daemon=True)
        reader_thread.start()

        local_progress = 0.05
        self._emit_progress(progress_cb, step_base + step_span * local_progress, step_label)
        while True:
            if cancel_event is not None and cancel_event.is_set():
                self._terminate_process(proc)
                reader_thread.join(timeout=2.0)
                return -1, logs, True
            try:
                item = line_queue.get(timeout=0.1)
            except queue.Empty:
                if proc.poll() is not None and not reader_thread.is_alive():
                    break
                continue
            if item is None:
                break
            if not item:
                continue
            logs.append(item)
            parsed = self._parse_progress(item)
            if parsed is not None and parsed > local_progress:
                local_progress = min(parsed, 0.99)
                self._emit_progress(progress_cb, step_base + step_span * local_progress, f"{step_label}: {item[:120]}")

        rc = proc.wait()
        reader_thread.join(timeout=2.0)
        if rc == 0:
            self._emit_progress(progress_cb, step_base + step_span, f"Hoàn thành bước: {step_label}")
        return rc, logs, False

    @staticmethod
    def _terminate_process(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)

    @staticmethod
    def _parse_progress(line: str) -> float | None:
        match = _PERCENT_RE.search(line)
        if match:
            pct = int(match.group("pct"))
            if 0 <= pct <= 100:
                return pct / 100.0
        lower = line.lower()
        for keyword, fraction in _STAGE_HINTS:
            if keyword in lower:
                return fraction
        return None

    @staticmethod
    def _emit_progress(progress_cb: ProgressCallback | None, fraction: float, message: str) -> None:
        if progress_cb is None:
            return
        progress_cb(max(0.0, min(1.0, fraction)), message)

    @staticmethod
    def _atomic_replace_dir(*, src_dir: Path, dst_dir: Path, overwrite: bool) -> None:
        if not dst_dir.exists():
            os.replace(src_dir, dst_dir)
            return
        if not overwrite:
            raise FileExistsError(f"Destination already exists: {dst_dir}")
        backup_dir = Path(tempfile.mkdtemp(prefix=f".{dst_dir.name}.backup.", dir=str(dst_dir.parent)))
        backup_dir.rmdir()
        os.replace(dst_dir, backup_dir)
        try:
            os.replace(src_dir, dst_dir)
        except Exception:
            os.replace(backup_dir, dst_dir)
            raise
        else:
            shutil.rmtree(backup_dir, ignore_errors=True)

    @staticmethod
    def _is_quantized_model(model_path: Path) -> bool:
        config_file = model_path / "config.json"
        if not config_file.is_file():
            return False
        try:
            data = json.loads(config_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return isinstance(data, dict) and bool(data.get("quantization") or data.get("quantization_config"))

    @staticmethod
    def _get_precision(request: ConversionRequest) -> str:
        raw = request.quantization or request.options.get("precision") or "4-bit"
        return str(raw).strip().lower()

    @staticmethod
    def _get_q_group_size(request: ConversionRequest) -> int:
        return int(request.options.get("q_group_size", 64))

    @staticmethod
    def _get_dtype(request: ConversionRequest) -> str | None:
        raw = request.options.get("dtype")
        return str(raw).strip().lower() if raw is not None else None

    @staticmethod
    def _get_base_model_path(request: ConversionRequest) -> Path | str | None:
        return request.base_model_path or request.options.get("base_model_path")
