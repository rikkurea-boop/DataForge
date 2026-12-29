"""Offline adapter surgery commands."""

import argparse
import json
import struct
import sys
from pathlib import Path

from dataforge_workbench.security.paths import reject_link_ancestors
from dataforge_workbench.studio import (
    StudioError,
    lora_surgery,
    merge_stack,
    quant_preservation,
    spectral_surgery,
)

_ISO_C_NOTE = (
    "For conflicting tasks, prefer TSV-M with a Calib Pareto Sweep. "
    "For a single task, accept Iso-C only if calibration (calib) ΔPPL stays within "
    "your tolerance. Flattening dominant singular values can hurt task quality."
)


def _quant_plan(
    receipt: Path, rules: Path | None, base_bits: int = 4, edited_bits: int = 6
):
    if not receipt.is_file():
        raise ValueError(f"Missing receipt file: {receipt}")
    names = quant_preservation.load_surgery_receipt_edited_tensors(receipt)
    mlx = quant_preservation.build_mlx_quant_preservation_plan(
        names, base_bits=base_bits, edited_bits=edited_bits
    )
    if rules is None:
        gguf = quant_preservation.build_gguf_tensor_type_rules(names)
    else:
        if rules.resolve() == receipt.resolve():
            raise ValueError("Rules must be distinct from the receipt")
        gguf = quant_preservation.write_gguf_tensor_type_file(rules, names)
    return {"gguf": gguf, "mlx": mlx}


def _write_adapter(path: Path, axis: tuple[float, float]) -> None:
    """Encode two rank-one factors with the same unit vector in F32."""
    stem = "model.layers.0.self_attn.q_proj"
    header = {
        f"{stem}.lora_A.weight": {
            "dtype": "F32",
            "shape": [1, 2],
            "data_offsets": [0, 8],
        },
        f"{stem}.lora_B.weight": {
            "dtype": "F32",
            "shape": [2, 1],
            "data_offsets": [8, 16],
        },
    }
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with path.open("xb") as stream:
        stream.write(
            struct.pack("<Q", len(blob)) + blob + struct.pack("<4f", *axis, *axis)
        )


def _demo(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    adapters = [directory / name for name in ("A.safetensors", "B.safetensors")]
    output = directory / "merged.safetensors"
    receipt = directory / "receipt.json"
    rules = directory / "rules.txt"
    for path in (*adapters, output, receipt, rules):
        if path.exists() or path.is_symlink():
            raise ValueError(f"Demo destination already exists: {path}")
    _write_adapter(adapters[0], (1.0, 0.0))
    _write_adapter(adapters[1], (0.0, 1.0))
    merge = lora_surgery.merge_lora_safetensors_adapters(
        adapters, output, method="iso_c", receipt_path=receipt
    )
    plan = _quant_plan(receipt, rules)
    sweep = spectral_surgery.evaluate_pareto_sweep(
        [
            {"target_score": 0.8, "ppl_delta": 0.01, "kl_divergence": 0.02},
            {"target_score": 0.9, "ppl_delta": 0.05, "kl_divergence": 0.04},
        ],
        max_kl_divergence=0.1,
    )
    return {"synthetic": True, "merge": merge, "quant_plan": plan, "pareto": sweep}


def _load_json_file(path: Path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular JSON file: {path}")
    reject_link_ancestors(path)
    def _reject_non_finite(token: str):
        raise ValueError(f"Non-finite JSON constant rejected: {token}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)


def _run(args: argparse.Namespace):
    if args.surgery_command == "lora-merge":
        return lora_surgery.merge_lora_safetensors_adapters(
            args.adapters,
            args.output,
            method=args.method,
            alpha=args.alpha,
            receipt_path=args.receipt,
            advisor_note=_ISO_C_NOTE if args.method == "iso_c" else None,
        )
    if args.surgery_command == "quant-plan":
        return _quant_plan(
            args.receipt, args.write_gguf_rules, args.base_bits, args.edited_bits
        )
    if args.surgery_command == "pareto-eval":
        candidates = json.loads(args.candidates.read_text(encoding="utf-8"))
        if not isinstance(candidates, list) or not all(
            isinstance(c, dict) for c in candidates
        ):
            raise ValueError("Expected a JSON array of candidate objects")
        return spectral_surgery.evaluate_pareto_sweep(
            candidates, max_ppl_delta=args.max_ppl_delta, max_kl_divergence=args.max_kl
        )
    if args.surgery_command == "merge-stack-preview":
        raw_plan = _load_json_file(args.plan)
        if isinstance(raw_plan, dict):
            raw_steps = raw_plan.get("steps")
        else:
            raw_steps = raw_plan
        if not isinstance(raw_steps, list) or not all(isinstance(item, dict) for item in raw_steps):
            raise ValueError("Plan JSON must be a list of step objects or an object with a 'steps' list")
        tensors = _load_json_file(args.tensors)
        if not isinstance(tensors, dict):
            raise ValueError("Tensors JSON must be an object mapping tensor names to 2D matrices")
        steps = [merge_stack.MergeStackStep.from_dict(item) for item in raw_steps]
        return merge_stack.preview_merge_stack(steps, tensors, family=args.family).to_dict()
    if args.surgery_command == "merge-stack-gate":
        return merge_stack.evaluate_export_gate(
            args.stack_id,
            args.current_digest,
            impact_verdict=args.verdict,
            evaluated_digest=args.evaluated_digest,
        ).to_dict()
    return _demo(args.output_dir)


def surgery_command(args: argparse.Namespace) -> int:
    compact = args.json or args.surgery_command == "quickstart-demo"
    try:
        if args.surgery_command == "lora-merge" and args.method == "iso_c":
            print(json.dumps({"advisor_note": _ISO_C_NOTE}), file=sys.stderr)
        result = _run(args)
        print(
            json.dumps(
                result,
                indent=None if compact else 2,
                separators=(",", ":") if compact else None,
                allow_nan=False,
            )
        )
    except (OSError, ValueError, TypeError, KeyError, OverflowError, struct.error, StudioError) as exc:
        print(json.dumps({"error": str(exc)}) if args.json else str(exc))
        return 2
    return 0
