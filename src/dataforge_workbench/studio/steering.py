"""Anthropic-style Activation / Persona / Neuron Steering & Weight Baking Lab."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dataforge_workbench.security.supply_chain import validate_hf_revision

from .finetune import (
    _render_colab_runtime_prelude,
    _render_layer_and_dtype_helpers,
    build_ipynb_notebook,
    is_seq2seq_translation_model,
)
from .models import (
    BakeMode,
    StudioError,
    atomic_write_text,
    normalize_prompt_batch,
    require_text,
)


def extract_mean_diff_direction(
    positive_activations: Sequence[Sequence[float]],
    negative_activations: Sequence[Sequence[float]],
    *,
    top_k_neurons: int = 8,
) -> tuple[list[float], list[dict[str, Any]]]:
    """Compute L2-normalized mean-difference steering direction & top neuron attributions."""
    if not positive_activations or not negative_activations:
        raise StudioError("DF618", "Both positive and negative activations are required")
    dim = len(positive_activations[0])
    if dim == 0:
        raise StudioError("DF618", "Activation vectors cannot be zero-dimensional")
    for seq in (*positive_activations, *negative_activations):
        if len(seq) != dim:
            raise StudioError("DF618", "All activation vectors must share the same dimension")

    pos_mean = [
        sum(float(row[i]) for row in positive_activations) / len(positive_activations)
        for i in range(dim)
    ]
    neg_mean = [
        sum(float(row[i]) for row in negative_activations) / len(negative_activations)
        for i in range(dim)
    ]
    diff = [pos_mean[i] - neg_mean[i] for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in diff))
    if norm <= 1e-12:
        raise StudioError("DF618", "Positive and negative activations produce a zero difference vector")
    direction = [x / norm for x in diff]

    ranked_indices = sorted(range(dim), key=lambda idx: abs(direction[idx]), reverse=True)
    top_neurons = [
        {
            "neuron_index": idx,
            "weight": round(direction[idx], 6),
            "polarity": "positive" if direction[idx] >= 0 else "negative",
        }
        for idx in ranked_indices[: max(1, min(top_k_neurons, dim))]
    ]
    return direction, top_neurons


def project_score(activation: Sequence[float], direction: Sequence[float]) -> float:
    """Project an activation vector onto a unit steering direction."""
    if len(activation) != len(direction) or not direction:
        raise StudioError("DF618", "Activation and direction lengths must match")
    return float(sum(float(a) * float(d) for a, d in zip(activation, direction, strict=True)))


def orthogonalize_weight_matrix(
    matrix: Sequence[Sequence[float]],
    direction: Sequence[float],
    *,
    strength: float = 1.0,
) -> list[list[float]]:
    """Bake trait suppression/orthogonalization permanently: W' = W - strength * v (v^T W)."""
    if not matrix:
        raise StudioError("DF618", "Weight matrix cannot be empty")
    norm_sq = sum(float(v) * float(v) for v in direction)
    if norm_sq <= 1e-12:
        raise StudioError("DF618", "Steering direction norm must be positive")
    inv_sqrt = 1.0 / math.sqrt(norm_sq)
    unit = [float(v) * inv_sqrt for v in direction]
    if len(matrix) != len(unit):
        raise StudioError("DF618", "Matrix row count must match steering direction dimension")
    cols = len(matrix[0])
    for row in matrix:
        if len(row) != cols:
            raise StudioError("DF618", "Weight matrix rows must have uniform length")

    vt_w = [sum(unit[r] * float(matrix[r][c]) for r in range(len(unit))) for c in range(cols)]
    return [
        [float(matrix[r][c]) - float(strength) * unit[r] * vt_w[c] for c in range(cols)]
        for r in range(len(unit))
    ]


def _safe_trait_slug(trait: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", trait).strip("._-") or "trait"


def _steering_required_packages(base_model: str, *, execution_mode: str = "colab_api") -> tuple[str, ...]:
    if is_seq2seq_translation_model(base_model):
        raise StudioError(
            "DF618",
            f"Steering requires a CausalLM base model (Seq2Seq '{base_model}' is not supported)",
        )
    if execution_mode in {"local", "local_mlx"}:
        return ("torch", "transformers", "safetensors", "accelerate")
    lowered = base_model.lower()
    if "bnb" in lowered or "4bit" in lowered:
        return ("transformers", "safetensors", "accelerate", "bitsandbytes")
    return ("transformers", "safetensors", "accelerate")


def _render_steering_runtime_helpers() -> str:
    return _render_layer_and_dtype_helpers()


def render_steering_extract_script(
    *,
    base_model: str,
    pairs_jsonl_path: str,
    trait: str,
    layer_fraction: float = 0.6,
    top_k_neurons: int = 24,
    execution_mode: str = "colab_api",
    model_revision: str = "",
) -> str:
    """Render Colab or local script for Persona/Activation/Neuron steering vector extraction."""
    require_text(base_model, "base_model", max_chars=256)
    require_text(trait, "trait", max_chars=128)
    if model_revision.strip():
        validate_hf_revision(model_revision, required=True)
    if not 0.1 <= layer_fraction <= 0.95:
        raise StudioError("DF618", "layer_fraction must be between 0.1 and 0.95")
    req_pkgs = _steering_required_packages(base_model, execution_mode=execution_mode)

    cfg_json = json.dumps(
        {
            "base_model": base_model,
            "pairs_jsonl_path": Path(pairs_jsonl_path).name,
            "trait": trait,
            "trait_slug": _safe_trait_slug(trait),
            "layer_fraction": float(layer_fraction),
            "top_k_neurons": int(top_k_neurons),
            "model_revision": model_revision.strip(),
            "trust_remote_code": False,
            "use_safetensors": True,
        },
        indent=2,
    )
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=req_pkgs,
        auto_install=(execution_mode not in {"local", "local_mlx", "ssh_remote"}),
    )
    runtime_helpers = _render_steering_runtime_helpers()
    return f'''"""Auto-generated by Data-Forge v2 Steering Lab (Anthropic-style direction extractor)."""
from __future__ import annotations

import re
{prelude}


{runtime_helpers}


def main() -> None:
    ensure_dependencies()
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pairs = [
        json.loads(line)
        for line in Path(CONFIG["pairs_jsonl_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not pairs:
        raise ValueError("No contrastive pairs loaded")
    device = _select_device(torch)
    lower_name = CONFIG["base_model"].lower()
    if device != "cuda" and ("bnb-4bit" in lower_name or "unsloth-bnb" in lower_name):
        raise RuntimeError(
            "BitsAndBytes 4-bit checkpoints require NVIDIA CUDA. On Apple MPS or CPU, select a standard Hugging Face CausalLM ID."
        )
    emit("loading_model", base_model=CONFIG["base_model"], pairs=len(pairs), device=device)
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model"], **_hf_load_kwargs())
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG["base_model"],
        **_hf_load_kwargs(
            use_safetensors=True,
            extra={{
                "torch_dtype": _select_torch_dtype(torch, device),
                "device_map": "auto" if device == "cuda" else None,
            }},
        ),
    )
    if device != "cuda":
        model = model.to(device)
    model.eval()

    layers = _resolve_layers(model)
    layer_idx = max(0, min(len(layers) - 1, int(round((len(layers) - 1) * CONFIG["layer_fraction"]))))
    pos_vecs = []
    neg_vecs = []

    def last_hidden(text: str) -> torch.Tensor:
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        return out.hidden_states[layer_idx + 1][0, -1, :].detach().float().cpu()

    for pair in pairs:
        pos_txt = pair.get("positive") if "positive" in pair else pair.get("positive_response", "")
        neg_txt = pair.get("negative") if "negative" in pair else pair.get("negative_response", "")
        pos_vecs.append(last_hidden(f"{{pair['prompt']}}\\n{{pos_txt}}"))
        neg_vecs.append(last_hidden(f"{{pair['prompt']}}\\n{{neg_txt}}"))

    diff = torch.stack(pos_vecs).mean(dim=0) - torch.stack(neg_vecs).mean(dim=0)
    raw_diff_norm = round(float(diff.norm().item()), 6)
    mean_hidden_norm = round(float(torch.stack(pos_vecs + neg_vecs).norm(dim=-1).mean().item()), 6)
    unit = diff / (diff.norm() + 1e-8)

    k = min(CONFIG["top_k_neurons"], unit.numel())
    _vals, idxs = torch.topk(unit.abs(), k=k)
    top_neurons = [
        {{
            "neuron_index": int(idx.item()),
            "weight": round(float(unit[idx].item()), 6),
            "polarity": "positive" if float(unit[idx].item()) >= 0 else "negative",
        }}
        for idx in idxs
    ]

    safe_trait = re.sub(r"[^A-Za-z0-9._-]+", "_", CONFIG["trait"]).strip("._-") or "trait"
    out_dir = Path("dataforge_steering") / safe_trait
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({{"direction": unit}}, str(out_dir / "steering_vector.safetensors"))
    vec_json_path = out_dir / "steering_vector.json"
    artifact = {{
        "trait": CONFIG["trait"],
        "base_model": CONFIG["base_model"],
        "target_layers": [layer_idx],
        "layer_fraction": CONFIG["layer_fraction"],
        "pair_count": len(pairs),
        "vector_dim": int(unit.numel()),
        "raw_diff_norm": raw_diff_norm,
        "mean_hidden_norm": mean_hidden_norm,
        "top_neurons": top_neurons,
        "vector": [round(float(x), 6) for x in unit.tolist()],
    }}
    vec_json_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    emit(
        "steering_extracted",
        layer_index=layer_idx,
        vector_dim=artifact["vector_dim"],
        raw_diff_norm=raw_diff_norm,
        mean_hidden_norm=mean_hidden_norm,
        top_neurons=top_neurons[:24],
        vector_json_path=str(vec_json_path),
    )


if __name__ == "__main__":
    main()
'''


def render_steering_compare_script(
    *,
    base_model: str,
    vector_path: str,
    prompt: str,
    prompts: Sequence[str] | None = None,
    alpha: float = 1.0,
    bake_mode: BakeMode = "none",
    adapter_path: str | None = None,
    max_new_tokens: int = 256,
    execution_mode: str = "colab_api",
    model_revision: str = "",
) -> str:
    """Render Colab or local script for side-by-side Base vs Steered vs Fine-tuned + Multi-Layer Abliteration."""
    require_text(base_model, "base_model", max_chars=256)
    if model_revision.strip():
        validate_hf_revision(model_revision, required=True)
    eval_prompts = normalize_prompt_batch(prompt, prompts)
    if bake_mode not in {"none", "orthogonalize", "bias_shift"}:
        raise StudioError("DF618", "bake_mode must be none, orthogonalize, or bias_shift")
    req_pkgs = _steering_required_packages(base_model, execution_mode=execution_mode)

    cfg_json = json.dumps(
        {
            "base_model": base_model,
            "vector_path": Path(vector_path).name,
            "prompt": eval_prompts[0],
            "prompts": eval_prompts,
            "alpha": float(alpha),
            "bake_mode": bake_mode,
            "adapter_path": Path(adapter_path).name if adapter_path else None,
            "max_new_tokens": int(max_new_tokens),
            "model_revision": model_revision.strip(),
            "trust_remote_code": False,
            "use_safetensors": True,
        },
        indent=2,
        ensure_ascii=False,
    )
    prelude = _render_colab_runtime_prelude(
        cfg_json,
        required_packages=req_pkgs,
        auto_install=(execution_mode not in {"local", "local_mlx", "ssh_remote"}),
    )
    runtime_helpers = _render_steering_runtime_helpers()
    return f'''"""Auto-generated by Data-Forge v2 Eval & Steering Lab."""
from __future__ import annotations

{prelude}


{runtime_helpers}


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id)
    gen = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def main() -> None:
    ensure_dependencies()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    vec_meta = json.loads(Path(CONFIG["vector_path"]).read_text(encoding="utf-8"))
    raw_vec = vec_meta.get("vector")
    if not isinstance(raw_vec, list) or not raw_vec:
        raise ValueError("Steering vector JSON missing dense 'vector' weights")
    raw_direction = torch.tensor(raw_vec, dtype=torch.float32)
    unit_direction = raw_direction / (raw_direction.norm() + 1e-8)

    device = _select_device(torch)
    lower_name = CONFIG["base_model"].lower()
    if device != "cuda" and ("bnb-4bit" in lower_name or "unsloth-bnb" in lower_name):
        raise RuntimeError(
            "BitsAndBytes 4-bit checkpoints require NVIDIA CUDA. On Apple MPS or CPU, select a standard Hugging Face CausalLM ID."
        )
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model"], **_hf_load_kwargs())
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG["base_model"],
        **_hf_load_kwargs(
            use_safetensors=True,
            extra={{
                "torch_dtype": _select_torch_dtype(torch, device),
                "device_map": "auto" if device == "cuda" else None,
            }},
        ),
    )
    if device != "cuda":
        model = model.to(device)
    model.eval()
    layers = _resolve_layers(model)
    target_layers = [int(x) for x in (vec_meta.get("target_layers") or []) if 0 <= int(x) < len(layers)]
    default_layer = int(round((len(layers) - 1) * float(vec_meta.get("layer_fraction", 0.6))))
    layer_idx = max(0, min(len(layers) - 1, target_layers[0] if target_layers else default_layer))
    bake_layers = (
        target_layers
        if len(target_layers) > 1
        else [i for i in range(max(0, layer_idx - 2), min(len(layers), layer_idx + 3))]
    )

    def trait_projection(text: str, prompt_text: str | None = None) -> float:
        p_val = prompt_text if prompt_text is not None else CONFIG["prompt"]
        inputs = tokenizer(f"{{p_val}}\\n{{text}}", return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        h = out.hidden_states[layer_idx + 1][0, -1, :].detach().float().cpu()
        return float((h @ unit_direction).item())

    eval_prompts = list(CONFIG.get("prompts") or [CONFIG["prompt"]])
    base_outputs = [generate_text(model, tokenizer, p_item, CONFIG["max_new_tokens"]) for p_item in eval_prompts]
    base_scores = [trait_projection(out_txt, p_item) for p_item, out_txt in zip(eval_prompts, base_outputs)]

    def _steer_hook(_m, _inp, output):
        hidden = output[0] if isinstance(output, tuple) else output
        d = raw_direction.to(device=hidden.device, dtype=hidden.dtype)
        steered = hidden + float(CONFIG["alpha"]) * d
        return (steered, *output[1:]) if isinstance(output, tuple) else steered

    handle = layers[layer_idx].register_forward_hook(_steer_hook)
    try:
        steered_outputs = [
            generate_text(model, tokenizer, p_item, CONFIG["max_new_tokens"])
            for p_item in eval_prompts
        ]
    finally:
        handle.remove()
    steered_out = steered_outputs[0]
    score_steered = trait_projection(steered_out)
    steered_scores = [score_steered] + [
        trait_projection(out_txt, p_item)
        for p_item, out_txt in zip(eval_prompts[1:], steered_outputs[1:])
    ]

    if CONFIG["bake_mode"] == "orthogonalize":
        tensors_modified = 0
        for b_idx in bake_layers:
            for proj_mod in (
                getattr(getattr(layers[b_idx], "mlp", None), "down_proj", None),
                getattr(getattr(layers[b_idx], "mlp", None), "c_proj", None),
                getattr(getattr(layers[b_idx], "self_attn", None), "o_proj", None),
                getattr(getattr(layers[b_idx], "attn", None), "c_proj", None),
            ):
                if proj_mod is not None and getattr(proj_mod, "weight", None) is not None and proj_mod.weight.shape[0] == unit_direction.numel():
                    with torch.no_grad():
                        d = unit_direction.to(device=proj_mod.weight.device, dtype=proj_mod.weight.dtype)
                        coeff = (d.unsqueeze(0) @ proj_mod.weight)
                        proj_mod.weight.sub_(d.unsqueeze(1) @ coeff)
                    tensors_modified += 1
        if tensors_modified > 0:
            model.save_pretrained("dataforge_steering/baked_model")
            tokenizer.save_pretrained("dataforge_steering/baked_model")
            emit(
                "weights_baked",
                bake_mode="orthogonalize",
                layer_index=layer_idx,
                layers_modified=bake_layers,
                tensors_modified=tensors_modified,
            )
    elif CONFIG["bake_mode"] == "bias_shift":
        mlp = getattr(layers[layer_idx], "mlp", None)
        down_proj = getattr(mlp, "down_proj", None)
        if down_proj is not None:
            had_bias = down_proj.bias is not None
            with torch.no_grad():
                d = raw_direction.to(device=down_proj.weight.device, dtype=down_proj.weight.dtype)
                if not had_bias:
                    down_proj.bias = torch.nn.Parameter(float(CONFIG["alpha"]) * d)
                    if hasattr(model.config, "mlp_bias"):
                        model.config.mlp_bias = True
                else:
                    down_proj.bias.add_(float(CONFIG["alpha"]) * d)
            persisted = bool(had_bias or getattr(model.config, "mlp_bias", False))
            model_type = str(getattr(model.config, "model_type", "") or "unknown")
            bake_warning = (
                f"Synthesized down_proj.bias on layer {{layer_idx}} (model_type={{model_type}}) without architecture mlp_bias support; transformers.AutoModelForCausalLM.from_pretrained() will ignore it as unexpected_keys. Use bake_mode='orthogonalize' for persistent reload."
                if not persisted
                else ""
            )
            model.save_pretrained("dataforge_steering/baked_model")
            tokenizer.save_pretrained("dataforge_steering/baked_model")
            emit(
                "weights_baked",
                bake_mode="bias_shift",
                layer_index=layer_idx,
                bias_created=(not had_bias),
                mlp_bias_persisted=bool(had_bias or getattr(model.config, "mlp_bias", False)),
                warning=bake_warning,
            )

    batch_results = [
        {{
            "index": idx,
            "prompt": p_item,
            "base_output": b_out,
            "steered_output": s_out,
            "trait_score_base": round(sb, 4),
            "trait_score_steered": round(ss, 4),
            "trait_score_delta": round(ss - sb, 4),
            "changed": b_out.strip() != s_out.strip(),
        }}
        for idx, (p_item, b_out, s_out, sb, ss) in enumerate(
            zip(eval_prompts, base_outputs, steered_outputs, base_scores, steered_scores)
        )
    ]
    result = {{
        "prompt": eval_prompts[0],
        "base_output": base_outputs[0],
        "steered_output": steered_outputs[0],
        "trait_score_base": round(base_scores[0], 4),
        "trait_score_steered": round(steered_scores[0], 4),
        "top_neurons": vec_meta.get("top_neurons", []),
        "batch_results": batch_results,
    }}
    Path("steering_comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    emit("comparison_completed", **result)


if __name__ == "__main__":
    main()
'''


def write_steering_notebook(
    *,
    base_model: str,
    pairs_jsonl_path: str,
    trait: str,
    destination: str | Path,
    layer_fraction: float = 0.6,
    sample_prompt: str = "Respond concisely with verified technical steps.",
    prompts: Sequence[str] | None = None,
    alpha: float = 1.0,
    bake_mode: BakeMode = "none",
) -> Path:
    """Write a self-contained 1-click Colab .ipynb for extraction + A/B steering."""
    dest = Path(destination)
    pairs_name = Path(pairs_jsonl_path).name
    extract_code = render_steering_extract_script(
        base_model=base_model,
        pairs_jsonl_path=pairs_name,
        trait=trait,
        layer_fraction=layer_fraction,
    )
    safe_trait = _safe_trait_slug(trait)
    compare_code = render_steering_compare_script(
        base_model=base_model,
        vector_path=f"dataforge_steering/{safe_trait}/steering_vector.json",
        prompt=sample_prompt,
        prompts=prompts,
        alpha=alpha,
        bake_mode=bake_mode,
    )
    cells = [
        (
            "markdown",
            (
                f"# Data-Forge Steering Lab (`{trait}`)\n\n"
                f"- **Model:** `{base_model}`\n"
                f"- **Layer depth:** `{layer_fraction}` | **Alpha:** `{alpha}` | **Bake:** `{bake_mode}`"
            ),
        ),
        (
            "code",
            (
                "!nvidia-smi\n"
                "%pip install -q transformers accelerate safetensors torch\n"
            ),
        ),
        (
            "code",
            (
                "from pathlib import Path\n"
                f"PAIRS_FILE = Path({pairs_name!r})\n"
                "if not PAIRS_FILE.exists():\n"
                "    from google.colab import files\n"
                "    files.upload()\n"
            ),
        ),
        ("code", extract_code),
        ("code", compare_code),
    ]
    notebook = build_ipynb_notebook(f"DataForge_Steering_{trait}.ipynb", cells)
    atomic_write_text(dest, json.dumps(notebook, indent=2, ensure_ascii=False) + "\n")
    return dest
