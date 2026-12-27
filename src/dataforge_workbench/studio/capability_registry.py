"""Single source of truth for DataForge v1.4.0 multimodal capabilities, preflight, and license policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

CAPABILITY_REGISTRY_SCHEMA = "dataforge.capability_registry.v1"

VerificationStatus = Literal["planned", "synthetic_verified", "measured_on_target"]
ReleaseTier = Literal["ga", "preview", "planned", "experimental_opt_in", "blocked"]
ExecutionSupport = Literal["executable", "plan_only", "blocked"]

FORBIDDEN_LICENSE_TOKENS: frozenset[str] = frozenset(
    {
        "agpl",
        "agpl-3.0",
        "agpl-3.0-only",
        "agpl-3.0-or-later",
        "gpl",
        "gpl-2.0",
        "gpl-2.0-only",
        "gpl-2.0-or-later",
        "gpl-3.0",
        "gpl-3.0-only",
        "gpl-3.0-or-later",
    }
)

NON_COMMERCIAL_OR_RESTRICTED_TOKENS: frozenset[str] = frozenset(
    {
        "cc-by-nc",
        "cc-by-nc-4.0",
        "cc-by-nc-sa",
        "cc-by-nc-nd",
        "bsl",
        "bsl-1.1",
        "unknown",
        "none",
        "",
    }
)

DEFAULT_PERMISSIVE_SPDX: tuple[str, ...] = (
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "MPL-2.0",
)

APPLE_SILICON_16GB_SAFE_BUDGET_MB = 12 * 1024
TURING_SM_MAJOR_MINOR = (7, 5)


@dataclass(frozen=True)
class HardwareProfile:
    """Target accelerator profile evaluated during fail-closed preflight."""

    backend: Literal["cuda", "mps", "mlx", "cpu"]
    vram_mb: int
    unified_memory_mb: int = 0
    compute_capability: tuple[int, int] | None = None
    os_name: str = ""
    has_bitsandbytes: bool = False
    has_mlx: bool = False
    has_espeak_ng: bool = False

    @property
    def is_turing_sm75(self) -> bool:
        return self.backend == "cuda" and self.compute_capability == TURING_SM_MAJOR_MINOR

    @property
    def is_apple_silicon_16gb(self) -> bool:
        return self.backend in {"mps", "mlx"} and 0 < self.unified_memory_mb <= 16 * 1024


@dataclass(frozen=True)
class CapabilityEntry:
    """Declarative capability contract shared by recipes, CLI, MCP, and UI."""

    recipe_id: str
    modality: str
    model_family: str
    release_tier: ReleaseTier
    verification_status: VerificationStatus
    min_vram_mb: int
    recommended_dtype: Literal["fp16", "bf16", "fp32", "4bit_nf4"]
    recommended_attn: Literal["sdpa", "eager", "flash_attention_2"] = "sdpa"
    requires_trust_remote_code: Literal[False] = False
    requires_safetensors: Literal[True] = True
    requires_grad_cache: bool = False
    requires_espeak_ng: bool = False
    prefers_mlx_on_apple_silicon: bool = False
    execution_support: ExecutionSupport = "executable"
    license_spdx_allowlist: tuple[str, ...] = DEFAULT_PERMISSIVE_SPDX
    notes: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LicenseCheckResult:
    """Structured outcome of license & supply-chain policy verification."""

    allowed: bool
    normalized_license: str
    reason: str
    severity: Literal["ok", "warn", "block"]


@dataclass(frozen=True)
class PreflightResult:
    """Fail-closed preflight decision before spawning an external runner."""

    allowed: bool
    recipe_id: str
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    recommended_dtype: str
    recommended_attn: str
    effective_backend: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_license_policy(
    spdx_license: str | None,
    *,
    commercial_safe: bool = True,
    allowlist: tuple[str, ...] = DEFAULT_PERMISSIVE_SPDX,
) -> LicenseCheckResult:
    """Evaluate a model/dependency SPDX license string against DataForge policy."""
    raw = (spdx_license or "").strip()
    lowered = raw.lower()

    if lowered in FORBIDDEN_LICENSE_TOKENS or any(
        token in lowered for token in ("agpl", "gpl-2", "gpl-3")
    ):
        return LicenseCheckResult(
            allowed=False,
            normalized_license=raw or "UNKNOWN",
            reason=f"Forbidden copyleft license '{raw}' (AGPL/GPL permanently rejected)",
            severity="block",
        )

    if lowered in NON_COMMERCIAL_OR_RESTRICTED_TOKENS or lowered.startswith("cc-by-nc") or lowered.startswith("bsl"):
        if commercial_safe:
            return LicenseCheckResult(
                allowed=False,
                normalized_license=raw or "UNKNOWN",
                reason=f"License '{raw or 'missing'}' is blocked when commercial_safe=True",
                severity="block",
            )
        return LicenseCheckResult(
            allowed=True,
            normalized_license=raw or "UNKNOWN",
            reason=f"License '{raw or 'missing'}' permitted only for non-commercial use",
            severity="warn",
        )

    allow_lower = {item.lower() for item in allowlist}
    if lowered in allow_lower:
        return LicenseCheckResult(
            allowed=True,
            normalized_license=raw,
            reason=f"Permissive SPDX license '{raw}' allowed",
            severity="ok",
        )

    if commercial_safe:
        return LicenseCheckResult(
            allowed=False,
            normalized_license=raw,
            reason=f"License '{raw}' is not in the approved permissive SPDX allowlist",
            severity="block",
        )
    return LicenseCheckResult(
        allowed=True,
        normalized_license=raw,
        reason=f"License '{raw}' allowed with warning outside default allowlist",
        severity="warn",
    )


class CapabilityRegistry:
    """In-memory single source of truth for v1.4.0 capabilities and preflight rules."""

    def __init__(self, entries: tuple[CapabilityEntry, ...] | None = None) -> None:
        items = entries if entries is not None else _DEFAULT_CAPABILITIES
        by_id: dict[str, CapabilityEntry] = {}
        for entry in items:
            if entry.requires_trust_remote_code is not False:
                raise ValueError(f"{entry.recipe_id} must enforce requires_trust_remote_code=False")
            if entry.requires_safetensors is not True:
                raise ValueError(f"{entry.recipe_id} must enforce requires_safetensors=True")
            if entry.release_tier == "ga" and entry.verification_status == "planned":
                raise ValueError(
                    f"{entry.recipe_id} cannot declare release_tier='ga' with verification_status='planned'"
                )
            if entry.release_tier == "ga" and entry.execution_support != "executable":
                raise ValueError(
                    f"{entry.recipe_id} cannot declare release_tier='ga' with execution_support={entry.execution_support!r}"
                )
            if entry.recipe_id in by_id:
                raise ValueError(f"Duplicate capability recipe_id: {entry.recipe_id}")
            by_id[entry.recipe_id] = entry
        self._entries = by_id

    def get(self, recipe_id: str) -> CapabilityEntry | None:
        return self._entries.get(recipe_id)

    def require(self, recipe_id: str) -> CapabilityEntry:
        entry = self._entries.get(recipe_id)
        if entry is None:
            raise KeyError(f"Unknown capability recipe_id: {recipe_id}")
        return entry

    def list_entries(self, *, release_tier: ReleaseTier | None = None) -> tuple[CapabilityEntry, ...]:
        if release_tier is None:
            return tuple(self._entries.values())
        return tuple(e for e in self._entries.values() if e.release_tier == release_tier)

    def export_manifest(self) -> dict[str, Any]:
        return {
            "schema_version": CAPABILITY_REGISTRY_SCHEMA,
            "entry_count": len(self._entries),
            "entries": [entry.to_dict() for entry in self._entries.values()],
        }

    def evaluate_preflight(
        self,
        recipe_id: str,
        profile: HardwareProfile,
        *,
        requested_dtype: str | None = None,
        requested_attn: str | None = None,
        estimated_memory_mb: int | None = None,
        spdx_license: str = "Apache-2.0",
        commercial_safe: bool = True,
        allow_experimental: bool = False,
        trust_remote_code: bool = False,
        use_safetensors: bool = True,
    ) -> PreflightResult:
        """Run fail-closed capability, hardware, precision, and license checks."""
        entry = self.get(recipe_id)
        if entry is None:
            return PreflightResult(
                allowed=False,
                recipe_id=recipe_id,
                reasons=(f"Unknown capability recipe '{recipe_id}'",),
                warnings=(),
                recommended_dtype="",
                recommended_attn="",
                effective_backend=profile.backend,
            )

        reasons: list[str] = []
        warnings: list[str] = []
        dtype = requested_dtype or entry.recommended_dtype
        attn = requested_attn or entry.recommended_attn
        effective_backend = profile.backend

        if entry.release_tier == "blocked":
            reasons.append(f"Recipe '{recipe_id}' is permanently blocked: {entry.notes or 'out of scope'}")
        if entry.release_tier == "experimental_opt_in" and not allow_experimental:
            reasons.append(
                f"Recipe '{recipe_id}' is experimental_opt_in and requires allow_experimental=True"
            )
        if entry.execution_support == "plan_only":
            warnings.append(
                f"Recipe '{recipe_id}' is plan_only (no verified training executor yet); "
                "compiled output is a configuration plan only."
            )

        if trust_remote_code:
            reasons.append("trust_remote_code=True is forbidden by DataForge supply-chain policy")
        if not use_safetensors:
            reasons.append("use_safetensors=False is forbidden; checkpoints must use safetensors")

        license_res = validate_license_policy(
            spdx_license,
            commercial_safe=commercial_safe,
            allowlist=entry.license_spdx_allowlist,
        )
        if not license_res.allowed:
            reasons.append(license_res.reason)
        elif license_res.severity == "warn":
            warnings.append(license_res.reason)

        # Turing sm_75 (e.g., RTX 2060 SUPER 8 GB): no native bf16, no FlashAttention-2.
        if profile.is_turing_sm75:
            if dtype == "bf16":
                reasons.append(
                    "CUDA sm_75 (Turing) lacks native bf16; use fp16 with GradScaler + max_grad_norm"
                )
            if attn == "flash_attention_2":
                reasons.append(
                    "CUDA sm_75 (Turing) cannot run FlashAttention-2 (requires Ampere sm_80+); use sdpa or eager"
                )

        # Apple Silicon 16 GB Unified Memory budget & bitsandbytes guidance.
        if profile.is_apple_silicon_16gb:
            effective_mem = estimated_memory_mb if estimated_memory_mb is not None else entry.min_vram_mb
            if effective_mem > APPLE_SILICON_16GB_SAFE_BUDGET_MB:
                reasons.append(
                    f"Estimated memory {effective_mem} MiB exceeds safe 16 GB Apple Silicon budget "
                    f"({APPLE_SILICON_16GB_SAFE_BUDGET_MB} MiB)"
                )
            if dtype == "4bit_nf4" and profile.has_bitsandbytes and not profile.has_mlx:
                reasons.append(
                    "bitsandbytes 4bit_nf4 is CUDA-centric on Apple Silicon 16 GB; enable MLX backend instead"
                )
            if entry.prefers_mlx_on_apple_silicon and profile.has_mlx:
                effective_backend = "mlx"
        elif profile.backend == "cuda":
            required = estimated_memory_mb if estimated_memory_mb is not None else entry.min_vram_mb
            if profile.vram_mb > 0 and required > profile.vram_mb:
                reasons.append(
                    f"Required VRAM {required} MiB exceeds available CUDA VRAM {profile.vram_mb} MiB"
                )

        if entry.requires_espeak_ng and not profile.has_espeak_ng:
            warnings.append(
                "espeak-ng not detected; Kokoro-82M phoneme parity across OSes requires espeak-ng"
            )

        if entry.requires_grad_cache:
            warnings.append(
                "Use GradCache + hard-negative false-negative filtering to prevent small-batch collapse"
            )

        recommended_dtype = "fp16" if profile.is_turing_sm75 and entry.recommended_dtype == "bf16" else entry.recommended_dtype
        recommended_attn = (
            "sdpa"
            if profile.is_turing_sm75 and entry.recommended_attn == "flash_attention_2"
            else entry.recommended_attn
        )

        return PreflightResult(
            allowed=not reasons,
            recipe_id=recipe_id,
            reasons=tuple(reasons),
            warnings=tuple(warnings),
            recommended_dtype=recommended_dtype,
            recommended_attn=recommended_attn,
            effective_backend=effective_backend,
        )


_DEFAULT_CAPABILITIES: tuple[CapabilityEntry, ...] = (
    CapabilityEntry(
        recipe_id="text.causal.v1",
        modality="text",
        model_family="text_llm",
        release_tier="ga",
        verification_status="measured_on_target",
        min_vram_mb=2048,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        prefers_mlx_on_apple_silicon=True,
        notes="Causal LLM SFT/DPO/ORPO LoRA baseline.",
    ),
    CapabilityEntry(
        recipe_id="text.seq2seq.v1",
        modality="text",
        model_family="text_llm",
        release_tier="ga",
        verification_status="synthetic_verified",
        min_vram_mb=2048,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        notes="Seq2Seq translation/summarization LoRA baseline.",
    ),
    CapabilityEntry(
        recipe_id="text.mlx.v1",
        modality="text",
        model_family="text_llm",
        release_tier="ga",
        verification_status="measured_on_target",
        min_vram_mb=4096,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        prefers_mlx_on_apple_silicon=True,
        notes="Apple Silicon MLX LoRA baseline.",
    ),
    CapabilityEntry(
        recipe_id="vlm.trl_sft.v1",
        modality="vlm",
        model_family="vlm",
        release_tier="ga",
        verification_status="measured_on_target",
        min_vram_mb=3072,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        notes="Vision-language SFT LoRA (verified SmolVLM-256M on RTX 2060 SUPER 8 GB).",
    ),
    CapabilityEntry(
        recipe_id="audio.whisper_lora.v1",
        modality="audio_stt",
        model_family="whisper_asr",
        release_tier="ga",
        verification_status="measured_on_target",
        min_vram_mb=2048,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        notes="Whisper ASR LoRA with WER/CER evaluation (verified whisper-tiny).",
    ),
    CapabilityEntry(
        recipe_id="llm.sft_dora_rslora.v1",
        modality="text",
        model_family="text_llm",
        release_tier="planned",
        verification_status="planned",
        execution_support="plan_only",
        min_vram_mb=3072,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        prefers_mlx_on_apple_silicon=True,
        notes=(
            "Plan-only default/DoRA configuration compiler; no verified DoRA executor wired yet. "
            "Opt-in rsLoRA variant ('rslora') is tracked separately under llm.sft_rslora.v1."
        ),
    ),
    CapabilityEntry(
        recipe_id="llm.sft_rslora.v1",
        modality="text",
        model_family="text_llm",
        release_tier="experimental_opt_in",
        verification_status="synthetic_verified",
        execution_support="executable",
        min_vram_mb=3072,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        prefers_mlx_on_apple_silicon=True,
        notes=(
            "DF-106 opt-in rsLoRA (use_rslora=True, scaling alpha/sqrt(r)) executor for "
            "llm.sft_dora_rslora.v1 variant='rslora'. Contract-tested with mocked ML stack only; "
            "pending real PyTorch/GPU training, reload, and holdout hardware run before GA."
        ),
        tags=("rslora", "rank_stabilized", "pending_hardware_run"),
    ),
    CapabilityEntry(
        recipe_id="llm.pref_kto_simpo.v1",
        modality="text",
        model_family="text_llm",
        release_tier="planned",
        verification_status="planned",
        execution_support="plan_only",
        min_vram_mb=3584,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        prefers_mlx_on_apple_silicon=True,
        notes="Plan-only KTO/SimPO configuration compiler; no verified training executor wired yet.",
    ),
    CapabilityEntry(
        recipe_id="llm.cpt.v1",
        modality="text",
        model_family="text_llm",
        release_tier="planned",
        verification_status="planned",
        execution_support="plan_only",
        min_vram_mb=3584,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        prefers_mlx_on_apple_silicon=True,
        notes="Plan-only CPT configuration compiler; no verified training executor wired yet.",
    ),
    CapabilityEntry(
        recipe_id="llm.rl_grpo.v1",
        modality="text",
        model_family="text_llm",
        release_tier="preview",
        verification_status="planned",
        execution_support="plan_only",
        min_vram_mb=5120,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        prefers_mlx_on_apple_silicon=True,
        notes="Plan-only GRPO preview compiler (0.5B-1B recommended on 8 GB, fp32 log-prob + NaN guards); no verified training executor wired yet.",
        tags=("fp32_logprob_guard", "nan_fail_fast"),
    ),
    CapabilityEntry(
        recipe_id="embedding.contrastive.v1",
        modality="embedding",
        model_family="embedding",
        release_tier="planned",
        verification_status="planned",
        execution_support="plan_only",
        min_vram_mb=1536,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        requires_grad_cache=True,
        notes="DF-060 plan-only bi-encoder contrastive LoRA compiler (GradCache + hard-negative filtering); no verified training executor wired yet.",
    ),
    CapabilityEntry(
        recipe_id="audio.tts_style_adapt.v1",
        modality="audio_tts",
        model_family="tts",
        release_tier="preview",
        verification_status="planned",
        execution_support="plan_only",
        min_vram_mb=1536,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        requires_espeak_ng=True,
        notes="DF-062 plan-only Kokoro-82M (Apache-2.0, StyleTTS2+iSTFTNet) voice/style compiler; no verified training executor wired yet.",
    ),
    CapabilityEntry(
        recipe_id="image.diffusers_lora.v1",
        modality="image_diffusion",
        model_family="image_diffusion",
        release_tier="experimental_opt_in",
        verification_status="planned",
        execution_support="plan_only",
        min_vram_mb=4096,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        notes="DF-061 plan-only SD 1.5 512x512 opt-in experimental LoRA compiler; no verified training executor wired yet.",
    ),
    CapabilityEntry(
        recipe_id="video.vlm_sft_lora.v1",
        modality="video_qa",
        model_family="video_vlm",
        release_tier="experimental_opt_in",
        verification_status="planned",
        execution_support="plan_only",
        min_vram_mb=6144,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        notes="DF-063 plan-only Video QA SFT LoRA compiler (4-8 frames); no verified training executor wired yet.",
    ),
    CapabilityEntry(
        recipe_id="video.diffusers_motion_lora.v1",
        modality="video_diffusion",
        model_family="video_diffusion",
        release_tier="experimental_opt_in",
        verification_status="planned",
        execution_support="plan_only",
        min_vram_mb=6656,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        notes="DF-061/DF-063 plan-only AnimateDiff + SD 1.5 256x256 8-frame compiler; no verified training executor wired yet.",
    ),
    CapabilityEntry(
        recipe_id="obs.nnsight_trace.v1",
        modality="text",
        model_family="text_llm",
        release_tier="experimental_opt_in",
        verification_status="planned",
        execution_support="plan_only",
        min_vram_mb=3072,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        notes="DF-064 read-only NNsight observatory (requires SHA-256 before==after zero-mutation check).",
    ),
    CapabilityEntry(
        recipe_id="obs.causal_patch.v1",
        modality="text",
        model_family="text_llm",
        release_tier="experimental_opt_in",
        verification_status="planned",
        execution_support="plan_only",
        min_vram_mb=3072,
        recommended_dtype="fp16",
        recommended_attn="sdpa",
        notes="DF-065 3-arm causal patching (clean/corrupted/patched + negative control).",
    ),
    CapabilityEntry(
        recipe_id="image.flux_schnell_12b.blocked",
        modality="image_diffusion",
        model_family="image_diffusion",
        release_tier="blocked",
        verification_status="planned",
        execution_support="blocked",
        min_vram_mb=24576,
        recommended_dtype="bf16",
        recommended_attn="sdpa",
        notes="Flux-schnell 12B fine-tuning exceeds 8 GB CUDA and 16 GB unified memory scope.",
    ),
    CapabilityEntry(
        recipe_id="video.cogvideox_wan.blocked",
        modality="video_diffusion",
        model_family="video_diffusion",
        release_tier="blocked",
        verification_status="planned",
        execution_support="blocked",
        min_vram_mb=24576,
        recommended_dtype="bf16",
        recommended_attn="sdpa",
        notes="CogVideoX/Wan fine-tuning exceeds consumer 8 GB / 16 GB scope.",
    ),
)


def build_default_capability_registry() -> CapabilityRegistry:
    """Return the canonical v1.4.0 CapabilityRegistry instance."""
    return CapabilityRegistry()
