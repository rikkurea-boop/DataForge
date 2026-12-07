from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SubtitleImportConfig:
    format: Literal["auto", "srt", "webvtt", "ass", "ssa"] = "auto"
    encoding_policy: Literal["bom-or-utf8-v1"] = "bom-or-utf8-v1"
    text_policy: Literal["semantic-text-v1"] = "semantic-text-v1"
    ordering_policy: Literal["start-end-source-ordinal-v1"] = (
        "start-end-source-ordinal-v1"
    )
    webvtt_profile: Literal["permissive-v1", "w3c-2026-strict"] = "permissive-v1"

    def __post_init__(self) -> None:
        if self.format not in {"auto", "srt", "webvtt", "ass", "ssa"}:
            raise ValueError("unsupported subtitle format")
        if self.encoding_policy != "bom-or-utf8-v1":
            raise ValueError("unsupported encoding policy")
        if self.text_policy != "semantic-text-v1":
            raise ValueError("unsupported text policy")
        if self.ordering_policy != "start-end-source-ordinal-v1":
            raise ValueError("unsupported ordering policy")
        if self.webvtt_profile not in {"permissive-v1", "w3c-2026-strict"}:
            raise ValueError("unsupported webvtt profile")
