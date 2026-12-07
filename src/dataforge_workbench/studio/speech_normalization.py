"""Profile-aware speech transcript normalization for WER and CER metrics."""

from __future__ import annotations

import re
from unicodedata import category, normalize

from .models import StudioError

SPEECH_NORMALIZATION_PROFILES: tuple[str, ...] = ("legacy_v1", "strict_unicode_v1", "vi_asr_v1")
_MAX_TEXT_CHARS = 20_000

# Matches isolated decimal numbers (e.g. "3,14" or "3.14") without matching multi-part lists ("1,2,3").
_DECIMAL_RE = re.compile(r"(?<![\d.,])\d+[.,]\d+(?![\d.,])")
_HYPHEN_CHARS = frozenset({"-", "\u2010", "\u2011"})

_VI_OA_TONE_MAP = {
    "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "Oà": "Òa", "Oá": "Óa", "Oả": "Ỏa", "Oã": "Õa", "Oạ": "Ọa",
    "OÀ": "ÒA", "OÁ": "ÓA", "OẢ": "ỎA", "OÃ": "ÕA", "OẠ": "ỌA",
    "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
    "Oè": "Òe", "Oé": "Óe", "Oẻ": "Ỏe", "Oẽ": "Õe", "Oẹ": "Ọe",
    "OÈ": "ÒE", "OÉ": "ÓE", "OẺ": "ỎE", "OẼ": "ÕE", "OẸ": "ỌE",
}
_VI_UY_TONE_MAP = {
    "ùy": "uỳ", "úy": "uý", "ủy": "uỷ", "ũy": "uỹ", "ụy": "uỵ",
    "Ùy": "Uỳ", "Úy": "Uý", "Ủy": "Uỷ", "Ũy": "Uỹ", "Ụy": "Uỵ",
    "ÙY": "UỲ", "ÚY": "UÝ", "ỦY": "UỶ", "ŨY": "UỸ", "ỤY": "UỴ",
}
_VI_OA_RE = re.compile(r"(o[àáảãạèéẻẽẹ]|O[àáảãạèéẻẽẹÀÁẢÃẠÈÉẺẼẸ])(?!\w)")
_VI_UY_RE = re.compile(r"(?<![qQ])([ùúủũụÙÚỦŨỤ][yY])(?!\w)")


def _canonicalize_vi_tone_placement(text: str) -> str:
    """Canonicalize old vs. new Vietnamese tone placement on open oa/oe/uy clusters."""
    text = _VI_OA_RE.sub(lambda m: _VI_OA_TONE_MAP.get(m.group(1), m.group(1)), text)
    text = _VI_UY_RE.sub(lambda m: _VI_UY_TONE_MAP.get(m.group(1), m.group(1)), text)
    return text


def _strip_punctuation_preserving_boundaries(text: str) -> str:
    decimal_spans: set[int] = set()
    for match in _DECIMAL_RE.finditer(text):
        # Preserve only the separator index inside an isolated decimal number.
        for idx in range(match.start(), match.end()):
            if text[idx] in {",", "."}:
                decimal_spans.add(idx)

    out: list[str] = []
    n = len(text)
    for idx, ch in enumerate(text):
        if category(ch).startswith("P"):
            if idx in decimal_spans:
                out.append(ch)
            elif (
                ch in _HYPHEN_CHARS
                and idx > 0
                and idx + 1 < n
                and text[idx - 1].isalnum()
                and text[idx + 1].isalnum()
            ):
                out.append("-")
            else:
                out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def normalize_with_profile(
    text: str,
    *,
    profile: str = "legacy_v1",
    lowercase: bool = True,
    strip_punctuation: bool = True,
    collapse_whitespace: bool = True,
    nfkc: bool = True,
) -> str:
    """Normalize speech transcripts using the selected profile while preserving legacy_v1."""
    if not isinstance(profile, str) or profile not in SPEECH_NORMALIZATION_PROFILES:
        raise StudioError("DF618", f"Unsupported speech normalization profile: {profile!r}")
    if not isinstance(text, str):
        raise StudioError("DF618", "Speech reference and hypothesis must be text")
    if len(text) > _MAX_TEXT_CHARS:
        raise StudioError("DF618", f"Speech transcript exceeds the {_MAX_TEXT_CHARS}-character limit")

    if profile == "legacy_v1":
        if nfkc:
            text = normalize("NFKC", text)
        if lowercase:
            text = text.lower()
        if strip_punctuation:
            text = "".join(char for char in text if not category(char).startswith("P"))
            if nfkc:
                text = normalize("NFKC", text)
    else:
        text = normalize("NFC", text)
        if lowercase:
            text = text.lower()
        if profile == "vi_asr_v1":
            text = _canonicalize_vi_tone_placement(text)
        if strip_punctuation:
            text = _strip_punctuation_preserving_boundaries(text)
            text = normalize("NFC", text)

    if collapse_whitespace:
        text = " ".join(text.split())
    if len(text) > _MAX_TEXT_CHARS:
        raise StudioError("DF618", f"Normalized speech transcript exceeds the {_MAX_TEXT_CHARS}-character limit")
    return text
