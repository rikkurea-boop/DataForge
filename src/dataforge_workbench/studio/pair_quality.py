"""Global preference-pair quality gate for Unicode normalization, reversals, and split leakage."""

from __future__ import annotations

import hashlib
import unicodedata


def normalize_pair_text(text: str) -> str:
    """Canonicalize preference text using Unicode NFC and whitespace normalization."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def _digest_key(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


class PairQualityGate:
    """Detect Unicode-identical responses, reversed preference conflicts, and cross-split leakage."""

    def __init__(self) -> None:
        self._triplets: set[tuple[bytes, bytes, bytes]] = set()
        self._directed_pairs: set[tuple[bytes, bytes, bytes]] = set()
        self._prompt_splits: dict[bytes, set[str]] = {}
        self.reversed_pair_count = 0
        self.split_leakage_count = 0

    def is_identical_normalized(self, chosen: str, rejected: str) -> bool:
        """Return True when chosen and rejected collapse to identical Unicode NFC text."""
        norm_chosen = normalize_pair_text(chosen)
        norm_rejected = normalize_pair_text(rejected)
        return bool(norm_chosen) and norm_chosen == norm_rejected

    def check_split(self, prompt_key: bytes, split: object) -> bool:
        """Record *split* for *prompt_key* and return True if cross-split leakage is detected."""
        if not isinstance(split, str):
            return False
        clean_split = split.strip().casefold()
        if not clean_split:
            return False
        seen = self._prompt_splits.setdefault(prompt_key, set())
        leaked = bool(seen and clean_split not in seen)
        if leaked:
            self.split_leakage_count += 1
        seen.add(clean_split)
        return leaked

    def check_and_register(
        self,
        *,
        prompt_key: bytes,
        chosen: str,
        rejected: str,
    ) -> tuple[bool, bool]:
        """Return (is_reversed_conflict, is_duplicate_triplet) for canonicalized chosen/rejected."""
        chosen_key = _digest_key(normalize_pair_text(chosen))
        rejected_key = _digest_key(normalize_pair_text(rejected))
        forward = (prompt_key, chosen_key, rejected_key)
        reverse = (prompt_key, rejected_key, chosen_key)
        if reverse in self._directed_pairs and forward not in self._directed_pairs:
            self.reversed_pair_count += 1
            return True, False
        if forward in self._triplets:
            return False, True
        self._triplets.add(forward)
        self._directed_pairs.add(forward)
        return False, False
