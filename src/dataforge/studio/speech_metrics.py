"""Deterministic word and character error rates for speech transcripts."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from typing import Any, Literal, TypedDict
from unicodedata import category, normalize

from .models import StudioError

_MAX_TEXT_CHARS = 20_000
_MAX_WORDS = 5_000
_MAX_DISTANCE_WORK = 2_000_000
_MAX_CHAR_DISTANCE_WORK = 4_000_000
_MAX_CORPUS_WORK = 8_000_000
_SpeechMetric = Literal["wer", "cer"]
_ALL_METRICS: frozenset[_SpeechMetric] = frozenset(("wer", "cer"))


class _WordResult(TypedDict):
    edits: int
    substitutions: int
    deletions: int
    insertions: int
    ref_words: int
    hyp_words: int
    wer: float


class _CharResult(TypedDict):
    edits: int
    ref_chars: int
    hyp_chars: int
    cer: float


_SpeechResult = tuple[_WordResult | None, _CharResult | None]


def normalize_stt_text(
    text: str, *, lowercase: bool = True, strip_punctuation: bool = True,
    collapse_whitespace: bool = True, nfkc: bool = True,
) -> str:
    """Normalize Unicode, lowercase, and strip Unicode punctuation as configured.

    Punctuation is deleted, so apostrophes and hyphens within a word join its
    parts. NFKC runs again after stripping to compose newly adjacent accents.
    Punctuation removal retains symbols and accents. Whitespace
    collapsing trims both ends and replaces each run of Unicode whitespace
    with one ASCII space. Input and result are limited to 20,000 code points.
    """
    if not isinstance(text, str):
        raise StudioError("DF618", "Speech reference and hypothesis must be text")
    if len(text) > _MAX_TEXT_CHARS:
        raise StudioError("DF618", f"Speech transcript exceeds the {_MAX_TEXT_CHARS}-character limit")
    if nfkc:
        text = normalize("NFKC", text)
    if lowercase:
        text = text.lower()
    if strip_punctuation:
        text = "".join(char for char in text if not category(char).startswith("P"))
        if nfkc:
            text = normalize("NFKC", text)
    if collapse_whitespace:
        text = " ".join(text.split())
    if len(text) > _MAX_TEXT_CHARS:
        raise StudioError("DF618", f"Normalized speech transcript exceeds the {_MAX_TEXT_CHARS}-character limit")
    return text


class _SpeechWork:
    """Share a work budget across all comparisons in one corpus or suite."""

    def __init__(self) -> None:
        self.remaining = _MAX_CORPUS_WORK

    def charge(self, work: int) -> None:
        self.remaining -= work
        if self.remaining < 0:
            raise StudioError("DF618", "Speech corpus exceeds the work limit")

    def normalize_pair(
        self, reference: str, hypothesis: str, *, lowercase: bool, strip_punctuation: bool,
    ) -> tuple[str, str]:
        ref = normalize_stt_text(reference, lowercase=lowercase, strip_punctuation=strip_punctuation)
        hyp = normalize_stt_text(hypothesis, lowercase=lowercase, strip_punctuation=strip_punctuation)
        self.charge(16 + len(reference) + len(hypothesis))
        return ref, hyp

    def evaluate(
        self, reference: str, hypothesis: str, *, lowercase: bool, strip_punctuation: bool,
        metrics: Collection[_SpeechMetric] = _ALL_METRICS,
    ) -> _SpeechResult:
        ref, hyp = self.normalize_pair(reference, hypothesis, lowercase=lowercase, strip_punctuation=strip_punctuation)
        word = _word_errors(ref, hyp, self) if "wer" in metrics else None
        char = _char_errors(ref, hyp, self) if "cer" in metrics else None
        return word, char


def _edit_counts(
    reference: Sequence[str], hypothesis: Sequence[str], budget: _SpeechWork,
) -> tuple[int, int, int, int]:
    """Use two DP rows of (edits, substitutions, deletions, insertions)."""
    if reference == hypothesis:
        return 0, 0, 0, 0
    if not reference:
        return len(hypothesis), 0, 0, len(hypothesis)
    if not hypothesis:
        return len(reference), 0, len(reference), 0
    work = len(reference) * len(hypothesis)
    if work > _MAX_DISTANCE_WORK:
        raise StudioError("DF618", "Speech edit distance exceeds the per-comparison work limit")
    budget.charge(work)

    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, ref_item in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, hyp_item in enumerate(hypothesis, 1):
            diagonal = previous[j - 1]
            if ref_item == hyp_item:
                current.append(diagonal)
                continue
            delete, insert = previous[j], current[-1]
            # Ties prefer substitution, then deletion, then insertion.
            if diagonal[0] <= delete[0] and diagonal[0] <= insert[0]:
                edits, substitutions, deletions, insertions = diagonal
                current.append((edits + 1, substitutions + 1, deletions, insertions))
            elif delete[0] <= insert[0]:
                edits, substitutions, deletions, insertions = delete
                current.append((edits + 1, substitutions, deletions + 1, insertions))
            else:
                edits, substitutions, deletions, insertions = insert
                current.append((edits + 1, substitutions, deletions, insertions + 1))
        previous = current
    return previous[-1]


def _error_rate(edits: int, ref_size: int) -> float:
    return edits / ref_size if ref_size else float(edits > 0)


def _word_errors(reference: str, hypothesis: str, budget: _SpeechWork) -> _WordResult:
    ref, hyp = reference.split(), hypothesis.split()
    if max(len(ref), len(hyp)) > _MAX_WORDS:
        raise StudioError("DF618", f"Speech transcript exceeds the {_MAX_WORDS}-word limit")
    edits, substitutions, deletions, insertions = _edit_counts(ref, hyp, budget)
    return {
        "edits": edits, "substitutions": substitutions, "deletions": deletions, "insertions": insertions,
        "ref_words": len(ref), "hyp_words": len(hyp), "wer": _error_rate(edits, len(ref)),
    }


def _char_distance(reference: str, hypothesis: str, budget: _SpeechWork) -> int:
    if reference == hypothesis:
        return 0
    start = 0
    ref_end, hyp_end = len(reference), len(hypothesis)
    # Removing shared ends preserves the Levenshtein distance.
    shared_limit = min(ref_end, hyp_end)
    while start < shared_limit and reference[start] == hypothesis[start]:
        start += 1
    while ref_end > start and hyp_end > start and reference[ref_end - 1] == hypothesis[hyp_end - 1]:
        ref_end -= 1
        hyp_end -= 1
    if ref_end < hyp_end:
        reference, hypothesis = hypothesis, reference
        ref_end, hyp_end = hyp_end, ref_end
    if hyp_end == start:
        return ref_end - start
    width = hyp_end - start
    work = (ref_end - start) * width
    if work > _MAX_CHAR_DISTANCE_WORK:
        raise StudioError("DF618", "Speech edit distance exceeds the per-comparison work limit")
    budget.charge(work)

    previous = list(range(width + 1))
    current = [0] * (width + 1)
    for i in range(start, ref_end):
        current[0] = i - start + 1
        char = reference[i]
        for j in range(1, width + 1):
            if char == hypothesis[start + j - 1]:
                current[j] = previous[j - 1]
            else:
                current[j] = 1 + min(previous[j - 1], previous[j], current[j - 1])
        previous, current = current, previous
    return previous[-1]


def _char_errors(reference: str, hypothesis: str, budget: _SpeechWork) -> _CharResult:
    edits = _char_distance(reference, hypothesis, budget)
    return {
        "edits": edits, "ref_chars": len(reference), "hyp_chars": len(hypothesis),
        "cer": _error_rate(edits, len(reference)),
    }


def compute_sample_wer(
    reference: str, hypothesis: str, *, lowercase: bool = True, strip_punctuation: bool = True,
) -> _WordResult:
    """Count word edits using whitespace-delimited tokens and divide by reference words.

    An empty reference yields 0.0 when the hypothesis is empty, and 1.0 otherwise.
    """
    budget = _SpeechWork()
    ref, hyp = budget.normalize_pair(reference, hypothesis, lowercase=lowercase, strip_punctuation=strip_punctuation)
    return _word_errors(ref, hyp, budget)


def compute_sample_cer(
    reference: str, hypothesis: str, *, lowercase: bool = True, strip_punctuation: bool = True,
    strip_spaces: bool = False,
) -> _CharResult:
    """Count Unicode code-point edits, including collapsed spaces unless strip_spaces is set.

    An empty reference follows the same 0.0/1.0 convention as WER.
    """
    budget = _SpeechWork()
    ref, hyp = budget.normalize_pair(reference, hypothesis, lowercase=lowercase, strip_punctuation=strip_punctuation)
    if strip_spaces:
        ref, hyp = ref.replace(" ", ""), hyp.replace(" ", "")
    return _char_errors(ref, hyp, budget)


def _summarize_speech_metrics(
    results: Iterable[_SpeechResult], *, lowercase: bool, strip_punctuation: bool,
    metrics: Collection[_SpeechMetric] = _ALL_METRICS,
) -> dict[str, Any]:
    count = word_count = char_count = ref_words = word_edits = ref_chars = char_edits = 0
    sum_wer = sum_cer = 0.0
    for count, (word, char) in enumerate(results, 1):
        if word is not None:
            word_count += 1
            sum_wer += word["wer"]
            ref_words += word["ref_words"]
            word_edits += word["edits"]
        if char is not None:
            char_count += 1
            sum_cer += char["cer"]
            ref_chars += char["ref_chars"]
            char_edits += char["edits"]
    report: dict[str, Any] = {
        "total_samples": count,
        "normalization_config": {
            "lowercase": lowercase, "strip_punctuation": strip_punctuation,
            "collapse_whitespace": True, "nfkc": True, "strip_spaces": False,
        },
    }
    if "wer" in metrics:
        report.update(
            corpus_wer=_error_rate(word_edits, ref_words),
            mean_sample_wer=sum_wer / word_count if word_count else 0.0,
            total_ref_words=ref_words, total_word_edits=word_edits,
        )
    if "cer" in metrics:
        report.update(
            corpus_cer=_error_rate(char_edits, ref_chars),
            mean_sample_cer=sum_cer / char_count if char_count else 0.0,
            total_ref_chars=ref_chars, total_char_edits=char_edits,
        )
    return report


def compute_corpus_speech_metrics(
    pairs: Sequence[tuple[str, str]], *, lowercase: bool = True, strip_punctuation: bool = True,
) -> dict[str, Any]:
    """Aggregate edits over all references and separately report mean utterance rates.

    With zero total reference length, the corpus rate is 1.0 if there are edits,
    and 0.0 otherwise. CER includes normalized inter-word spaces.
    """
    budget = _SpeechWork()
    return _summarize_speech_metrics(
        (budget.evaluate(ref, hyp, lowercase=lowercase, strip_punctuation=strip_punctuation) for ref, hyp in pairs),
        lowercase=lowercase, strip_punctuation=strip_punctuation,
    )
